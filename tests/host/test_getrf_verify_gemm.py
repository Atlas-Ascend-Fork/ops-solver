# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""getrf 系 verify：gemm 等价性（#781）；主元置换、共享比对与失配明细（#853）。"""

import logging
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "test" / "utils"))

import getrf_verify_utils as shared  # noqa: E402


def reference_entry(a, i, j):
    """逐元素三重循环实现中 (i, j) 的累加项，k 的累加次序与 master 完全一致。"""
    total = a.dtype.type(0)
    for k in range(min(i, j) + 1):
        if k == i:
            total += 1.0 * a[k, j]
        else:
            total += a[i, k] * a[k, j]
    return total


def reference_gemm(a):
    """master 上逐元素三重循环实现的等价拆分，作为 BLAS 版的逐字等价基准。"""
    m, n = a.shape
    b = np.zeros((m, n), dtype=a.dtype)
    for i in range(m):
        for j in range(n):
            b[i, j] = reference_entry(a, i, j)
    return b


def sample(shape, complex_values):
    rng = np.random.default_rng(3)
    real = rng.standard_normal(shape)
    if complex_values:
        return (real + 1j * rng.standard_normal(shape)).astype(np.complex64) * 0.5
    return real.astype(np.float32) * 0.5


@pytest.mark.parametrize("shape", [(17, 23), (23, 17), (32, 32), (65, 65)])
@pytest.mark.parametrize(
    "operator,complex_values", [("cgetrf", True), ("sgetrf", False)]
)
def test_gemm_matches_elementwise_reference(operator, complex_values, shape):
    module = runpy.run_path(str(ROOT / "test" / operator / "data/verify_result.py"))
    a = sample(shape, complex_values)
    expected = reference_gemm(a)
    actual = module["gemm"](a)
    assert actual.dtype == expected.dtype
    # 求和次序不同带来的 float32/complex64 舍入差异，远低于 verify 的 eps=1e-3
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_cgetrf_large_finite_reference_rejects_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "test/cgetrf/data"
    for name in ("input", "output"):
        (data / name).mkdir(parents=True)
    reference = np.array([3e38 + 3e38j], dtype=np.complex64)
    reference.tofile(data / "input/A_gm.bin")
    np.array([1], dtype=np.uint32).tofile(data / "output/W_gm.bin")
    module = runpy.run_path(str(ROOT / "test/cgetrf/data/verify_result.py"))
    monkeypatch.setattr(sys, "argv", ["verify_result.py", "1", "1"])
    reference.tofile(data / "output/A_gm.bin")
    assert module["main"]()
    np.zeros_like(reference).tofile(data / "output/A_gm.bin")
    assert not module["main"]()


OPERATORS = (("cgetrf", np.complex64), ("sgetrf", np.float32))


def lu_fixture(rng, dtype, m, n):
    """构造 PA = L@U 的夹具：返回 A、乘积 L@U、打包 LU 与 1-based 主元。"""
    k = min(m, n)
    lower = rng.standard_normal((m, k)).astype(dtype) * 0.1
    upper = rng.standard_normal((k, n)).astype(dtype)
    if dtype == np.complex64:
        lower = lower + 1j * rng.standard_normal((m, k)).astype(dtype) * 0.1
        upper = upper + 1j * rng.standard_normal((k, n)).astype(dtype)
    rows = np.arange(k)
    lower = np.tril(lower, -1)
    lower[rows, rows] = 1.0
    upper = np.triu(upper)
    upper[rows, rows] = 1.0 + np.abs(upper[rows, rows])
    permutation = np.arange(m)
    pivots = np.empty(k, dtype=np.uint32)
    for i in range(k):
        pivot = int(rng.integers(i + 1, m + 1))
        pivots[i] = pivot
        permutation[[i, pivot - 1]] = permutation[[pivot - 1, i]]
    product = lower @ upper
    a = np.empty_like(product)
    a[permutation] = product
    packed = np.zeros((m, n), dtype=dtype)
    packed[:, :k] = np.tril(lower, -1)
    packed[:k, :] += upper
    return a, product, packed, pivots


def write_lu_fixture(directory, operator, a, packed, pivots):
    """按 verify 的 cwd 相对布局写出 input/A_gm.bin、output/A_gm.bin 与 W_gm.bin。"""
    target = directory / "test" / operator / "data"
    (target / "input").mkdir(parents=True)
    (target / "output").mkdir()
    a.tofile(target / "input/A_gm.bin")
    packed.tofile(target / "output/A_gm.bin")
    pivots.tofile(target / "output/W_gm.bin")


def run_verify(operator, m, n, directory):
    """以 directory 为 cwd 运行 verify。"""
    script = ROOT / "test" / operator / "data/verify_result.py"
    command = [sys.executable, str(script), str(m), str(n)]
    return subprocess.run(
        command,
        cwd=directory,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("operator,dtype", OPERATORS)
@pytest.mark.parametrize("shape", [(8, 8), (12, 5), (5, 12)])
def test_pivoted_product_passes_and_unpermuted_fails(tmp_path, operator, dtype, shape):
    """PA = L@U 判过；把未经主元重排的 L@U 当作 A 输入则置换后不匹配，判败。"""
    rng = np.random.default_rng(21)
    a, product, packed, pivots = lu_fixture(rng, dtype, *shape)
    m, n = shape
    write_lu_fixture(tmp_path, operator, a, packed, pivots)
    passed = run_verify(operator, m, n, tmp_path)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert "Wrong Indices: 0" in passed.stdout
    bad = tmp_path / "bad"
    write_lu_fixture(bad, operator, product, packed, pivots)
    failed = run_verify(operator, m, n, bad)
    assert failed.returncode == 1, failed.stdout + failed.stderr


@pytest.mark.parametrize("operator,dtype", OPERATORS)
def test_invalid_pivot_reports_first_offending_index(tmp_path, operator, dtype):
    """越界主元在首个越界下标处以 ValueError 报告并退出 1。"""
    rng = np.random.default_rng(5)
    _, _, packed, pivots = lu_fixture(rng, dtype, 6, 6)
    pivots[1] = 1
    write_lu_fixture(tmp_path, operator, np.eye(6, dtype=dtype), packed, pivots)
    run = run_verify(operator, 6, 6, tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "invalid pivot at index 1: 1, expected [2, 6]" in run.stdout + run.stderr


@pytest.mark.parametrize("operator,dtype", OPERATORS)
def test_mismatch_details_keep_loop_order_and_cap(tmp_path, operator, dtype):
    """全部 64 个元素失配：明细恰好 32 条、按 j 外层 i 内层排序，无告警。"""
    rng = np.random.default_rng(9)
    a, _, _, pivots = lu_fixture(rng, dtype, 8, 8)
    write_lu_fixture(tmp_path, operator, a, np.zeros((8, 8), dtype=dtype), pivots)
    run = run_verify(operator, 8, 8, tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    listed = re.findall(r"^index: (\d+), (\d+),", run.stdout, re.M)
    assert len(listed) == 32
    assert listed[:9] == [
        ("0", "0"),
        ("1", "0"),
        ("2", "0"),
        ("3", "0"),
        ("4", "0"),
        ("5", "0"),
        ("6", "0"),
        ("7", "0"),
        ("0", "1"),
    ]
    assert "Wrong Indices: 64, ratio: 1.0000" in run.stdout
    assert "RuntimeWarning" not in run.stdout + run.stderr


def test_error_ratio_zero_reference_falls_back_to_absolute_error():
    """参考为 0 的位置退化为绝对误差，其余为相对误差，且无告警（#703）。"""
    reference = np.array([[0.0, 2.0, -4.0]], dtype=np.float32)
    actual = np.array([[0.5, 1.0, -2.0]], dtype=np.float32)
    with np.errstate(all="raise"):
        ratio = shared.error_ratio(reference, actual)
    np.testing.assert_allclose(ratio, [[0.5, 0.5, 0.5]])


def test_report_mismatches_orders_capped_and_returns_total(caplog):
    """全部 64 个元素失配：明细恰好 32 条、按 j 外层 i 内层排序，无告警。"""
    reference = np.ones((8, 8), dtype=np.float32)
    actual = np.zeros((8, 8), dtype=np.float32)
    with caplog.at_level(logging.INFO):
        total = shared.report_mismatches(reference, actual, 1e-3, shared.format_real)
    lines = [record.getMessage() for record in caplog.records]
    assert total == 64
    assert len(lines) == 32
    assert lines[0] == "index: 0, 0, golden: 1.0000, actual: 0.0000, ratio: 1.0000"
    assert lines[8] == "index: 0, 1, golden: 1.0000, actual: 0.0000, ratio: 1.0000"


def test_both_verify_scripts_use_the_shared_helper():
    """cgetrf 与 sgetrf 的 verify 均取用 getrf_verify_utils 的比对口径。"""
    for operator in ("cgetrf", "sgetrf"):
        module = runpy.run_path(str(ROOT / "test" / operator / "data/verify_result.py"))
        assert module["report_mismatches"] is shared.report_mismatches
        assert (
            "error_ratio" not in module or module["error_ratio"] is shared.error_ratio
        )


# ---------------------------------------------------------------------------
# 实数 LU 族 _bufferSize 的行间隙守卫（#953/#954）：逐字抽取两个查询函数在 Host 编译执行。
# ---------------------------------------------------------------------------
LU_SOURCES = (
    ("aclsolverSgetrf_bufferSize", ROOT / "src" / "sgetrf" / "sgetrf_host.cpp"),
    ("aclsolverSgetri_bufferSize", ROOT / "src" / "sgetri" / "sgetri_host.cpp"),
)

GAP_PREAMBLE = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using aclsolverHandle_t = void*;
using aclsolverStatus_t = int;
constexpr int ACLSOLVER_STATUS_SUCCESS = 0, ACLSOLVER_STATUS_INVALID_VALUE = 3;
constexpr int ACLSOLVER_STATUS_HANDLE_IS_NULLPTR = 7;
namespace real_lu {
// 谓词与 real_lu_runtime.h 逐字一致；工作区大小与本用例无关
inline bool ThinFactor(int m, int n) { return m <= 32 && n > 128 && n > m; }
inline bool BlockedInverse(int n) { return n > 32; }
inline bool Device(const void*) { return false; }
inline int FactorWorkspace(int, int) { return 1024; }
inline int InverseWorkspace(int) { return 1024; }
}
"""

GAP_DRIVER = r"""
// argv[1]=m（factor）或 n（inverse），argv[2]=lda，argv[3]=factor|inverse；RESULT <status> <lwork>
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    static int token = 0;
    int lwork = 12345;
    int order = std::atoi(argv[1]), lda = std::atoi(argv[2]);
    aclsolverStatus_t status = std::strcmp(argv[3], "factor") == 0
        ? aclsolverSgetrf_bufferSize(&token, order, 256, nullptr, lda, &lwork)
        : aclsolverSgetri_bufferSize(&token, order, nullptr, lda, &lwork);
    std::printf("RESULT %d %d\n", status, lwork);
    return 0;
}
"""

# (入口, (阶数, lda), 期望状态, 期望 lwork)：行间隙 (lda - 阶数) * 4 字节超 16 位字段的路径必须被
# 拒绝且不写入 Lwork（保持哨兵 12345）
GAP_CASES = (
    ("factor", (16, 16 + 16384), 3, 12345),  # 瘦板路径，间隙 16384 个元素
    ("factor", (16, 16 + 16383), 0, 1024),  # 边界值仍放行
    ("factor", (64, 64 + 16384), 0, 1024),  # 非瘦板路径不受限
    ("inverse", (64, 64 + 16384), 3, 12345),  # blocked 求逆路径
    ("inverse", (64, 64 + 16383), 0, 1024),
    ("inverse", (16, 16 + 16384), 0, 1024),  # n<=32 不走 blocked 求逆
)


@pytest.fixture(scope="module")
def gap_binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted buffer-size queries")
    functions = ""
    for entry, source in LU_SOURCES:
        text = source.read_text(encoding="utf-8")
        start = text.index("aclsolverStatus_t " + entry + "(")
        end = text.index("\n}\n", start) + len("\n}\n")
        functions += text[start:end]
    directory = tmp_path_factory.mktemp("lu_row_gap")
    unit, binary = directory / "gap.cpp", directory / "gap"
    unit.write_text(GAP_PREAMBLE + functions + GAP_DRIVER, encoding="utf-8")
    subprocess.run(
        [compiler, "-std=c++17", "-w", str(unit), "-o", str(binary)], check=True
    )
    return binary


@pytest.mark.parametrize("name,shape,expected,lwork", GAP_CASES)
def test_buffer_size_rejects_row_gap_over_16_bits(
    gap_binary, name, shape, expected, lwork
):
    # 守卫被回退时：两个 16384 间隙的用例返回 SUCCESS 并写入 Lwork
    command = [str(gap_binary), *map(str, shape), name]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    assert completed.stdout.split() == ["RESULT", str(expected), str(lwork)]


@pytest.mark.parametrize("operator,dtype", OPERATORS)
def test_single_wrong_pivot_entry_fails(tmp_path, operator, dtype):
    """末主元 U[k,k] 偏 5%（恰 1/64 元素失配）：eps=1e-3 下判败，eps 放宽到 1e-1 才会放过。"""
    rng = np.random.default_rng(21)
    a, _, packed, pivots = lu_fixture(rng, dtype, 8, 8)
    packed[7, 7] = packed[7, 7] * 1.05
    write_lu_fixture(tmp_path, operator, a, packed, pivots)
    failed = run_verify(operator, 8, 8, tmp_path)
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "Wrong Indices: 1," in failed.stdout


VF_MATRICES = 3
VF_INSN = re.compile(
    r"MicroAPI::(?!UpdateMask|LocalMemBar)(\w+)(?:<[^>]*>)?\(([^;]*)\);"
)
VF_ADDR = re.compile(r"(\w+) \+ (\d+) \* matrices \+ lane")
VF_CALC = {
    "Neg": lambda _old, lhs, _rhs=0.0: -lhs,
    "Mul": lambda _old, lhs, rhs: lhs * rhs,
    "MulAddDst": lambda old, lhs, rhs: old + lhs * rhs,
    "Sub": lambda _old, lhs, rhs: lhs - rhs,
}


def vf_function(header, name):
    """从生成头文件中截取名为 name 的函数：从函数名起，到函数体收尾的右花括号之前。"""
    start = header.index(f" void {name}(")
    end = header.index("\n}\n", start)
    return header[start:end]


def run_vf_function(source, memory, lane):
    """按单个 lane 解释执行一段 SmallLapackRowsVF 函数体；内存按（元素下标 * matrices + lane）寻址。"""
    registers = {}
    for op, raw in VF_INSN.findall(source):
        args = raw.split(", ")[:-1]
        if op == "Duplicate":
            registers[args[0]] = float(args[1].rstrip("f"))
        elif op in ("LoadAlign", "StoreAlign"):
            address = args[1] if op == "LoadAlign" else args[0]
            base, offset = VF_ADDR.fullmatch(address).groups()
            index = int(offset) * VF_MATRICES + lane
            if op == "LoadAlign":
                registers[args[0]] = memory.get(base).item(index)
            else:
                memory.get(base)[index] = registers.get(args[1])
        else:
            operands = [registers.get(name) for name in args[1:]]
            assert None not in operands, f"{op} 读取了未写入的寄存器 {args[1:]}"
            assert op in VF_CALC, f"未支持的指令 {op}"
            old = registers.get(args[0]) if op == "MulAddDst" else 0.0
            registers[args[0]] = VF_CALC.get(op)(old, *operands)


def vf_row_functions(header, order):
    """按 SmallLapack{order}VF 包装函数里的调用顺序，返回它依次调用的各 Rows 函数的源码。"""
    wrapper = vf_function(header, f"SmallLapack{order}VF")
    return [
        vf_function(header, f"SmallLapack{order}Rows{first}VF")
        for first in re.findall(rf"SmallLapack{order}Rows(\d+)VF\(", wrapper)
    ]


def test_real_lu_fixed_vf_generator_inverts_small_lu(tmp_path):
    """解释执行生成的 SmallLapack4VF / SmallLapack8VF，结果必须等于 (L·U)^{-1}。"""
    # 守卫：scripts/generate_real_lu_fixed_vf.py 生成的直线代码的数值逻辑——取负（Neg）、乘加（MulAddDst）、
    # lu 的行优先下标、对角线从 r 取倒数。回退后的现象：该脚本不被任何 local hook 锚定，tests/host 没有
    # 用例运行它，Neg 丢失 / MulAddDst 退化成 Mul / 下标转置 / 对角线改读 lu 时 tests/host 仍全绿，
    # 950 上 4 / 8 阶实数 LU 求逆结果错误，只能靠真机发现。
    output = tmp_path / "real_lu_fixed_vf.hpp"
    script = str(ROOT / "scripts" / "generate_real_lu_fixed_vf.py")
    subprocess.run(
        [sys.executable, script, "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    header = output.read_text(encoding="utf-8")
    rng = np.random.default_rng(7)
    for order in (4, 8):
        # lu：严格下三角是 L 的乘子、对角线是 U 的原始主元、严格上三角是 U；r 是对角线的倒数
        lower = np.tril(rng.standard_normal((order, order)), -1)
        upper = np.triu(rng.standard_normal((order, order)), 1)
        pivots = rng.uniform(0.5, 2.0, order)
        # 其余 lane 填充明显不同的数值：下标里丢掉 "* matrices" 时才会读错
        lu = np.full(order * order * VF_MATRICES, 7.0)
        lu[0::VF_MATRICES] = (lower + upper + np.diag(pivots)).reshape(-1)
        r = np.full(order * VF_MATRICES, 7.0)
        r[0::VF_MATRICES] = 1.0 / pivots
        memory = {"lu": lu, "r": r, "x": np.full(order * order * VF_MATRICES, np.nan)}
        for source in vf_row_functions(header, order):
            run_vf_function(source, memory, lane=0)
        actual = memory.get("x")[0::VF_MATRICES].reshape(order, order)
        np.testing.assert_allclose(
            actual,
            np.linalg.inv((np.eye(order) + lower) @ (np.diag(pivots) + upper)),
            rtol=1e-6,
            atol=1e-7,
        )


# ---------------------------------------------------------------------------
# aclsolverSgetrf 执行入口的形状 / Device / 工作区守卫（src/sgetrf/sgetrf_host.cpp）
# 被测源码自匿名命名空间起的入口文本（FactorArgument / LaunchFactor / aclsolverSgetrf）原样拼到精简桩上编译：
# real_lu 校验器与 kernel 换成计数桩，每场景一行 RESULT <场景> <status> <info> <回写> <校验> <kernel 路径>。
SGETRF_SOURCE = ROOT / "src" / "sgetrf" / "sgetrf_host.cpp"
SGETRF_STUB = r"""#include <algorithm>
#include <cstdio>
using aclsolverHandle_t = void *; using aclrtStream = void *;
enum aclsolverStatus_t { ACLSOLVER_STATUS_SUCCESS = 0, ACLSOLVER_STATUS_INVALID_VALUE = 3,
                          ACLSOLVER_STATUS_EXECUTION_FAILED = 5, ACLSOLVER_STATUS_HANDLE_IS_NULLPTR = 9 };
static float g_a[1 << 12], g_ws[1 << 12], g_host_a[4], g_host_ws[4];
static int g_piv[64], g_info[1], g_host_piv[4], g_host_info[1], g_h = 0;
static int g_fills = 0, g_checks = 0, g_kernels = 0, g_fail = 0;
static const void *g_device[] = {g_a, g_ws, g_piv, g_info};  // 表内指针视为 Device，g_host_* 一律视为 Host
void real_lu_fill_info_do(void* info, int count, int value, aclrtStream) { ++g_fills; *(int*)info = value; }
// kernel 计数桩：g_kernels 记路径（1 普通 / 2 瘦板 / 4 blocked），g_fail 模拟 blocked kernel 返回非 0
void real_lu_factor_do(void*, int, int, int, void*, void*, aclrtStream) { g_kernels = 1; }
void real_lu_thin_factor_do(void*, void*, int, int, int, void*, void*, aclrtStream) { g_kernels = 2; }
int real_lu_blocked_factor_do(void*, void*, void*, void*, int, int, int, aclrtStream) { g_kernels = 4; return g_fail; }
namespace real_lu
{
inline aclrtStream Stream(aclsolverHandle_t handle) { return handle; }
inline bool Device(const void *pointer) { return std::find(g_device, g_device + 4, pointer) != g_device + 4; }
inline bool ThinFactor(int m, int n) { return m <= 32 && n > 128 && n > m; }  // ThinFactor / BlockedFactor 照抄
inline bool BlockedFactor(int m, int n) { long long p = (m + 7) / 8 * 8; return m >= 64 && n >= 64 && p * n > 32768; }
inline int FactorWorkspace(int m, int n)  // 只保留溢出判定（blocked 分支的公式与本用例无关）
{
    long long size = static_cast<long long>((m + 7) / 8 * 8) * n;
    if (size > 2147483647) return -1;
    return static_cast<int>(size);
}
#define OK(name, args, ...) inline aclsolverStatus_t name args{__VA_ARGS__; return ACLSOLVER_STATUS_SUCCESS; }
OK(Launched, (), )
OK(CheckSingle, (aclsolverHandle_t, int, int, float *, int, int *, float *, int, int *, bool), ++g_checks)
OK(CheckFinite, (aclsolverHandle_t, const void *, int, int, int, int, bool, int *, int), ++g_checks)
inline aclsolverStatus_t GuardStream(aclsolverHandle_t handle, aclrtStream &stream)
{
    if (handle == nullptr) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;  // 未绑定流分支依赖 aclsolverGetStream，不在范围
    stream = handle; return ACLSOLVER_STATUS_SUCCESS;
}
inline aclsolverStatus_t Invalid(aclsolverHandle_t handle, int *info, int count, int argument)
{
    if (Device(info)) real_lu_fill_info_do(info, count, -argument, handle);
    return ACLSOLVER_STATUS_INVALID_VALUE;
}
OK(EmptyInfo, (aclsolverHandle_t handle, int *info, int count), real_lu_fill_info_do(info, count, 0, handle))
}  // namespace real_lu
#include "sgetrf_entry.inc"
int main()
{
    for (int mode = 0; mode < 18; ++mode)
    {
        g_fills = g_checks = g_kernels = g_fail = 0;
        aclsolverHandle_t handle = &g_h; int m = 8, n = 8, lda = 8; auto *a = g_a, *work = g_ws;
        auto *piv = g_piv, *info = g_info;
        switch (mode)
        {
            case 0: m = -1; break; case 1: m = lda = 8193; break; case 2: n = -1; break;
            case 3: m = lda = 8192; n = 262144; break; case 4: a = g_host_a; break; case 5: lda = 7; break;
            case 6: m = 16; n = 256; lda = 16 + 16384; break; case 7: work = g_host_ws; break; case 8: piv = g_host_piv; break;
            case 9: info = g_host_info; break; case 11: n = 0; break; case 10: m = 0; break;
            case 13: m = 16; n = 256; lda = 16; break; case 14: m = n = lda = 256; break; case 15: handle = nullptr; break;
            case 16: m = n = lda = 256; g_fail = 1; break; case 17: m = 16; n = 256; lda = 16 + 16383; break;
        }
        g_info[0] = g_host_info[0] = -99; auto status = aclsolverSgetrf(handle, m, n, a, lda, work, piv, info);  // 哨兵
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), *info, g_fills, g_checks, g_kernels);
    }
}
"""
SGETRF_CASES = (
    "0 3 -1 1 0 0|1 3 -1 1 0 0|2 3 -2 1 0 0|3 3 -2 1 0 0|4 3 -3 1 0 0|5 3 -4 1 0 0|6 3 -4 1 0 0|"
    "7 3 -5 1 0 0|8 3 -6 1 0 0|9 3 -99 0 0 0|10 0 0 1 0 0|11 0 0 1 0 0|12 0 -99 0 2 1|13 0 -99 0 2 2|"
    "14 0 -99 0 2 4|15 9 -99 0 0 0|16 5 -99 0 2 4|17 0 -99 0 2 2"
)


@pytest.fixture(scope="module")
def sgetrf_entry(tmp_path_factory):
    """Splice the real sgetrf entry text onto the stub, compile, run, and map each scenario to its RESULT fields."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted sgetrf entry")
    text = SGETRF_SOURCE.read_text(encoding="utf-8")
    start = text.index("namespace\n{")
    tmp = tmp_path_factory.mktemp("sgetrf_entry")
    (tmp / "sgetrf_entry.inc").write_text(text[start:], encoding="utf-8")
    (tmp / "sgetrf_driver.cpp").write_text(SGETRF_STUB, encoding="utf-8")
    exe = str(tmp / "sgetrf_entry")
    cmd = [compiler, "-std=c++17", "-I.", "sgetrf_driver.cpp", "-o", "sgetrf_entry"]
    subprocess.run(cmd, cwd=tmp, check=True)
    run = subprocess.run([exe], capture_output=True, text=True, check=True)
    return {" ".join(line.split()[1:]) for line in run.stdout.splitlines()}


@pytest.mark.parametrize("case", SGETRF_CASES.split("|"))
def test_sgetrf_entry_guards(sgetrf_entry, case):
    """非法入参被 FactorArgument 拒绝并按参数序号回写 devInfo；空问题只回写 0；下发失败不报成功。"""
    assert case in sgetrf_entry, case
