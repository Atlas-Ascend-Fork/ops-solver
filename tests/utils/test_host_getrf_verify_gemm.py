# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""getrf 系 verify：gemm 等价性（#781）；主元置换、共享比对与失配明细（#853）。

cgetrf 已迁到声明式框架（tests/cgetrf/st/），其存量防护等价地重跑在公共
``solver_smoke.compare`` 的 ``lu_product`` / ``lu_residual`` 上；sgetrf 仍是
basic-mode，保留经 ``data/verify_result.py`` 的子进程回归。
"""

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

import getrf_verify_utils as shared

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "common"))
from solver_smoke import compare as smoke_compare  # noqa: E402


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
    "rebuild,complex_values", [("script", False), ("declared", True)]
)
def test_gemm_matches_elementwise_reference(rebuild, complex_values, shape):
    """BLAS 分块 gemm 与 master 逐元素三重循环在两种实现下逐字等价（#781）。"""
    a = sample(shape, complex_values)
    expected = reference_gemm(a)
    if rebuild == "script":
        # sgetrf 仍是 basic-mode：判据走存量 verify_result.py 的 gemm
        module = runpy.run_path(str(ROOT / "tests/sgetrf/data/verify_result.py"))
        actual = module["gemm"](a)
    else:
        # cgetrf 迁移后判据在公共模块上：lu_product 与 legacy gemm 同源
        actual = smoke_compare.lu_product(a)
    assert actual.dtype == expected.dtype
    # 求和次序不同带来的 float32/complex64 舍入差异，远低于 verify 的 eps=1e-3
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_cgetrf_large_finite_reference_rejects_zero():
    """存储 dtype 顶格（3e38）的有限参考：等价因子通过，零因子必须判败（#781）。"""
    original = np.array([[3e38 + 3e38j]], dtype=np.complex64)
    pivots = np.array([1], dtype=np.int32)
    passed, detail = smoke_compare.lu_residual(original, pivots, original, 1e-3, 1e-4)
    assert passed, detail
    passed, detail = smoke_compare.lu_residual(
        np.zeros_like(original), pivots, original, 1e-3, 1e-4
    )
    assert not passed
    assert detail["mismatch_rate"] > 1e-4


OPERATORS = (("sgetrf", np.float32),)


@pytest.mark.parametrize("operator,dtype", OPERATORS)
def test_verify_rejects_extra_dimensions(tmp_path, operator, dtype):
    data = tmp_path / "tests" / operator / "data"
    for folder in ("input", "output"):
        (data / folder).mkdir(parents=True)
        np.array([2], dtype=dtype).tofile(data / folder / "A_gm.bin")
    np.array([1], dtype=np.uint32).tofile(data / "output/W_gm.bin")
    command = [sys.executable, str(ROOT / "tests" / operator / "data/verify_result.py")]

    def run(*args):
        return subprocess.run(
            [*command, *args], cwd=tmp_path, capture_output=True, text=True, check=False
        )

    normal = run("1", "1")
    assert normal.returncode == 0, normal.stdout + normal.stderr
    extra = run("1", "1", "typo")
    assert extra.returncode == 1
    assert "expected at most two matrix dimensions" in extra.stdout + extra.stderr
    nonpositive = run("0", "1")
    assert nonpositive.returncode == 1
    assert (
        "matrix dimensions must be positive" in nonpositive.stdout + nonpositive.stderr
    )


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
    target = directory / "tests" / operator / "data"
    (target / "input").mkdir(parents=True)
    (target / "output").mkdir()
    a.tofile(target / "input/A_gm.bin")
    packed.tofile(target / "output/A_gm.bin")
    pivots.tofile(target / "output/W_gm.bin")


def run_verify(operator, m, n, directory):
    """以 directory 为 cwd 运行 verify。"""
    script = ROOT / "tests" / operator / "data/verify_result.py"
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


def test_report_mismatches_counts_nonfinite_references(caplog):
    """参考含 NaN 必计入失配（#1725）：ratio 为 NaN 不再掩盖损坏的 golden，有限不等的元素仍按 ratio 判定。"""
    reference = np.array([[np.nan, 1.0], [1.0, 2.0]], dtype=np.float32)
    actual = np.ones((2, 2), dtype=np.float32)
    with caplog.at_level(logging.INFO):
        total = shared.report_mismatches(reference, actual, 1e-3, shared.format_real)
    lines = [record.getMessage() for record in caplog.records]
    assert total == 2
    assert lines[0] == "index: 0, 0, golden: nan, actual: 1.0000, ratio: nan"
    assert lines[1] == "index: 1, 1, golden: 2.0000, actual: 1.0000, ratio: 0.5000"


def test_sgetrf_verify_uses_the_shared_helper():
    """sgetrf 的 verify 取用 getrf_verify_utils 的比对口径（cgetrf 已迁声明式框架）。"""
    module = runpy.run_path(str(ROOT / "tests/sgetrf/data/verify_result.py"))
    assert module["report_mismatches"] is shared.report_mismatches
    assert "error_ratio" not in module or module["error_ratio"] is shared.error_ratio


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
inline bool BlockedFactorLegacy(int m, int n) { return m >= 64 && n >= 64 && static_cast<long long>((m + 7) / 8 * 8) * n > 32768; }
inline bool BlockedFactor(int m, int n) { return BlockedFactorLegacy(m, n); }
// 与 real_lu_runtime.h 同款（UT 编译无 950 宏，非 950 分支，issue #1493）
inline bool BlockedCapacityFits(int m, int n)
{
    constexpr long long budget = 196608;
    long long stride = (static_cast<long long>(m) + 63) / 64 * 64;
    long long pitch = ((static_cast<long long>(m) + 127) / 128 * 128 + 128 + 7) / 8 * 8;
    if (pitch * 4 > budget || stride * 2 * 4 + 576 > budget)
    {
        return false;
    }
    if (m > 16392)  // 非 950 subtract 核约束（floatsPerBuffer=16384，width 最小 8）
    {
        return false;
    }
    return ((static_cast<long long>(m) + 7) / 8 * 8) * 4 <= budget;
}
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
    # lu 的行优先下标、对角线从 r 取倒数。回退后的现象：该脚本不被任何 local hook 锚定，Host 回归 没有
    # 用例运行它，Neg 丢失 / MulAddDst 退化成 Mul / 下标转置 / 对角线改读 lu 时 Host 回归 仍全绿，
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


# ---- 16..32 阶分块路径的数值守卫 ----
# 16..32 阶走 chunk_upper/chunk_lower/chunk_wrapper 分支，
# 没有任何 Host 用例运行过生成的 Chunked 函数；这里逐指令解释执行，
# 捕捉 Neg 丢失、MulAddDst 退化、下标转置、调用序错排等只能靠 950 真机暴露的回归。


@pytest.fixture(scope="module")
def chunked_header(tmp_path_factory):
    output = tmp_path_factory.mktemp("chunked_vf") / "real_lu_fixed_vf.hpp"
    script = ROOT / "scripts" / "generate_real_lu_fixed_vf.py"
    subprocess.run([sys.executable, script, "--output", str(output)], check=True)
    return output.read_text(encoding="utf-8")


def chunk_lines(body):
    kept = []
    for raw in body.splitlines():
        line = raw.strip()
        if line and not line.startswith("//"):
            kept.append(line)
    return kept


def chunk_function(header, name):
    start = header.index(f" void {name}(")
    end = header.index("\n}\n", start)
    return header[start:end]


def chunk_eval(expr, env):
    builtins = {"__builtins__": {"int": int, "float": float}}
    return eval(re.sub(r"static_cast<uint\d+_t>", "int", expr), builtins, dict(env))


def chunk_statements(body):
    lines = chunk_lines(body)

    def block(pos):
        out = []
        while pos < len(lines):
            line = lines[pos]
            if line == "}":
                return out, pos + 1
            conditional = re.match(r"if \(row < (\d+)\) \{$", line)
            if conditional:
                child, pos = block(pos + 1)
                out.append(("if", int(conditional.group(1)), child))
                continue
            loop = re.match(r"for \(uint16_t k = (.+); k < (.+); \+\+k\) \{$", line)
            if loop:
                child, pos = block(pos + 1)
                out.append(("for", loop.group(1), loop.group(2), child))
                continue
            insn = VF_INSN.search(line)
            if insn:
                out.append(("insn", insn.group(1), insn.group(2)))
                pos += 1
                continue
            if re.match(r"MicroAPI::RegTensor|auto valid|MicroAPI::LocalMemBar", line):
                pos += 1
                continue
            raise AssertionError(f"分块函数出现未支持的指令: {line}")
        return out, pos

    return block(0)[0]


def run_chunk_insn(stmt, memory, pointers, registers, env):
    _, op, raw = stmt
    args = [part.strip() for part in raw.split(",")]
    if op == "Duplicate":
        registers[args[0]] = float(args[1].rstrip("f"))
    elif op == "Neg":
        registers[args[0]] = -registers[args[1]]
    elif op in ("LoadAlign", "StoreAlign"):
        address = args[1] if op == "LoadAlign" else args[0]
        base, expr = re.fullmatch(r"(\w+) \+ (.+)", address).groups()
        array, offset = pointers[base]
        index = offset + chunk_eval(expr, env)
        if op == "LoadAlign":
            registers[args[0]] = float(memory[array][index])
        else:
            memory[array][index] = registers[args[1]]
    elif op == "Mul":
        registers[args[0]] = registers[args[1]] * registers[args[2]]
    elif op == "Sub":
        registers[args[0]] = registers[args[1]] - registers[args[2]]
    else:  # MulAddDst
        registers[args[0]] += registers[args[1]] * registers[args[2]]


def run_chunk(statements, memory, pointers, registers, env):
    for stmt in statements:
        if stmt[0] == "if":
            if env["row"] < stmt[1]:
                run_chunk(stmt[2], memory, pointers, registers, env)
        elif stmt[0] == "for":
            for k in range(chunk_eval(stmt[1], env), chunk_eval(stmt[2], env)):
                env["k"] = k
                run_chunk(stmt[3], memory, pointers, registers, env)
        else:
            run_chunk_insn(stmt, memory, pointers, registers, env)


def chunk_pointer(token, pointers, env):
    if token in pointers:
        return pointers[token]
    match = re.fullmatch(r"(\w+) \+ (.+)", token)
    if match:
        array, offset = pointers[match.group(1)]
        return (array, offset + chunk_eval(match.group(2), env))
    return chunk_eval(token, env)


def chunk_close_of(seq, header_index):
    depth = 1
    for i in range(header_index + 1, len(seq)):
        depth += seq[i].endswith("{") - (seq[i] == "}")
        if depth == 0:
            return i
    raise AssertionError("Chunked wrapper 缺少闭合花括号")


def chunk_bind(name, raw_args, header, pointers, env, memory, funcs):
    if name not in funcs:
        func = chunk_function(header, name)
        open_paren = func.index("(")
        body_start = func.index("{") + 1
        sig_start = open_paren + 1
        sig_end = func.index(")", open_paren)
        body = func[body_start:]
        sig = func[sig_start:sig_end]
        params = [p.strip().split()[-1].lstrip("*") for p in sig.split(",")]
        funcs[name] = (params, chunk_statements(body))
    params, statements = funcs[name]
    local_ptrs, local_env = dict(pointers), {}
    for param, token in zip(params, [a.strip() for a in raw_args.split(",")]):
        value = chunk_pointer(token, pointers, env)
        if isinstance(value, tuple):
            local_ptrs[param] = value
        else:
            local_env[param] = value
    run_chunk(statements, memory, local_ptrs, {}, {**env, **local_env})


def chunk_exec(seq, pointers, env, header, memory, funcs):
    i = 0
    while i < len(seq):
        line = seq[i]
        if line.startswith("const uint16_t pitch") or "reinterpret_cast" in line:
            i += 1
            continue
        auto = re.match(r"auto (\w+) = (.+);$", line)
        if auto:
            array, offset = chunk_pointer(auto.group(2), pointers, env)
            pointers[auto.group(1)] = (array, offset)
            i += 1
            continue
        count = re.match(r"uint32_t count = .*\((.+) \? (.+) : (.+)\);$", line)
        if count:
            cond, yes, no = count.groups()
            env["count"] = chunk_eval(f"({yes}) if ({cond}) else ({no})", env)
            i += 1
            continue
        lp = re.match(r"for \(.+ (\w+) = (\d+); .+ < (.+); .+ \+= (\d+)\)", line)
        if lp:
            var, start, step = lp.group(1), int(lp.group(2)), int(lp.group(4))
            stop = lp.group(3)
            stop_value = int(stop) if stop.isdigit() else chunk_eval(stop, env)
            end = chunk_close_of(seq, i)
            body_start = i + 1
            for value in range(start, stop_value, step):
                env[var] = value
                chunk_exec(seq[body_start:end], pointers, env, header, memory, funcs)
            i = end + 1
            continue
        if line.startswith("SmallLapack"):
            name, _, rest = line.partition("(")
            args = rest[: rest.rindex(")")]
            chunk_bind(name, args, header, pointers, env, memory, funcs)
            i += 1
            continue
        raise AssertionError(f"Chunked wrapper 出现未支持的语句: {line}")


def run_chunked_wrapper(header, order, memory, matrices):
    text = chunk_function(header, f"SmallLapack{order}Chunked")
    body_start = text.index("{") + 1
    lines = chunk_lines(text[body_start:])
    pointers = {"lu": ("lu", 0), "x": ("x", 0), "r": ("r", 0)}
    env = {"matrices": matrices, "wave": 0, "pitch": matrices}
    funcs = {}
    chunk_exec(lines, pointers, env, header, memory, funcs)


@pytest.mark.parametrize("order", range(16, 33))
def test_real_lu_fixed_vf_generator_inverts_chunked_lu(chunked_header, order):
    """生成的 SmallLapack{order}Chunked 解释执行结果必须等于 (L·U)^{-1}。"""
    rng = np.random.default_rng(13)
    lower = np.tril(rng.standard_normal((order, order)), -1)
    upper = np.triu(rng.standard_normal((order, order)), 1)
    pivots = rng.uniform(0.5, 2.0, order)
    # DiagonalReciprocals 约定：inv 全 0、对角线=主元倒数；哨兵 lane 捕捉下标丢失。
    lu = np.full(order * order * VF_MATRICES, 7.0)
    lu[0::VF_MATRICES] = (lower + upper + np.diag(pivots)).reshape(-1)
    r = np.full(order * VF_MATRICES, 7.0)
    r[0::VF_MATRICES] = 1.0 / pivots
    inv = np.zeros(order * order * VF_MATRICES)
    inv[(np.arange(order) * order + np.arange(order)) * VF_MATRICES] = r[0::VF_MATRICES]
    memory = {"lu": lu, "x": inv, "r": r}
    run_chunked_wrapper(chunked_header, order, memory, VF_MATRICES)
    actual = inv[0::VF_MATRICES].reshape(order, order)
    expected = np.linalg.inv((np.eye(order) + lower) @ (np.diag(pivots) + upper))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_sgetrf_finite_product_after_cancellation(tmp_path):
    # The last dot product is 0.75*f + 0.75*f - f.
    f = 3 * 2.0**126
    a = np.array([[1, 0, f], [0, 1, f], [0.75, 0.75, f / 2]], dtype=np.float32)
    packed = a.copy()
    packed[2, 2] = -f
    write_lu_fixture(
        tmp_path, "sgetrf", a, packed, np.array([1, 2, 3], dtype=np.uint32)
    )
    result = run_verify("sgetrf", 3, 3, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Wrong Indices: 0" in result.stdout


@pytest.mark.parametrize("valid", [True, False])
def test_lu_strong_cancellation(tmp_path, valid):
    p = 2.0**54
    packed = np.eye(32, dtype=np.float32) * p
    packed[:4, 4] = [2 * p, 4, -4, -2 * p]
    original = packed.copy()
    original[5, :5] = [p / 2] * 4 + [-2]
    packed[5, :5] = [0.5] * 4 + [-2 / p if valid else 0]
    pivots = np.arange(1, 33, dtype=np.uint32)
    write_lu_fixture(tmp_path, "sgetrf", original, packed, pivots)
    result = run_verify("sgetrf", 32, 32, tmp_path)
    assert (result.returncode == 0) == valid, result.stdout + result.stderr
    assert smoke_compare.lu_residual(packed, pivots, original, 1e-3)[0] == valid
    complex_lu = packed.astype(np.complex64)
    complex_lu[:5, 4] *= 1j
    assert smoke_compare.lu_product(complex_lu)[5, 4] == (-2j if valid else 0)
