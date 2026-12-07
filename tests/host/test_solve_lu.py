# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：lu_verify_utils 的 LU 参考解计算（issue #635）。"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

from test_cholesky_scratch_stream_guard import LU_STUB

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "utils"))
from lu_verify_utils import backward_substitution, forward_substitution, solve_lu

ROOT = Path(__file__).resolve().parents[2]


def _lu_from_matrix(a):
    """构造 packed LU（L 严格下三角 + U 上三角）与 0-based 单位主元。"""
    n = a.shape[0]
    lu = np.tril(a, -1) + np.triu(a)
    piv = np.arange(n, dtype=np.int32)  # 0-based identity（load_pivots 输出格式）
    return lu, piv


def test_forward_substitution_diagonal():
    n = 4
    lu = np.triu(np.eye(n, dtype=np.float32))  # 上三角=I → forward 什么都不做
    piv = np.arange(n, dtype=np.int32)  # 0-based identity（load_pivots 输出格式）
    b = np.arange(n, dtype=np.float32)
    y = forward_substitution(lu, b.reshape(-1, 1), piv)
    # L=I（下三角无值），forward 保持 b 不变
    np.testing.assert_allclose(y.ravel(), b, atol=1e-6)


def test_backward_substitution_identity():
    n = 4
    lu = np.eye(n, dtype=np.float32)  # U=I → x=y
    y = np.arange(n, dtype=np.float32)
    x = backward_substitution(lu, y.reshape(-1, 1))
    np.testing.assert_allclose(x.ravel(), y, atol=1e-6)


def test_solve_lu_diagonal_system():
    n = 8
    rng = np.random.RandomState(42)
    a = np.diag(rng.rand(n).astype(np.float32) + 1.0)  # 对角占优
    lu, piv = _lu_from_matrix(a)
    b = rng.rand(n).astype(np.float32)
    x = solve_lu(lu, b.reshape(-1, 1), piv)
    expected = np.linalg.solve(
        a.astype(np.float64), b.reshape(-1, 1).astype(np.float64)
    )
    np.testing.assert_allclose(x.ravel(), expected.ravel(), rtol=1e-4, atol=1e-5)


def test_solve_lu_identity():
    n = 4
    lu = np.eye(n, dtype=np.float32)
    piv = np.arange(n, dtype=np.int32)  # 0-based identity（load_pivots 输出格式）
    b = np.arange(n, dtype=np.float32)
    x = solve_lu(lu, b.reshape(-1, 1), piv)
    np.testing.assert_allclose(x.ravel(), b, atol=1e-6)


def test_forward_substitution_real_lower():
    """L 有严格下三角非零值：Ly=b 有非平凡解。"""
    n = 3
    lu = np.array(
        [
            [1.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 4.0, 1.0],
        ],
        dtype=np.float32,
    )
    piv = np.arange(n, dtype=np.int32)
    b = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    y = forward_substitution(lu, b, piv)
    # 手工解 Ly=b：y0=1, y1=2-2*1=0, y2=3-3*1-4*0=0
    np.testing.assert_allclose(y.ravel(), [1.0, 0.0, 0.0], atol=1e-6)


def test_backward_substitution_real_upper():
    """U 有非对角非零值：Ux=y 有非平凡解。"""
    lu = np.array(
        [
            [2.0, 1.0, 3.0],
            [0.0, 2.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    y = np.array([[2.0], [2.0], [1.0]], dtype=np.float32)
    x = backward_substitution(lu, y)
    # 手工解 Ux=y：x2=1, x1=(2-1)/2=0.5, x0=(2-0.5-3)/2=-0.75
    np.testing.assert_allclose(x.ravel(), [-0.75, 0.5, 1.0], atol=1e-5)


def test_solve_lu_full_system():
    """完整非退化 LU：solve_lu 结果与 numpy.linalg.solve 一致。"""
    n = 4
    rng = np.random.RandomState(7)
    a = rng.rand(n, n).astype(np.float32) + np.eye(n, dtype=np.float32) * n
    b = rng.rand(n, 1).astype(np.float32)
    # 用 numpy 的 LU 分解提取 L（严格下三角）和 U（上三角）
    import scipy.linalg as sla

    lu_packed, piv_scipy = sla.lu_factor(a.astype(np.float64))
    # scipy lu_factor 的 piv 是 0-based（部分主元时值域 [i, n-1]，与 load_pivots 输出同格式）
    piv_0based = piv_scipy.astype(np.int32)
    # scipy 的 lu_packed: 上三角为 U，严格下三角为 L 的系数
    lu = np.tril(lu_packed, -1) + np.triu(lu_packed)
    # 已在上面直接构造 piv_0based
    x = solve_lu(lu, b, piv_0based)
    expected = np.linalg.solve(a.astype(np.float64), b.astype(np.float64))
    np.testing.assert_allclose(x.ravel(), expected.ravel(), rtol=1e-3, atol=1e-4)


def _pivoted_lu(seed, n, complex_values):
    """非对角占优矩阵的 LU：部分主元法必然产生非单位 piv，使行交换路径被真实触发。"""
    rng = np.random.RandomState(seed)
    a = rng.rand(n, n)
    b = rng.rand(n, 2)
    if complex_values:
        a = a + 1j * rng.rand(n, n)
        b = b + 1j * rng.rand(n, 2)
    lu, piv = scipy.linalg.lu_factor(a)
    assert not np.array_equal(piv, np.arange(n)), "piv is identity, no real pivot swap"
    return a, b, lu, piv.astype(np.int32)


@pytest.mark.parametrize("trans", (0, 1))
def test_solve_lu_real_pivot_swaps_match_numpy(trans):
    """piv 非单位时 trans=0/1 的参考解仍与 numpy 一致（行交换与逆置换均被真实触发）。"""
    a, b, lu, piv = _pivoted_lu(11, 6, False)
    x = solve_lu(lu, b, piv, trans)
    expected = np.linalg.solve(a if trans == 0 else a.T, b)
    np.testing.assert_allclose(x, expected, rtol=1e-10, atol=1e-10)


def test_solve_lu_conjugate_transpose_chain_matches_numpy():
    """trans=2（A^H·x=b）链对复数三角因子取共轭，并按 P^T 还原解序。"""
    a, b, lu, piv = _pivoted_lu(12, 6, True)
    x = solve_lu(lu, b, piv, 2)
    np.testing.assert_allclose(
        x, np.linalg.solve(a.conj().T, b), rtol=1e-10, atol=1e-10
    )


def test_solve_lu_conjugate_transpose_crosses_row_block_boundary():
    """trans=2 在 n 超过 256 行分块阈值时，块间整体矩阵乘的三角因子同样取共轭。"""
    a, b, lu, piv = _pivoted_lu(14, 300, True)
    x = solve_lu(lu, b, piv, 2)
    np.testing.assert_allclose(x, np.linalg.solve(a.conj().T, b), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("trans", (0, 1))
def test_solve_lu_crosses_row_block_boundary(trans):
    """n 超过 256 行分块阈值时块间整体矩阵乘的参考解仍正确（issue #612 的分块路径）。"""
    a, b, lu, piv = _pivoted_lu(13, 300, False)
    x = solve_lu(lu, b, piv, trans)
    expected = np.linalg.solve(a if trans == 0 else a.T, b)
    np.testing.assert_allclose(x, expected, rtol=1e-9, atol=1e-9)


# ---- 复数单矩阵 LU 分解入口（aclsolverCgetrf / aclsolverCgetrf_bufferSize）的入参守卫（#265 / 检视 #665）----
# !916 只守护了缓冲区重叠；这里复用同一份 ACL 桩（test_cholesky_scratch_stream_guard.LU_STUB）编译 cgetrf 翻译单元。
# 每场景一行：RESULT <场景> <status> <devInfo[0]> <查询写回的 Lwork> <FillInfo 次数> <计算 kernel 次数>（哨兵 -99 / -7 表示 Host 未回写）。
CGETRF_DRIVER = r"""static aclFloatComplex g_device[1 << 17];
static int g_fills = 0, g_kernels = 0, g_unbound = 0;
void ComplexSolverFillInfo(int* info, int, int value, uint32_t, void*) { ++g_fills; *info = value; }
void ComplexSolverGetrf(ComplexSolverShape, void*, void*, int*, int*, uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = h;  // 句柄即流令牌；g_unbound 充当「已创建但未绑定流」的句柄
    if (h == &g_unbound) *s = nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    for (int mode = 0; mode < 16; ++mode) {
        g_fills = g_kernels = 0;
        aclsolverHandle_t handle = &g_fills;
        // (800,16)：A [0,102400)，pivots [786432,786496)，Workspace [110592,381024) 字节，互不重叠
        auto* a = g_device;
        auto* work = a + 13824;
        auto* pivots = reinterpret_cast<int*>(a + 98304);
        int* devInfo = pivots + 16;
        int m = 4, n = 4;
        int queried = -7, *lworkOut = &queried;
        if (mode == 2) n = 8193;  // n 超上限
        if (mode >= 5) { m = 800; n = 16; }  // 分布式面板路径 work=33792
        if (mode == 1 || mode == 12) m = 4097;  // m 超上限
        if (mode == 4 || mode == 5) work = nullptr;  // 小形状 work=0 可空；分布式面板路径 Workspace 为空
        if (mode == 6) pivots = nullptr;  // devIpiv 可空
        if (mode == 7) { m = 0; a = nullptr; work = nullptr; pivots = nullptr; }  // m=0
        if (mode == 8) { n = 0; a = nullptr; work = nullptr; pivots = nullptr; }  // n=0
        int lda = std::max(1, m);
        if (mode == 3) lda = 3;  // lda < m
        if (mode == 9) devInfo = reinterpret_cast<int*>(reinterpret_cast<uintptr_t>(g_device + 49152) + 2);  // 未对齐
        if (mode == 11) lworkOut = nullptr;  // 查询入口 Lwork 为空
        if (mode == 13) handle = &g_unbound;  // 未绑定流
        if (mode == 14) m = -1; if (mode == 15) n = -1;  // 负形状
        devInfo[0] = -99;
        aclsolverStatus_t status;
        if (mode < 10 || mode >= 14) status = aclsolverCgetrf(handle, m, n, a, lda, work, pivots, devInfo);
        else status = aclsolverCgetrf_bufferSize(handle, m, n, a, lda, lworkOut);
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), devInfo[0], queried, g_fills, g_kernels);
    }
}
"""


@pytest.fixture(scope="module")
def cgetrf_guards(tmp_path_factory):
    """Compile the cgetrf Host translation unit against LU_STUB and map every scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("cgetrf_guards")
    (stubs / "acl").mkdir()
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(LU_STUB, encoding="utf-8")
    (stubs / "tiling/platform/platform_ascendc.h").write_text(
        '#include "acl/acl.h"\n', encoding="utf-8"
    )
    out = stubs / "cgetrf"
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(out)]
    cmd += ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(ROOT / "src" / "cgetrf" / "cgetrf_host.cpp"), "-"]
    subprocess.run(cmd, input=CGETRF_DRIVER, text=True, check=True)
    run = subprocess.run([str(out)], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines()]
    results = {int(row[1]): " ".join(row[2:]) for row in rows}
    assert len(results) == 16, run.stdout + run.stderr
    return results, dict(enumerate(CGETRF_EXPECTED.split("|")))


# 场景 → 期望的 RESULT 字段。0：正向对照；1~3：m 超上限 / n 超上限 / lda<m 回写 -1 / -2 / -4；4：小形状 work=0，
# Workspace 可空；5：分布式面板路径 Workspace 为空回写 -5；6：devIpiv 可空；7 / 8：m=0 / n=0 只回写 0、不校验空指针、
# 不下发 kernel；9：devInfo 未对齐，不下发；10~13：查询入口——写回 Lwork=33792，Lwork 为空 / 形状非法不写回，未绑定流可用；
# 14 / 15：m<0 / n<0 回写 -1 / -2。
CGETRF_EXPECTED = (
    "0 0 -7 1 1|3 -1 -7 1 0|3 -2 -7 1 0|3 -4 -7 1 0|0 0 -7 1 1|3 -5 -7 1 0|0 0 -7 1 1|0 0 -7 1 0|"
    "0 0 -7 1 0|3 -99 -7 0 0|0 -99 33792 0 0|3 -99 -7 0 0|3 -99 -7 0 0|0 -99 33792 0 0|3 -1 -7 1 0|3 -2 -7 1 0"
)


@pytest.mark.parametrize("mode", range(16))
def test_cgetrf_entry_guards(cgetrf_guards, mode):
    # 守卫被回退时：越界形状不再回写 -1 / -2 / -4，空 Workspace / 未对齐的 devInfo 被放行下发，
    # m=0 / n=0 的调用带着空指针进入校验或下发 kernel，查询入口对空 Lwork 解引用。
    results, expected = cgetrf_guards
    assert results.get(mode) == expected.get(mode)
