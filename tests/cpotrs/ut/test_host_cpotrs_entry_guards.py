# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest

from cholesky.entry_test_support import run_entry_scenarios


# ---- 复数 Cholesky 三角求解入口（src/cpotrs/arch35/cpotrs.cpp）的入参守卫 ----
# Host 翻译单元与 src/utils/aclsolver_scratch.cpp（ReportError / AcquireScratch，含空流守卫）用 -include 整体编译到精简
# ACL 桩上：SolveArg / DeviceSpan / LaunchStatus / AcquireScratch 为真实实现，仅设备侧 TU 的 Finish（空 info 拒绝、否则
# 预写 info[0] = -argument）与 Solve 换成计数桩。RESULT 各列：场景 / status / info[0] / 预写 / kernel / 分配次数。
CPLX_DRIVER = r"""using C = aclsolverFloatComplex; static C g_a[1 << 14], g_b[1 << 12];
static int g_writes = 0, g_kernels = 0;
namespace Cholesky {
aclsolverStatus_t Finish(aclsolverHandle_t, int* info, int argument) {
    if (!info) return ACLSOLVER_STATUS_INVALID_VALUE;
    *info = -argument; ++g_writes;
    return argument ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS; }
void Solve(aclrtStream, bool, int, int, const C*, const C* const*, int, C*, C**, int, int, C*) { ++g_kernels; }
bool UseBufferedSolve(int, int, int) { return false; }
}  // namespace Cholesky
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = g_unbound ? nullptr : h;
    return ACLSOLVER_STATUS_SUCCESS; }
int main() { for (int mode = 0; mode < 19; ++mode) {
    g_writes = g_kernels = g_allocs = g_infoHost = g_unbound = 0; g_info[0] = -99; g_hostPtr = nullptr;
    _aclsolver_handle st; aclsolverHandle_t handle = &st; aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER;
    int n = 200, nrhs = 1; int* info = g_info; C* a = g_a; C* b = g_b;
    if (mode == 1) n = 4097; if (mode == 9 || mode == 10) n = 4; if (mode == 10) n = 0; if (mode == 16) n = 4;
    int lda = n > 0 ? n : 1, ldb = lda; if (mode == 0) uplo = aclsolverFillMode_t(2); if (mode == 2) nrhs = 129;
    if (mode == 3) a = nullptr; if (mode == 4) lda = 1; if (mode == 5) b = nullptr; if (mode == 6) ldb = 1;
    if (mode == 17) lda = 16385; if (mode == 18) ldb = 16385;  // ld 超 uint16 行间隙上界（issue #1658）
    if (mode == 7) info = nullptr; if (mode == 8) g_infoHost = 1; if (mode == 9 || mode == 10) nrhs = 2;
    if (mode == 11) nrhs = 0; if (mode == 12) g_unbound = 1; if (mode == 16) { nrhs = 2; ldb = 4096; g_span = 1000; }
    if (mode == 13) g_hostPtr = a; if (mode == 14) g_hostPtr = b; if (mode == 15) g_span = 4;
    aclsolverStatus_t status = aclsolverCpotrs(handle, uplo, n, nrhs, a, lda, b, ldb, info);
    std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), g_info[0], g_writes, g_kernels, g_allocs);
} }
"""


@pytest.fixture(scope="module")
def complex_cholesky_solve_binary(tmp_path_factory):
    """Compile the complex Cholesky solve Host TU onto a stub and map scenarios to RESULT fields."""
    return run_entry_scenarios(
        tmp_path_factory.mktemp("complex_cholesky_solve"),
        CPLX_DRIVER,
        ("cpotrs/arch35/cpotrs.cpp",),
        19,
    )


# 场景 → 期望的 RESULT 字段（哨兵 -99 = 未回写）。0~6：SolveArg 的 uplo 非法 / n 超上限 / nrhs 超上限（128）/ A 缺失 /
# lda 下界 / B 缺失 / ldb 下界；7 / 8：info 缺失 / info 为 Host 指针（不预写不下发）；9：正向对照（分配 scratch 下发）；
# 10 / 11：n=0 / nrhs=0 只预写 0 不取流；12：未绑定流在 AcquireScratch 被拒、不分配不下发；13~16：issue #1212
# 数据缓冲守卫 —— A 为 Host 指针 / B 为 Host 指针 / A 容量不足 / B 容量不足（n=4、nrhs=2、ldb=4096，B 足迹 65536B
# 超过分配 1000B），均 INVALID_VALUE、不下发 kernel、不分配 scratch。
# 17 / 18（issue #1658）：lda / ldb 超 uint16 行间隙上界 16384 的负向拒绝（错误码 5 / 7），回写 info 不下发 kernel。
CPLX_SOLVE_EXPECTED = (
    "3 -1 1 0 0|3 -2 1 0 0|3 -3 1 0 0|3 -4 1 0 0|3 -5 1 0 0|3 -6 1 0 0|3 -7 1 0 0|3 -99 0 0 0|3 -99 0 0 0|"
    "0 0 1 1 1|0 0 1 0 0|0 0 1 0 0|3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|"
    "3 -5 1 0 0|3 -7 1 0 0"
)


@pytest.mark.parametrize("mode", range(19))
def test_complex_cholesky_solve_entry_guards(complex_cholesky_solve_binary, mode):
    expected = dict(enumerate(CPLX_SOLVE_EXPECTED.split("|")))
    assert complex_cholesky_solve_binary.get(mode) == expected.get(mode)
