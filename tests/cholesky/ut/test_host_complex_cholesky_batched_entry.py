# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest

from cholesky.entry_test_support import run_entry_scenarios


# ---- 复数 Cholesky 批量入口（src/{cpotrf_batched,cpotrs_batched}/arch35/*.cpp）的入参守卫 ----
# 两个 Host 翻译单元与 src/utils/aclsolver_scratch.cpp（ReportError / AcquireScratch，含空流守卫）用 -include 整体编译到
# 精简 ACL 桩上：FactorArg / SolveArg / DeviceSpan / LaunchStatus 为真实实现；设备侧的 Finish 与 Factor / Solve 为计数桩
# （Finish 对空 info 拒绝、否则预写 info[0] = -argument）。RESULT 各列：场景 / status / info[0] / 预写 / kernel / 分配。
CPLX_DRIVER = r"""using C = aclsolverFloatComplex; static C g_a[1 << 17], g_b[1 << 12];
static C *g_list[2] = {g_a, g_a + 40960}, *g_blist[2] = {g_b, g_b + 1024};
static C g_hmat; static C* g_hlist[2] = {g_a, &g_hmat};
static int g_writes = 0, g_kernels = 0;
namespace Cholesky {
aclsolverStatus_t Finish(aclsolverHandle_t, int* info, int argument) {
    if (!info) return ACLSOLVER_STATUS_INVALID_VALUE;
    *info = -argument; ++g_writes;
    return argument ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS; }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(Factor, (aclrtStream, bool, int, C*, C**, int, int*, int, C*))
STUB(Solve, (aclrtStream, bool, int, int, const C*, const C* const*, int, C*, C**, int, int, C*))
bool UseBufferedSolve(int, int, int) { return false; }
}  // namespace Cholesky
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = g_unbound ? nullptr : h;
    return ACLSOLVER_STATUS_SUCCESS; }
int main() { for (int mode = 0; mode < 29; ++mode) {
    g_writes = g_kernels = g_allocs = g_unbound = 0; g_info[0] = -99; g_span = 1 << 20; g_hostPtr = nullptr;
    _aclsolver_handle st; aclsolverHandle_t handle = &st; aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER;
    int n = 200, nrhs = 1, batch = 2; int* info = g_info; C** list = g_list; C** blist = g_blist;
    if (mode == 1) n = 4097; if (mode == 16) { n = 0; nrhs = 2; } if (mode == 25) n = 4; int lda = n > 0 ? n : 1, ldb = lda;
    if (mode == 0) uplo = aclsolverFillMode_t(2); if (mode == 2) list = nullptr; if (mode == 3) lda = 1;
    if (mode == 27) lda = 16385; if (mode == 28) ldb = 16385;  // ld 超 uint16 行间隙上界（issue #1658）
    if (mode == 4 || mode == 12) info = nullptr; if (mode == 5 || mode == 13) batch = -1; if (mode == 7) g_span = 4;
    if (mode == 6 || mode == 14) { batch = 1000001; g_span = 1 << 24; } if (mode == 8) { batch = 0; list = nullptr; }
    if (mode == 11) nrhs = 2; if (mode == 17) { batch = 0; list = nullptr; nrhs = 2; }
    if (mode == 10 || mode == 18) g_unbound = 1; if (mode == 25) { nrhs = 1; ldb = 4096; g_span = 1000; }
    if (mode == 19 || mode == 22) g_hostPtr = list; if (mode == 23) g_hostPtr = blist;
    if (mode == 20) g_span = 12; if (mode == 21 || mode == 24) g_span = 1000;
    if (mode == 26) { list = g_hlist; g_hostPtr = &g_hmat; }
    aclsolverStatus_t status = ACLSOLVER_STATUS_INTERNAL_ERROR;
    if (mode < 11 || (mode >= 19 && mode <= 21) || mode == 26 || mode == 27) status = aclsolverCpotrfBatched(handle, uplo, n, list, lda, info, batch);
    else status = aclsolverCpotrsBatched(handle, uplo, n, nrhs, list, lda, blist, ldb, info, batch);
    std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), g_info[0], g_writes, g_kernels, g_allocs);
} }
"""


@pytest.fixture(scope="module")
def complex_cholesky_batched_binary(tmp_path_factory):
    """Compile the complex Cholesky batched Host TUs onto a stub and map scenarios to RESULT fields."""
    return run_entry_scenarios(
        tmp_path_factory.mktemp("complex_cholesky_batched"),
        CPLX_DRIVER,
        (
            "cpotrf_batched/arch35/cpotrf_batched.cpp",
            "cpotrs_batched/arch35/cpotrs_batched.cpp",
        ),
        29,
    )


# 场景 → 期望的 RESULT 字段（哨兵 -99 = 未回写）。0~10：CpotrfBatched 的 uplo 非法 / n 超上限 / 数组缺失 / lda 下界 /
# info 缺失 / 负 batch / batch 超上限 / info 容量按 batch 计 / batch=0 允许空数组 / 正向对照 / 未绑定流；11~18：
# CpotrsBatched 的 nrhs≠1 / info 缺失 / 负 batch / batch 超上限 / 正向对照 / n=0 时 nrhs 不受限 / batch=0 / 未绑定流；
# 19~25：issue #1212 指针表守卫 —— CpotrfBatched 的表为 Host 指针 / 表容量不足（g_span=12：info 8B 过、表 16B 拒）/
# 槽矩阵容量不足（g_span=1000：表过、足迹 320000B 拒）；CpotrsBatched 的 Aarray 表 Host / Barray 表 Host /
# Aarray 槽容量不足 / Barray 槽容量不足（n=4、ldb=4096，B 足迹 32768B 超过 1000B），均 INVALID_VALUE、不下发 kernel；
# 26：CpotrfBatched 槽矩阵为 Host 指针（表为设备指针、下载后槽 1 指向 Host 矩阵，MatrixAllocation 设备归属分支拒绝）。
# 27 / 28（issue #1658）：ld 超 uint16 行间隙上界 16384 —— CpotrfBatched 的 lda（错误码 4）/ CpotrsBatched 的 ldb
# （错误码 7）负向拒绝，全量回写 info 且不下发 kernel。
CPLX_BATCHED_EXPECTED = (
    "3 -1 1 0 0|3 -2 1 0 0|3 -3 1 0 0|3 -4 1 0 0|3 -99 0 0 0|3 -6 1 0 0|3 -6 1 0 0|3 -99 0 0 0|0 0 1 0 0|0 0 1 1 1|"
    "3 0 1 0 0|3 -3 1 0 0|3 -99 0 0 0|3 -9 1 0 0|3 -9 1 0 0|0 0 1 1 1|0 0 1 0 0|0 0 1 0 0|3 0 1 0 0|"
    "3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|3 0 1 0 0|"
    "3 -4 1 0 0|3 -7 1 0 0"
)


@pytest.mark.parametrize("mode", range(29))
def test_complex_cholesky_batched_entry_guards(complex_cholesky_batched_binary, mode):
    expected = dict(enumerate(CPLX_BATCHED_EXPECTED.split("|")))
    assert complex_cholesky_batched_binary.get(mode) == expected.get(mode)
