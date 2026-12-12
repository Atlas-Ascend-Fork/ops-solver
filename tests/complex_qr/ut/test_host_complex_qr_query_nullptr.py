# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：复数 QR 族 _bufferSize 查询入口允许数据缓冲传 nullptr（issue #1301）。

真实 TU（complex_qr_host / cgeqrf_host / cungqr_host / ccgels_host）在精简 ACL 桩上编译；
cunmqr_host TU 依赖 CCE 设备头（kernel_operator 等）不在 Host 套件编译，与既有 host
套件边界一致，由设备级脚本（tests/complex_qr/contracts.py 同族 runtime）覆盖。
每场景一行 RESULT <场景> <status> <Lwork> <info> <validate 次数>。
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from complex_qr_stubs import ACL_STUB, PLATFORM_STUB

ROOT = Path(__file__).resolve().parents[3]

DRIVER = r"""#include <cstdio>
#include <cstring>
#include "acl/acl.h"
#include "src/utils/complex_qr/arch35/complex_qr_host.cpp"

// 桩：真实 TU 在查询/守卫拒绝路径触达不到的 kernel 不打桩（链接放行未决符号，守卫被
// 回退后误入即崩溃判红）；测试路径真正调用的仅以下符号。
inline int g_validates = 0;
void ComplexQrInfo(int *info, int value, void *) { if (info) *info = value; }
// 非真实分块 workspace 值，仅用于 nullptr / 非空两次查询的一致性对照（同形状同桩同值）。
bool ComplexQrBlockWorkspace(uint32_t order, uint32_t columns, uint64_t &elements)
{
    elements = uint64_t(order) * columns;
    return true;
}
void CgeqrfValidate(const float *, const float *, const float *, int *, ComplexQrShape, void *) { ++g_validates; }
void CungqrValidate(const float *, const float *, const float *, int *, ComplexQrShape, void *) { ++g_validates; }
void CcgelsValidate(const float *, const float *, const float *, int *, ComplexQrShape, void *) { ++g_validates; }
struct _aclsolver_handle
{
};
static _aclsolver_handle g_handle;
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream *stream)
{
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main()
{
    void *da = nullptr, *db = nullptr, *dx = nullptr, *dtau = nullptr, *dwork = nullptr, *dinfo = nullptr;
    aclrtMalloc(&da, 1 << 20, 0);
    aclrtMalloc(&db, 1 << 20, 0);
    aclrtMalloc(&dx, 1 << 20, 0);
    aclrtMalloc(&dtau, 1 << 20, 0);
    aclrtMalloc(&dwork, 1 << 20, 0);
    aclrtMalloc(&dinfo, sizeof(int), 0);
    aclsolverHandle_t handle = &g_handle;
    std::memset(dinfo, -1, sizeof(int));  // info 哨兵：查询场景不触 info，回读应保持 -1
    for (int mode = 0; mode < 21; ++mode) {
        g_validates = 0;
        int lw = -777, infoBack = -99; size_t lwb = 8888; int niter = -99;
        aclsolverFloatComplex *a = (aclsolverFloatComplex *)da, *tau = (aclsolverFloatComplex *)dtau;
        aclsolverFloatComplex *b = (aclsolverFloatComplex *)db, *x = (aclsolverFloatComplex *)dx;
        int m = 8, n = 4, k = 3, nrhs = 2, lda = 8, ldb = 8, ldx = 4;
        aclsolverStatus_t status = ACLSOLVER_STATUS_INTERNAL_ERROR;
        if (mode == 0) status = aclsolverCgeqrf_bufferSize(handle, m, n, a, lda, &lw);
        else if (mode == 1) status = aclsolverCgeqrf_bufferSize(handle, m, n, nullptr, lda, &lw);
        else if (mode == 2) { m = 65; n = 33; lda = 65; status = aclsolverCgeqrf_bufferSize(handle, m, n, a, lda, &lw); }
        else if (mode == 3) { m = 65; n = 33; lda = 65; status = aclsolverCgeqrf_bufferSize(handle, m, n, nullptr, lda, &lw); }
        else if (mode == 4) { m = -1; status = aclsolverCgeqrf_bufferSize(handle, m, n, nullptr, lda, &lw); }
        else if (mode == 5) { lda = 1; status = aclsolverCgeqrf_bufferSize(handle, m, n, nullptr, lda, &lw); }
        else if (mode == 6) status = aclsolverCungqr_bufferSize(handle, m, n, k, a, lda, tau, &lw);
        else if (mode == 7) status = aclsolverCungqr_bufferSize(handle, m, n, k, nullptr, lda, nullptr, &lw);
        else if (mode == 8) { k = 5; status = aclsolverCungqr_bufferSize(handle, m, n, k, nullptr, lda, nullptr, &lw); }
        else if (mode == 9) { lda = 1; status = aclsolverCungqr_bufferSize(handle, m, n, k, nullptr, lda, nullptr, &lw); }
        else if (mode == 10) status = aclsolverCCgels_bufferSize(handle, m, n, nrhs, a, lda, b, ldb, x, ldx, nullptr, &lwb);
        else if (mode == 11) status = aclsolverCCgels_bufferSize(handle, m, n, nrhs, nullptr, lda, nullptr, ldb, nullptr, ldx, nullptr, &lwb);
        else if (mode == 12) { nrhs = 200; status = aclsolverCCgels_bufferSize(handle, m, n, nrhs, nullptr, lda, nullptr, ldb, nullptr, ldx, nullptr, &lwb); }
        else if (mode == 13) { m = 4097; lda = 4097; ldb = 4097; status = aclsolverCCgels_bufferSize(handle, m, n, nrhs, nullptr, lda, nullptr, ldb, nullptr, ldx, nullptr, &lwb); }
        else if (mode == 14) { lda = 1; status = aclsolverCCgels_bufferSize(handle, m, n, nrhs, nullptr, lda, nullptr, ldb, nullptr, ldx, nullptr, &lwb); }
        else if (mode == 15) { status = aclsolverCgeqrf(handle, m, n, nullptr, lda, tau, (aclsolverFloatComplex *)dwork, 4096, (int *)dinfo); }
        else if (mode == 16) { status = aclsolverCungqr(handle, m, n, k, nullptr, lda, tau, (aclsolverFloatComplex *)dwork, 4096, (int *)dinfo); }
        else if (mode == 17) { status = aclsolverCungqr(handle, m, n, k, a, lda, nullptr, (aclsolverFloatComplex *)dwork, 4096, (int *)dinfo); }
        else if (mode == 18) { status = aclsolverCCgels(handle, m, n, nrhs, nullptr, lda, b, ldb, x, ldx, dwork, 4096, &niter, (int *)dinfo); }
        else if (mode == 19) { x = nullptr; status = aclsolverCCgels(handle, m, n, nrhs, a, lda, b, ldb, x, ldx, dwork, 4096, &niter, (int *)dinfo); }
        else { x = (aclsolverFloatComplex *)((char *)da + 16);  // dX 与 dA 区间交叠：执行入口别名拒绝（issue #368）保持
               status = aclsolverCCgels(handle, m, n, nrhs, a, lda, b, ldb, x, ldx, dwork, 4096, &niter, (int *)dinfo); }
        aclrtMemcpy(&infoBack, sizeof(infoBack), dinfo, sizeof(infoBack), ACL_MEMCPY_DEVICE_TO_HOST);
        std::printf("RESULT %d %d %d %d %d\n", mode, int(status), mode < 10 ? lw : int(lwb), infoBack, g_validates);
    }
}
"""

INVALID_VALUE = 3
# 场景 → 期望 (status, Lwork, info, validate 次数)。Lwork 单位：cgeqrf/cungqr 的 int 查询为
# 复数元素个数（字节数/8），ccgels 的 size_t 查询为字节数。哨兵 -777 / 8888 = 查询被拒未写回，
# info=-1 = 查询场景不触 info（驱动预置哨兵）。0~5：cgeqrf 查询（nullptr 与非空同值、分块同值、
# 负维度与 lda 标量校验保持拒绝）；6~9：cungqr 查询；10~14：ccgels 查询（rhs/m 范围校验共用保持）；
# 15~20：执行入口 nullptr / 别名维持拒绝（info 回写 -参数序号、不下发 kernel）。
EXPECTED = {
    0: (0, 0, -1, 0),
    1: (0, 0, -1, 0),
    2: (0, 2148, -1, 0),
    3: (0, 2148, -1, 0),
    4: (INVALID_VALUE, -777, -1, 0),
    5: (INVALID_VALUE, -777, -1, 0),
    6: (0, 24, -1, 0),
    7: (0, 24, -1, 0),
    8: (INVALID_VALUE, -777, -1, 0),
    9: (INVALID_VALUE, -777, -1, 0),
    10: (0, 160, -1, 0),
    11: (0, 160, -1, 0),
    12: (INVALID_VALUE, 8888, -1, 0),
    13: (INVALID_VALUE, 8888, -1, 0),
    14: (INVALID_VALUE, 8888, -1, 0),
    15: (INVALID_VALUE, 8888, -3, 0),
    16: (INVALID_VALUE, 8888, -4, 0),
    17: (INVALID_VALUE, 8888, -6, 0),
    18: (INVALID_VALUE, 8888, -4, 0),
    19: (INVALID_VALUE, 8888, -8, 0),
    20: (INVALID_VALUE, 8888, -8, 0),
}


@pytest.fixture(scope="module")
def query_nullptr_rows(tmp_path_factory):
    """Compile the real complex QR host TUs onto minimal ACL stubs and collect RESULT rows."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for the Host stub build")
    directory = tmp_path_factory.mktemp("complex_qr_query_nullptr")
    stubs = directory / "stubs"
    for folder in (stubs / "acl", stubs / "tiling/platform"):
        folder.mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(ACL_STUB)
    (stubs / "acl/acl_rt.h").write_text('#include "acl.h"\n')
    (stubs / "tiling/platform/platform_ascendc.h").write_text(PLATFORM_STUB)
    unit = directory / "driver.cpp"
    unit.write_text(DRIVER)
    binary = directory / "driver"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-o",
            str(binary),
            str(unit),
            str(ROOT / "src/cgeqrf/arch35/cgeqrf_host.cpp"),
            str(ROOT / "src/cungqr/arch35/cungqr_host.cpp"),
            str(ROOT / "src/ccgels/arch35/ccgels_host.cpp"),
            "-Wl,--unresolved-symbols=ignore-all",
            "-I" + str(stubs),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT),
        ],
        check=True,
    )
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    rows = [
        line.split() for line in run.stdout.splitlines() if line.startswith("RESULT ")
    ]
    assert len(rows) == 21, run.stdout + run.stderr
    return {int(row[1]): tuple(int(v) for v in row[2:]) for row in rows}


@pytest.mark.parametrize("mode", sorted(EXPECTED))
def test_complex_qr_query_nullptr(query_nullptr_rows, mode):
    """查询 nullptr 放行且与非空同值；标量校验与执行入口 nullptr/别名拒绝保持。"""
    assert query_nullptr_rows[mode] == EXPECTED[mode]


def test_query_value_matches_non_null_call(query_nullptr_rows):
    """nullptr 查询值与非空调用一致（cgeqrf 普通与分块形状、cungqr、ccgels）。"""
    for null_mode, valid_mode in [(1, 0), (3, 2), (7, 6), (11, 10)]:
        assert query_nullptr_rows[null_mode][1] == query_nullptr_rows[valid_mode][1]
