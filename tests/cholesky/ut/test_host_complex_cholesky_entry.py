# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


# ---- 复数 Cholesky 分解 / 求逆族 Host 入口（src/{cpotrf,cpotri}/arch35/*.cpp）的入参守卫 ----
# 两个 Host 翻译单元用 -include 整体编译到精简 ACL 桩上：FactorArg / InPlaceError / QueryWorkspace / DeviceSpan /
# ResolveEntryStream / LaunchStatus 均为真实实现，只有设备侧 TU 的 Finish（空 info 拒绝、否则预写 info[0] = -argument）
# 与 Factor / Inverse 换成计数桩。每场景一行 RESULT <场景> <status> <info[0]> <Lwork> <预写次数> <kernel 次数>。
CPLX_ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
using V = void*; using CV = const void*; using aclError = int; using aclrtStream = V;
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 1, ACL_MEMCPY_HOST_TO_DEVICE = 0;
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
struct aclrtPtrAttributes { struct { int type; long long id; } location; }; OK(aclrtFreeHost, (void* p), std::free(p))
int g_info[4]; static int g_infoHost = 0, g_streamFail = 0; static size_t g_span = 1 << 22; static CV g_hostPtr = nullptr;
inline int aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    *a = aclrtPtrAttributes{{(g_infoHost && p == g_info) || (g_hostPtr && p == g_hostPtr) ? ACL_MEM_LOCATION_TYPE_HOST : ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
    return ACL_SUCCESS; }
OK(aclrtMemGetAddressRange, (V p, V* b, size_t* n), *b = p, *n = g_span) OK(aclrtGetDevice, (int* id), *id = 0)
OK(aclrtGetLastError, (int)) OK(aclrtPeekAtLastError, (int)) inline const char* aclrtGetSocName() { return "Ascend950PR"; }
OK(aclrtMemcpy, (V, size_t, CV, size_t, int)) OK(aclrtMallocHost, (V* p, size_t n), *p = std::malloc(n))
OK(aclrtMemcpyAsync, (V, size_t, CV, size_t, int, aclrtStream)) OK(aclrtSynchronizeStream, (aclrtStream))
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
    static PlatformAscendCManager instance; return &instance; } unsigned GetCoreNumAiv() { return 48; } }; }
"""
CPLX_DRIVER = r"""using C = aclsolverFloatComplex; static C g_a[1 << 14], g_w[1 << 17];
static int g_writes = 0, g_kernels = 0; struct _aclsolver_handle {}; static _aclsolver_handle g_handle;
namespace Cholesky {
aclsolverStatus_t ReportError(aclsolverStatus_t status, const char*) { return status; }
aclsolverStatus_t Finish(aclsolverHandle_t, int* info, int argument) {
    if (!info) return ACLSOLVER_STATUS_INVALID_VALUE;
    *info = -argument; ++g_writes;
    return argument ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS; }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(Factor, (aclrtStream, bool, int, C*, C**, int, int*, int, C*))
STUB(Inverse, (aclrtStream, bool, int, C*, int, C*, int*))
bool UseBufferedSolve(int, int, int) { return false; }
}  // namespace Cholesky
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = g_streamFail == 1 ? nullptr : h;
    return g_streamFail == 2 ? ACLSOLVER_STATUS_INTERNAL_ERROR : ACLSOLVER_STATUS_SUCCESS; }
int main() { for (int mode = 0; mode < 27; ++mode) {
    g_writes = g_kernels = g_infoHost = g_streamFail = 0; g_info[0] = -99; g_hostPtr = nullptr; aclsolverHandle_t handle = &g_handle;
    aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER; int n = 200, queried = -7; int* lw = &queried;
    g_hostPtr = &queried;
    C* a = g_a; C* w = g_w; int* info = g_info; if (mode == 4) n = 4; if (mode == 6) n = 4097; if (mode == 13) n = 0;
    if (mode == 22) n = 4; if (mode == 24) n = 4;
    int lda = n > 0 ? n : 1; int lwork = mode >= 18 ? Cholesky::InverseWorkspace(n) : Cholesky::FactorWorkspace(n);
    if (mode == 10) lwork = lwork > 0 ? lwork - 1 : 0; if (mode == 13) lwork = 0; if (mode == 2) handle = nullptr;
    if (mode == 0 || mode == 5) uplo = aclsolverFillMode_t(2); if (mode == 1) lw = nullptr; if (mode == 8) lda = 1;
    if (mode == 25 || mode == 26) lda = 16385;  // lda 超 uint16 行间隙上界（issue #1658）
    if (mode == 7 || (mode >= 23 && mode <= 24)) a = nullptr; if (mode == 9) w = nullptr; if (mode == 11) info = nullptr;
    if (mode == 14) g_infoHost = 1; if (mode == 15) g_streamFail = 1; if (mode == 16) g_streamFail = 2;
    if (mode == 19) g_hostPtr = a; if (mode == 20) g_hostPtr = w;
    if (mode == 21) g_span = 4; if (mode == 22) g_span = 256;
    aclsolverStatus_t status = ACLSOLVER_STATUS_INTERNAL_ERROR;
    if (mode < 4) status = aclsolverCpotrf_bufferSize(handle, uplo, n, a, lda, lw);
    else if (mode == 4) status = aclsolverCpotri_bufferSize(handle, uplo, n, a, lda, lw);
    else if (mode == 23) status = aclsolverCpotrf_bufferSize(handle, uplo, n, a, lda, lw);
    else if (mode == 24) status = aclsolverCpotri_bufferSize(handle, uplo, n, a, lda, lw);
    else if (mode < 17) status = aclsolverCpotrf(handle, uplo, n, a, lda, w, lwork, info);
    else if (mode == 25) status = aclsolverCpotrf(handle, uplo, n, a, lda, w, lwork, info);
    else if (mode == 26) status = aclsolverCpotrf_bufferSize(handle, uplo, n, a, lda, lw);
    else status = aclsolverCpotri(handle, uplo, n, a, lda, w, lwork, info);
    std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), g_info[0], queried, g_writes, g_kernels);
} }
"""


@pytest.fixture(scope="module")
def complex_cholesky_binary(tmp_path_factory):
    """Compile the complex Cholesky Host TUs onto a minimal ACL stub and map each scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("g++ required")
    stubs = tmp_path_factory.mktemp("complex_cholesky")
    for folder in ["acl", "tiling/platform"]:
        (stubs / folder).mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(CPLX_ACL_STUB)
    (stubs / "tiling/platform/platform_ascendc.h").write_text('#include "acl/acl.h"\n')
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(stubs / "entries")]
    cmd += ["-Wl,--unresolved-symbols=ignore-all", "-I" + str(stubs)]
    cmd += ["-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    for unit in ["cpotrf/arch35/cpotrf", "cpotri/arch35/cpotri"]:
        cmd += ["-include", str(ROOT / "src" / (unit + ".cpp"))]
    subprocess.run(cmd + ["-"], input=CPLX_DRIVER, text=True, check=True)
    run = subprocess.run(
        [str(stubs / "entries")], capture_output=True, text=True, check=True
    )
    rows = [line.split() for line in run.stdout.splitlines()]
    assert len(rows) == 27, run.stdout + run.stderr
    return {int(row[1]): " ".join(row[2:]) for row in rows}


# 场景 → 期望的 RESULT 字段（哨兵 -99 / -7 = 未回写）。0~4：查询入口的 uplo 非法 / Lwork 为空 / handle 为空 / 两个工作区
# 查询值；5~16：Cpotrf 的 uplo / n / A / lda / Workspace 缺失 / Lwork 不足 / info 缺失 / 正向对照 / n=0 只预写 0 /
# info 为 Host 指针 / 未绑定流 / 流查询失败原码透传；17 / 18：Cpotri 拿 Cpotrf 的 Lwork 被拒 / 正向对照；
# 19~22：issue #1212 数据缓冲守卫 —— A 为 Host 指针 / Workspace 为 Host 指针 / A 容量不足 / Workspace 容量不足
# （Cpotri，n=4、lwork=查询值 49 而分配仅 256B<392B），均 INVALID_VALUE、不下发 kernel。
# 23 / 24（issue #1248）：bufferSize 查询 A=nullptr（n>0）返回 SUCCESS 且查询值与非空调用一致（Cpotrf 27040 /
# Cpotri 49，与模式 3 / 4 对照）；执行入口 A=nullptr 维持拒绝由模式 7 覆盖。
# 25 / 26（issue #1658）：lda 超 uint16 行间隙上界 16384 —— Cpotrf 执行返回 INVALID_VALUE（错误码 4，info=-4，
# 不下发 kernel）；bufferSize 查询同拒、Lwork 不回写。
CPLX_EXPECTED = (
    "3 -99 -7 0 0|3 -99 -7 0 0|1 -99 -7 0 0|0 -99 27040 0 0|0 -99 49 0 0|3 -1 -7 1 0|3 -2 -7 1 0|3 -3 -7 1 0|"
    "3 -4 -7 1 0|3 -5 -7 1 0|3 -6 -7 1 0|3 -99 -7 0 0|0 0 -7 1 1|0 0 -7 1 0|3 -99 -7 0 0|3 0 -7 1 0|6 0 -7 1 0|"
    "3 -6 -7 1 0|0 0 -7 1 1|3 0 -7 1 0|3 0 -7 1 0|3 0 -7 1 0|3 0 -7 1 0|"
    "0 -99 27040 0 0|0 -99 49 0 0|"
    "3 -4 -7 1 0|3 -99 -7 0 0"
)


@pytest.mark.parametrize("mode", range(27))
def test_complex_cholesky_host_entry_guards(complex_cholesky_binary, mode):
    expected = dict(enumerate(CPLX_EXPECTED.split("|")))
    assert complex_cholesky_binary.get(mode) == expected.get(mode)
