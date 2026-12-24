# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: Cholesky OverlapBadSlot rejects uintptr_t wraparound."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
using aclError = int;
using aclrtStream = void*;
using aclrtEvent = void*;
using aclrtContext = void*;
enum aclrtEventRecordedStatus {
    ACL_EVENT_RECORDED_STATUS_NOT_READY,
    ACL_EVENT_RECORDED_STATUS_COMPLETE
};
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_HBM_MEM = 0;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
struct aclrtPtrAttributes { struct { int type; long long id; } location; };
inline int aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* a) {
    *a = {{ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
    return ACL_SUCCESS;
}
inline int aclrtMemGetAddressRange(void* p, void** b, size_t* n) {
    *b = p;
    *n = 1 << 20;
    return ACL_SUCCESS;
}
inline int aclrtGetDevice(int* id) { *id = 0; return ACL_SUCCESS; }
inline int aclrtGetLastError(int) { return ACL_SUCCESS; }
inline int aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline int aclrtMallocHost(void** p, size_t n) {
    *p = std::malloc(n);
    return *p ? ACL_SUCCESS : 1;
}
inline int aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }
inline int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtSynchronizeEvent(aclrtEvent) { return ACL_SUCCESS; }
inline int aclrtDestroyEvent(aclrtEvent) { return ACL_SUCCESS; }
inline int aclrtRecordEvent(aclrtEvent, aclrtStream) { return ACL_SUCCESS; }
inline int aclrtGetMemInfo(int, size_t* f, size_t* t) {
    *f = *t = 1 << 30;
    return ACL_SUCCESS;
}
inline int aclrtMemcpyAsync(void* d, size_t, const void* s, size_t n, int,
                            aclrtStream) {
    if (d && s && n) std::memcpy(d, s, n);
    return ACL_SUCCESS;
}
inline int aclrtMemcpy(void* d, size_t, const void* s, size_t n, int) {
    if (d && s && n) std::memcpy(d, s, n);
    return ACL_SUCCESS;
}
inline int aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n);
    return *p ? ACL_SUCCESS : 1;
}
inline int aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }
inline int aclrtQueryEventStatus(aclrtEvent, aclrtEventRecordedStatus* st) {
    *st = ACL_EVENT_RECORDED_STATUS_COMPLETE;
    return ACL_SUCCESS;
}
inline int aclrtCreateEvent(aclrtEvent* e) {
    static int ev = 0;
    *e = &ev;
    return ACL_SUCCESS;
}
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager inst;
        return &inst;
    }
    unsigned GetCoreNumAic() { return 2; }
    unsigned GetCoreNumAiv() { return 48; }
};
}
"""

DRIVER = r"""#include <cassert>
#include <cstdint>
static float g_a[256];
static float g_b[256];
static float* g_list[2] = {g_a, g_a + 64};
static float* g_blist[2] = {g_b, g_b + 64};
static int g_info[4] = {};
static int g_kernels = 0;
static _aclsolver_handle g_handle;
namespace Cholesky {
void SetInfo(int* info, int value, int count, aclrtStream) {
    for (int i = 0; i < count; ++i) info[i] = value;
}
void SetSolveInfo(int* info, float*[], float*[], int count, aclrtStream s) {
    SetInfo(info, 0, count, s);
}
void SmallFactor(const MatrixBatch&, int*, aclrtStream) { ++g_kernels; }
void Invert(const MatrixBatch&, float*, int, int*, aclrtStream) {}
void Solve(const MatrixBatch&, const MatrixBatch&, int, int*, aclrtStream,
           float*, int) { ++g_kernels; }
}
extern "C" aclsolverStatus_t aclsolverGetStream(
    aclsolverHandle_t h, aclrtStream* s) {
    *s = h;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    constexpr auto FILL = ACLSOLVER_FILL_MODE_UPPER;
    const uintptr_t hi = ~uintptr_t(0) - 8;
    float* wrapPtr = reinterpret_cast<float*>(hi);

    g_kernels = 0;
    g_info[0] = g_info[1] = -99;
    g_list[0] = wrapPtr;
    g_list[1] = g_a + 64;
    assert(aclsolverSpotrfBatched(&g_handle, FILL, 4, g_list, 4, g_info, 2) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_info[0] == -3 && g_info[1] == -3 && g_kernels == 0);

    g_kernels = 0;
    g_info[0] = g_info[1] = -99;
    g_blist[0] = g_b;
    g_blist[1] = g_b + 64;
    assert(aclsolverSpotrsBatched(
               &g_handle, FILL, 4, 1, g_list, 4, g_blist, 4, g_info, 2) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_info[0] == -4 && g_info[1] == -4 && g_kernels == 0);

    g_kernels = 0;
    g_info[0] = g_info[1] = -99;
    g_list[0] = g_a;
    g_blist[0] = wrapPtr;
    assert(aclsolverSpotrsBatched(
               &g_handle, FILL, 4, 1, g_list, 4, g_blist, 4, g_info, 2) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_info[0] == -6 && g_info[1] == -6 && g_kernels == 0);

    g_kernels = 0;
    g_info[0] = g_info[1] = -99;
    g_blist[0] = g_b;
    assert(aclsolverSpotrfBatched(&g_handle, FILL, 4, g_list, 4, g_info, 2) ==
           ACLSOLVER_STATUS_SUCCESS);
    assert(aclsolverSpotrsBatched(
               &g_handle, FILL, 4, 1, g_list, 4, g_blist, 4, g_info, 2) ==
           ACLSOLVER_STATUS_SUCCESS);
    assert(g_kernels == 2);
    return 0;
}
"""


def test_cholesky_overlap_wraparound(tmp_path):
    """Ensure OverlapBadSlot rejects uintptr_t interval wraparound cleanly."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for Cholesky overlap wraparound test")
    stubs = tmp_path / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling" / "platform").mkdir(parents=True)
    (stubs / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    inc = '#include "acl/acl.h"\n'
    (stubs / "acl" / "acl_rt.h").write_text(inc, encoding="utf-8")
    (stubs / "tiling" / "platform" / "platform_ascendc.h").write_text(
        inc, encoding="utf-8"
    )
    out = stubs / "wraparound_bin"
    host_tu = ROOT / "src" / "cholesky" / "arch35" / "cholesky_host.cpp"
    cmd = [
        compiler, "-std=c++17", "-x", "c++", "-o", str(out),
        "-Wl,--unresolved-symbols=ignore-all", "-I" + str(stubs),
        "-I" + str(ROOT / "include"), "-I" + str(ROOT),
        "-include", str(host_tu), "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    subprocess.run([str(out)], check=True)
