# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: aclsolverSSgels and aclsolverXlarft check stream before empty exit."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

STUB_ACL = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
using aclError = int;
using aclrtStream = void*;
using aclrtContext = void*;
using aclrtEvent = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEMCPY_DEVICE_TO_DEVICE = 2;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
struct aclrtMemLocation { int type; unsigned long long id; };
struct aclrtPtrAttributes { aclrtMemLocation location; };
inline void* g_dev_info = nullptr;
inline int g_dinfo_writes = 0;
inline aclError aclrtGetDevice(int* d) { *d = 0; return 0; }
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
inline aclError aclrtGetCurrentContext(aclrtContext* c) {
    static int tok = 1;
    *c = &tok;
    return 0;
}
inline aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    a->location.type = (p != nullptr && p == g_dev_info)
        ? ACL_MEM_LOCATION_TYPE_DEVICE : ACL_MEM_LOCATION_TYPE_HOST;
    a->location.id = 0;
    return 0;
}
inline aclError aclrtMemGetAddressRange(void* p, void** base, size_t* size) {
    if (p != nullptr && p == g_dev_info) {
        *base = g_dev_info;
        *size = sizeof(int32_t);
        return 0;
    }
    return ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n ? n : 1);
    return *p ? 0 : ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtMallocHost(void** p, size_t n) { return aclrtMalloc(p, n, 0); }
inline aclError aclrtFree(void* p) { std::free(p); return 0; }
inline aclError aclrtFreeHost(void* p) { std::free(p); return 0; }
inline aclError aclrtMemcpy(void* dst, size_t, const void* src, size_t n, int) {
    if (dst == g_dev_info) { ++g_dinfo_writes; }
    if (dst && src && n) { std::memcpy(dst, src, n); }
    return 0;
}
inline aclError aclrtMemcpyAsync(void*, size_t, const void*, size_t, int,
                                 aclrtStream) { return 0; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return 0; }
inline aclError aclrtGetLastError(int) { return 0; }
inline aclError aclrtPeekAtLastError(int) { return 0; }
inline aclError aclrtCreateEvent(aclrtEvent* e) {
    *e = reinterpret_cast<void*>(0x1);
    return 0;
}
inline aclError aclrtRecordEvent(aclrtEvent, aclrtStream) { return 0; }
inline aclError aclrtStreamWaitEvent(aclrtStream, aclrtEvent) { return 0; }
"""

STUB_PLATFORM = r"""#pragma once
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager inst;
        return &inst;
    }
    unsigned GetCoreNumAic() { return 8; }
    unsigned GetCoreNumAiv() { return 48; }
};
}
"""

SGELS_DRIVER = r"""#include <cassert>
static aclsolverStatus_t g_stream_rc = ACLSOLVER_STATUS_SUCCESS;
static aclrtStream g_stream_val = nullptr;
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* s) {
    *s = g_stream_val;
    return g_stream_rc;
}
aclsolverStatus_t aclsolverSgeqrf_bufferSize(aclsolverHandle_t, int, int, float*, int,
                                             int* w) {
    *w = 16;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSormqr_bufferSize(aclsolverHandle_t, aclsolverSideMode_t,
                                             aclsolverOperation_t, int, int, int,
                                             const float*, int, const float*,
                                             const float*, int, int* w) {
    *w = 16;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSgeqrf(aclsolverHandle_t, int, int, float*, int, float*,
                                  float*, int, int*) {
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSormqr(aclsolverHandle_t, aclsolverSideMode_t,
                                  aclsolverOperation_t, int, int, int, const float*,
                                  int, const float*, float*, int, float*, int, int*) {
    return ACLSOLVER_STATUS_SUCCESS;
}
void strsm_kernel_do(uint32_t, void*, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, int32_t,
                     int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int64_t,
                     int64_t) {}
int main() {
    int h = 1;
    int32_t dinfo = 99;
    int niter = 77;
    g_dev_info = &dinfo;

    g_stream_rc = ACLSOLVER_STATUS_SUCCESS;
    g_stream_val = nullptr;
    g_dinfo_writes = 0;
    assert(aclsolverSSgels(&h, 0, 0, 0, nullptr, 1, nullptr, 1, nullptr, 1, nullptr, 0,
                          &niter, &dinfo) == ACLSOLVER_STATUS_INVALID_VALUE);
    assert(niter == 77 && dinfo == 99 && g_dinfo_writes == 0);

    g_stream_rc = ACLSOLVER_STATUS_INTERNAL_ERROR;
    g_stream_val = &h;
    assert(aclsolverSSgels(&h, 0, 0, 0, nullptr, 1, nullptr, 1, nullptr, 1, nullptr, 0,
                          &niter, &dinfo) == ACLSOLVER_STATUS_INTERNAL_ERROR);
    assert(niter == 77 && dinfo == 99 && g_dinfo_writes == 0);

    g_stream_rc = ACLSOLVER_STATUS_SUCCESS;
    g_stream_val = &h;
    assert(aclsolverSSgels(&h, 0, 0, 0, nullptr, 1, nullptr, 1, nullptr, 1, nullptr, 0,
                          &niter, &dinfo) == ACLSOLVER_STATUS_SUCCESS);
    assert(niter == 0 && dinfo == 0 && g_dinfo_writes == 1);
    return 0;
}
"""

XLARFT_DRIVER = r"""#include <cassert>
#include "cann_ops_solver.h"
static aclsolverStatus_t g_stream_rc = ACLSOLVER_STATUS_SUCCESS;
static aclrtStream g_stream_val = nullptr;
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* s) {
    *s = g_stream_val;
    return g_stream_rc;
}
void xlarft_kernel_do(uint32_t, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t,
                      int32_t, int32_t, int32_t, int32_t, uint32_t, int64_t, int64_t,
                      int64_t, int64_t) {}
int main() {
    int h = 1;
    auto dt = ACLSOLVER_R_32F;
    auto fwd = ACLSOLVER_DIRECT_FORWARD;
    auto col = ACLSOLVER_STOREV_COLUMNWISE;

    g_stream_rc = ACLSOLVER_STATUS_SUCCESS;
    g_stream_val = nullptr;
    assert(aclsolverXlarft(&h, nullptr, fwd, col, 0, 0, dt, nullptr, 1, dt, nullptr, dt,
                           nullptr, 1, dt, nullptr, 0, nullptr, 0) ==
           ACLSOLVER_STATUS_INVALID_VALUE);

    g_stream_rc = ACLSOLVER_STATUS_INTERNAL_ERROR;
    g_stream_val = &h;
    assert(aclsolverXlarft(&h, nullptr, fwd, col, 8, 0, dt, nullptr, 8, dt, nullptr, dt,
                           nullptr, 1, dt, nullptr, 0, nullptr, 0) ==
           ACLSOLVER_STATUS_INTERNAL_ERROR);

    g_stream_rc = ACLSOLVER_STATUS_SUCCESS;
    g_stream_val = &h;
    assert(aclsolverXlarft(&h, nullptr, fwd, col, 0, 0, dt, nullptr, 1, dt, nullptr, dt,
                           nullptr, 1, dt, nullptr, 0, nullptr, 0) ==
           ACLSOLVER_STATUS_SUCCESS);
    return 0;
}
"""


def _prepare_stubs(tmp_path):
    """Create stub headers for sgels and xlarft compilation."""
    stubs = tmp_path / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(STUB_ACL, encoding="utf-8")
    (stubs / "acl/acl_rt.h").write_text('#include "acl/acl.h"\n', encoding="utf-8")
    (stubs / "tiling/platform/platform_ascendc.h").write_text(
        STUB_PLATFORM, encoding="utf-8"
    )
    return stubs


def test_sgels_xlarft_reject_unbound_stream_on_empty_shape(tmp_path):
    """Verify sgels and xlarft reject unbound or failing streams on empty shapes."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for sgels/xlarft empty stream guard test")
    stubs = _prepare_stubs(tmp_path)

    sgels_exe = tmp_path / "sgels_empty_stream"
    sgels_cmd = [
        compiler, "-std=c++17", "-O2", "-x", "c++", "-o", str(sgels_exe),
        "-I" + str(stubs), "-I" + str(ROOT / "include"),
        "-I" + str(ROOT / "src" / "sgels" / "kernel"),
        "-include", str(ROOT / "src" / "sgels" / "arch35" / "sgels_host.cpp"), "-",
    ]
    subprocess.run(sgels_cmd, input=SGELS_DRIVER, text=True, check=True)
    subprocess.run([str(sgels_exe)], check=True)

    xl_drv = tmp_path / "xlarft_drv.cpp"
    xl_drv.write_text(XLARFT_DRIVER, encoding="utf-8")
    xl_exe = tmp_path / "xlarft_empty_stream"
    xl_cmd = [
        compiler, "-std=c++17", "-O2", "-I" + str(stubs), "-I" + str(ROOT / "include"),
        "-Wl,--unresolved-symbols=ignore-all", str(xl_drv),
        str(ROOT / "src" / "xlarft" / "arch35" / "xlarft_host.cpp"), "-o", str(xl_exe),
    ]
    subprocess.run(xl_cmd, check=True)
    subprocess.run([str(xl_exe)], check=True)
