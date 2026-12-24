# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: aclsolverSSgels validates dinfo/niter before writes or deref."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SGELS_SRC = ROOT / "src" / "sgels" / "arch35" / "sgels_host.cpp"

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
inline void* g_dev_niter = nullptr;
inline int g_memcpy_to_dinfo = 0;
inline aclError aclrtGetDevice(int* dev) { *dev = 0; return ACL_SUCCESS; }
inline const char* aclrtGetSocName() { return "Ascend950"; }
inline aclError aclrtGetCurrentContext(aclrtContext* ctx) {
    static int dummy = 1;
    *ctx = &dummy;
    return ACL_SUCCESS;
}
inline aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    if (p != nullptr && (p == g_dev_info || p == g_dev_niter)) {
        a->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        a->location.id = 0;
        return ACL_SUCCESS;
    }
    a->location.type = ACL_MEM_LOCATION_TYPE_HOST;
    a->location.id = 0;
    return ACL_SUCCESS;
}
inline aclError aclrtMemGetAddressRange(void* p, void** base, size_t* size) {
    if (p != nullptr && p == g_dev_info) {
        *base = g_dev_info;
        *size = sizeof(int32_t);
        return ACL_SUCCESS;
    }
    return ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n ? n : 1);
    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtMallocHost(void** p, size_t n) {
    return aclrtMalloc(p, n, 0);
}
inline aclError aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtMemcpy(void* dst, size_t, const void* src, size_t n, int) {
    if (dst == g_dev_info) ++g_memcpy_to_dinfo;
    if (dst && src && n) std::memcpy(dst, src, n);
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpyAsync(void*, size_t, const void*, size_t, int,
                                 aclrtStream) { return ACL_SUCCESS; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtCreateEvent(aclrtEvent* e) {
    *e = reinterpret_cast<void*>(0x1);
    return ACL_SUCCESS;
}
inline aclError aclrtRecordEvent(aclrtEvent, aclrtStream) {
    return ACL_SUCCESS;
}
inline aclError aclrtStreamWaitEvent(aclrtStream, aclrtEvent) {
    return ACL_SUCCESS;
}
"""

STUB_PLATFORM = r"""#pragma once
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager inst;
        return &inst;
    }
    unsigned GetCoreNumAic() { return 2; }
    unsigned GetCoreNumAiv() { return 4; }
};
}
"""

DRIVER = r"""#include <cassert>
#include <cstring>
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = h;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSgeqrf_bufferSize(aclsolverHandle_t, int, int,
                                             float*, int, int* lwork) {
    *lwork = 16;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSormqr_bufferSize(aclsolverHandle_t,
                                             aclsolverSideMode_t,
                                             aclsolverOperation_t, int, int,
                                             int, const float*, int,
                                             const float*, const float*, int,
                                             int* lwork) {
    *lwork = 16;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSgeqrf(aclsolverHandle_t, int, int, float*, int,
                                  float*, float*, int, int*) {
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSormqr(aclsolverHandle_t, aclsolverSideMode_t,
                                  aclsolverOperation_t, int, int, int,
                                  const float*, int, const float*, float*,
                                  int, float*, int, int*) {
    return ACLSOLVER_STATUS_SUCCESS;
}
void strsm_kernel_do(uint32_t, void*, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                     int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                     int64_t, int64_t, int64_t) {}
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "";
    int handle = 1;
    alignas(16) int32_t dinfo = 99;
    alignas(16) int niter = 77;
    g_memcpy_to_dinfo = 0;
    if (std::strcmp(mode, "device_niter") == 0) {
        g_dev_info = &dinfo;
        g_dev_niter = &niter;
        assert(aclsolverSSgels(&handle, 2, 2, 1, nullptr, 2, nullptr, 2,
                               nullptr, 2, nullptr, 0, &niter, &dinfo) ==
               ACLSOLVER_STATUS_INVALID_VALUE);
        assert(niter == 77 && g_memcpy_to_dinfo == 1 && dinfo == -12);
    } else if (std::strcmp(mode, "host_dinfo_bad_shape") == 0) {
        g_dev_info = nullptr;
        g_dev_niter = nullptr;
        assert(aclsolverSSgels(&handle, -1, 1, 1, nullptr, 1, nullptr, 1,
                               nullptr, 1, nullptr, 0, &niter, &dinfo) ==
               ACLSOLVER_STATUS_INVALID_VALUE);
        assert(g_memcpy_to_dinfo == 0 && dinfo == 99 && niter == 77);
    } else if (std::strcmp(mode, "host_dinfo_empty") == 0) {
        g_dev_info = nullptr;
        g_dev_niter = nullptr;
        assert(aclsolverSSgels(&handle, 0, 0, 0, nullptr, 1, nullptr, 1,
                               nullptr, 1, nullptr, 0, &niter, &dinfo) ==
               ACLSOLVER_STATUS_INVALID_VALUE);
        assert(g_memcpy_to_dinfo == 0 && dinfo == 99 && niter == 77);
    } else if (std::strcmp(mode, "valid_empty") == 0) {
        g_dev_info = &dinfo;
        g_dev_niter = nullptr;
        assert(aclsolverSSgels(&handle, 0, 0, 0, nullptr, 1, nullptr, 1,
                               nullptr, 1, nullptr, 0, &niter, &dinfo) ==
               ACLSOLVER_STATUS_SUCCESS);
        assert(niter == 0 && g_memcpy_to_dinfo == 1 && dinfo == 0);
    } else {
        return 2;
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def sgels_binary(tmp_path_factory):
    """Compile sgels_host.cpp onto minimal ACL/platform stubs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for sgels Host pointer guard tests")
    tmp = tmp_path_factory.mktemp("sgels_pointer_guards")
    stubs = tmp / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(STUB_ACL, encoding="utf-8")
    (stubs / "tiling/platform/platform_ascendc.h").write_text(
        STUB_PLATFORM, encoding="utf-8"
    )
    out = tmp / "sgels_guards"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-x",
        "c++",
        "-o",
        str(out),
        "-I" + str(stubs),
        "-I" + str(ROOT / "include"),
        "-I" + str(SGELS_SRC.parent.parent / "kernel"),
        "-include",
        str(SGELS_SRC),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    return out


def test_sgels_validates_dinfo_and_niter_before_writes():
    """Check dinfo and niter validation order in sgels entry."""
    text = SGELS_SRC.read_text(encoding="utf-8")
    entry_start = text.index("aclsolverSSgels(aclsolverHandle_t")
    entry = text[entry_start:]
    dinfo_pos = entry.index("ComplexSolver::DeviceSpan(dinfo,")
    niter_pos = entry.index("QRHostOutput(niter)")
    deref_pos = entry.index("*niter = 0;")
    shape_pos = entry.index("CheckShape(")
    assert dinfo_pos < niter_pos < deref_pos < shape_pos


@pytest.mark.parametrize(
    "mode",
    ["device_niter", "host_dinfo_bad_shape", "host_dinfo_empty", "valid_empty"],
)
def test_sgels_pointer_guards_execution(sgels_binary, mode):
    """拒绝 Device niter 防止 SIGSEGV，并阻止在 DeviceSpan 校验前向 Host dinfo 写入。"""
    subprocess.run([sgels_binary, mode], check=True)
