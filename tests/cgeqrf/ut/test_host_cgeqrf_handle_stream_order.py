# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: aclsolverCgeqrf checks handle and stream before arg guards."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INVALID_PARAM = 100000;
constexpr int ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_ERROR_RT_FEATURE_NOT_SUPPORT = 107000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
struct aclrtMemLocation { int type; };
struct aclrtPtrAttributes { aclrtMemLocation location; };
extern int g_ptr_attr_calls;
extern const void* g_dev_ptr;
inline aclError aclrtPointerGetAttributes(
    const void* p, aclrtPtrAttributes* a) {
    ++g_ptr_attr_calls;
    a->location.type = (p == g_dev_ptr) ? ACL_MEM_LOCATION_TYPE_DEVICE : 0;
    return ACL_SUCCESS;
}
inline aclError aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n ? n : 1);
    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtMallocHost(void** p, size_t n) {
    return aclrtMalloc(p, n, 0);
}
inline aclError aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtFreeHost(void* p) { return aclrtFree(p); }
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) {
    return ACL_SUCCESS;
}
inline aclError aclrtMemsetAsync(void*, size_t, int, size_t, aclrtStream) {
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpyAsync(
    void*, size_t, const void*, size_t, int, aclrtStream) {
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpy2dAsync(
    void*, size_t, const void*, size_t, size_t, size_t, int, aclrtStream) {
    return ACL_SUCCESS;
}
inline aclError aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtGetHardwareSyncAddr(void** addr) {
    static int sync_token = 1;
    *addr = &sync_token;
    return ACL_SUCCESS;
}
"""

PLATFORM_STUB = (
    "#pragma once\n"
    "namespace platform_ascendc { struct PlatformAscendCManager {\n"
    "static PlatformAscendCManager* GetInstance() {\n"
    "static PlatformAscendCManager inst; return &inst; }\n"
    "unsigned GetCoreNumAic() { return 2; } }; }\n"
)

DRIVER = r"""#include <cassert>
#include <complex>
#include "acl/acl.h"
int g_ptr_attr_calls = 0;
const void* g_dev_ptr = nullptr;
#include "src/cgeqrf/cgeqrf_host.cpp"
static int g_kernels = 0, g_stream_calls = 0, g_token = 0;
static aclError g_stream_ret = ACL_SUCCESS;
static aclrtStream g_stream_out = &g_token;
void cgeqrf_kernel_do(uint8_t*, int, int, int, int, uint8_t*, uint8_t*,
                     uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t,
                     void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(
    aclsolverHandle_t, aclrtStream* s) {
    ++g_stream_calls;
    *s = g_stream_out;
    return static_cast<aclsolverStatus_t>(g_stream_ret);
}
int main() {
    std::complex<float> a[4] = {{1.0f, 0.0f}}, tau[2] = {{0.0f, 0.0f}};
    std::complex<float> dev_a[4] = {{1.0f, 0.0f}};
    int32_t info = -99;
    g_dev_ptr = dev_a;
    assert(aclsolverCgeqrf(nullptr, 0, 2, nullptr, 1, nullptr, nullptr) ==
           ACL_ERROR_INVALID_PARAM);
    assert(g_stream_calls == 0 && g_ptr_attr_calls == 0 && g_kernels == 0);
    g_stream_ret = static_cast<aclError>(107);
    g_stream_out = &g_token;
    assert(aclsolverCgeqrf(&g_token, 0, 2, dev_a, 1, tau, &info) == 107);
    assert(g_stream_calls == 1 && g_ptr_attr_calls == 0 && info == -99);
    g_stream_ret = ACL_SUCCESS;
    g_stream_out = nullptr;
    assert(aclsolverCgeqrf(&g_token, 2, 2, dev_a, 2, tau, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(g_stream_calls == 2 && g_ptr_attr_calls == 0 && info == -99);
    g_stream_out = &g_token;
    assert(aclsolverCgeqrf(&g_token, 2, 2, dev_a, 2, tau, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(g_ptr_attr_calls > 0 && g_kernels == 0);
    int before = g_ptr_attr_calls;
    assert(aclsolverCgeqrf(&g_token, 0, 2, a, 2, tau, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(g_ptr_attr_calls == before && g_kernels == 0 && info == -99);
    return 0;
}
"""


def test_cgeqrf_handle_and_stream_precede_arg_checks(tmp_path):
    """Ensure handle and stream checks precede shape and ptr guards."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for cgeqrf handle stream order tests")
    stubs = tmp_path / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling" / "platform").mkdir(parents=True)
    (stubs / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    (stubs / "acl" / "acl_rt.h").write_text('#include "acl.h"\n', encoding="utf-8")
    (stubs / "securec.h").write_text("#pragma once\n", encoding="utf-8")
    (stubs / "tiling" / "platform" / "platform_ascendc.h").write_text(
        PLATFORM_STUB, encoding="utf-8"
    )
    (stubs / "driver.cpp").write_text(DRIVER, encoding="utf-8")
    exe = stubs / "cgeqrf_handle_stream_order"
    cmd = [
        compiler, "-std=c++17", "-I" + str(stubs),
        "-I" + str(ROOT / "include"), "-I" + str(ROOT),
        str(stubs / "driver.cpp"), "-o", str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
