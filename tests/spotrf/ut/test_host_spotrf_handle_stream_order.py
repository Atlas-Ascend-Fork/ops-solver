# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: aclsolverSpotrf checks handle and stream before arg guards."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <new>
using aclError = int;
using aclrtStream = void*;
enum aclrtMemcpyKind { ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1 };
enum aclrtMemLocationType {
    ACL_MEM_LOCATION_TYPE_HOST = 1,
    ACL_MEM_LOCATION_TYPE_DEVICE = 2
};
struct aclrtPtrAttributes { struct { aclrtMemLocationType type; } location; };
constexpr int ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 1;
constexpr int ACL_ERROR_INTERNAL_ERROR = 2, ACL_ERROR_RT_FEATURE_NOT_SUPPORT = 3;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_RT_THREAD_LEVEL = 0;
extern int g_ptr_attr_calls;
extern const void* g_dev_ptr;
inline int aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    ++g_ptr_attr_calls;
    a->location.type = (p == g_dev_ptr) ? ACL_MEM_LOCATION_TYPE_DEVICE :
        ACL_MEM_LOCATION_TYPE_HOST;
    return ACL_SUCCESS;
}
inline int aclrtGetHardwareSyncAddr(void** p) { static int s = 0; *p = &s; return 0; }
inline int aclrtMallocHost(void** p, size_t n) {
    *p = new (std::nothrow) char[n ? n : 1]();
    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}
inline int aclrtFreeHost(void* p) { delete[] static_cast<char*>(p); return 0; }
inline int aclrtMalloc(void** p, size_t n, int) { return aclrtMallocHost(p, n); }
inline int aclrtFree(void* p) { return aclrtFreeHost(p); }
inline int aclrtMemcpy(void*, size_t, const void*, size_t, int) { return 0; }
inline int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream) {
    return 0;
}
inline int aclrtSynchronizeStream(aclrtStream) { return 0; }
inline int aclrtGetLastError(int) { return 0; }
inline int aclrtPeekAtLastError(int) { return 0; }
"""

PLATFORM_STUB = (
    "#pragma once\n"
    "namespace platform_ascendc { struct PlatformAscendCManager {\n"
    "static PlatformAscendCManager* GetInstance() {\n"
    "static PlatformAscendCManager inst; return &inst; }\n"
    "unsigned GetCoreNumAic() { return 2; } }; }\n"
)

DRIVER = r"""#include <cassert>
#include "acl/acl.h"
int g_ptr_attr_calls = 0;
const void* g_dev_ptr = nullptr;
#include "src/spotrf/spotrf_host.cpp"
static int g_kernels = 0, g_stream_calls = 0, g_token = 0;
static aclError g_stream_ret = ACL_SUCCESS;
static aclrtStream g_stream_out = &g_token;
void spotrf_kernel_do(uint8_t*, int, int, int, int, int, bool, uint8_t*,
                      uint8_t*, uint8_t*, uint32_t*, uint32_t*, uint32_t*,
                      uint32_t*, uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(
    aclsolverHandle_t, aclrtStream* s) {
    ++g_stream_calls;
    *s = g_stream_out;
    return static_cast<aclsolverStatus_t>(g_stream_ret);
}
int main() {
    float a[16] = {};
    float dev_buf[16] = {};
    int32_t info = -99;
    g_dev_ptr = dev_buf;
    assert(aclsolverSpotrf(nullptr, 'L', 0, 2, nullptr, 1, nullptr) ==
           ACL_ERROR_INVALID_PARAM);
    assert(g_stream_calls == 0 && g_ptr_attr_calls == 0 && g_kernels == 0);
    g_stream_ret = static_cast<aclError>(107);
    g_stream_out = &g_token;
    assert(aclsolverSpotrf(&g_token, 'L', 1, 2, dev_buf, 1, &info) == 107);
    assert(g_stream_calls == 1 && g_ptr_attr_calls == 0 && info == -99);
    g_stream_ret = ACL_SUCCESS;
    g_stream_out = nullptr;
    assert(aclsolverSpotrf(&g_token, 'L', 2, 2, dev_buf, 2, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(g_stream_calls == 2 && g_ptr_attr_calls == 0 && info == -99);
    g_stream_out = &g_token;
    assert(aclsolverSpotrf(&g_token, 'L', 2, 2, dev_buf, 2, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(g_ptr_attr_calls > 0 && g_kernels == 0);
    int before = g_ptr_attr_calls;
    assert(aclsolverSpotrf(&g_token, 'L', 1, 2, a, 2, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(g_ptr_attr_calls == before && g_kernels == 0 && info == -99);
    return 0;
}
"""


def test_spotrf_handle_and_stream_precede_arg_checks(tmp_path):
    """Ensure handle and stream validation precede Spotrf shape and ptr checks."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for spotrf handle stream order tests")
    stubs = tmp_path / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "kernel_tiling").mkdir(parents=True)
    (stubs / "tiling" / "platform").mkdir(parents=True)
    (stubs / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    (stubs / "acl" / "acl_rt.h").write_text('#include "acl.h"\n', encoding="utf-8")
    (stubs / "securec.h").write_text(
        "#pragma once\n#include <cstring>\n"
        "#define EOK 0\n"
        "inline int memset_s(void* d, size_t dn, int c, size_t n) {\n"
        "std::memset(d, c, n <= dn ? n : dn); return 0; }\n",
        encoding="utf-8",
    )
    (stubs / "kernel_tiling" / "kernel_tiling.h").write_text(
        "#pragma once\n", encoding="utf-8"
    )
    (stubs / "tiling" / "platform" / "platform_ascendc.h").write_text(
        PLATFORM_STUB, encoding="utf-8"
    )
    (stubs / "driver.cpp").write_text(DRIVER, encoding="utf-8")
    exe = stubs / "spotrf_handle_stream_order"
    cmd = [
        compiler, "-std=c++17", "-I" + str(stubs),
        "-I" + str(ROOT / "include"), "-I" + str(ROOT),
        str(stubs / "driver.cpp"), "-o", str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
