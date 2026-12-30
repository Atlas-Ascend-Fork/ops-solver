# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: aclsolverCpotrf guards pointers and catches bad_alloc."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INVALID_PARAM = 100000;
constexpr int ACL_ERROR_RT_FEATURE_NOT_SUPPORT = 107000;
constexpr int ACL_ERROR_RT_INTERNAL_ERROR = 507000;
constexpr int ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
struct aclrtLocation { int type; int id; };
struct aclrtPtrAttributes { aclrtLocation location; };
inline const void* g_device_ptr = nullptr;
inline bool g_fail_sync = false;
inline bool g_in_flight = false;
inline int g_sync_calls = 0;
inline int g_unsafe_frees = 0;
inline void* g_live[64] = {};
inline int g_live_count = 0;
inline aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    a->location.id = 0;
    a->location.type = (g_device_ptr && p == g_device_ptr)
        ? ACL_MEM_LOCATION_TYPE_DEVICE : ACL_MEM_LOCATION_TYPE_HOST;
    return ACL_SUCCESS;
}
inline aclError aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n ? n : 1);
    if (!*p) { return ACL_ERROR_INTERNAL_ERROR; }
    if (g_live_count < 64) { g_live[g_live_count++] = *p; }
    return ACL_SUCCESS;
}
inline aclError aclrtMallocHost(void** p, size_t n) {
    return aclrtMalloc(p, n, 0);
}
inline aclError aclrtFree(void* p) {
    if (!p) { return ACL_SUCCESS; }
    if (g_in_flight) { ++g_unsafe_frees; }
    for (int i = 0; i < g_live_count; ++i) {
        if (g_live[i] == p) {
            g_live[i] = g_live[--g_live_count];
            break;
        }
    }
    std::free(p);
    return ACL_SUCCESS;
}
inline aclError aclrtFreeHost(void* p) { return aclrtFree(p); }
inline aclError aclrtMemcpy(void* d, size_t, const void* s, size_t n, int) {
    if (d && s && n) { std::memcpy(d, s, n); }
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpyAsync(
    void*, size_t, const void*, size_t, int, aclrtStream) {
    g_in_flight = true;
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpy2dAsync(
    void*, size_t, const void*, size_t, size_t, size_t, int, aclrtStream) {
    g_in_flight = true;
    return ACL_SUCCESS;
}
inline aclError aclrtSynchronizeStream(aclrtStream) {
    ++g_sync_calls;
    if (g_fail_sync) { return ACL_ERROR_INTERNAL_ERROR; }
    g_in_flight = false;
    return ACL_SUCCESS;
}
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtGetHardwareSyncAddr(void** a) {
    *a = reinterpret_cast<void*>(0x1);
    return ACL_SUCCESS;
}
"""

OTHER_STUBS = {
    "securec.h": (
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstring>\n"
        "#ifndef EOK\n"
        "#define EOK 0\n"
        "#endif\n"
        "inline int g_memset_calls = 0;\n"
        "inline bool g_arm_oom_on_memset4 = false;\n"
        "inline bool g_throw_next_new = false;\n"
        "inline int memset_s(void* d, size_t, int c, size_t n) {\n"
        "    if (d && n) { std::memset(d, c, n); }\n"
        "    if (++g_memset_calls == 4 && g_arm_oom_on_memset4) {\n"
        "        g_throw_next_new = true;\n"
        "    }\n"
        "    return EOK;\n"
        "}\n"
    ),
    "tiling/platform/platform_ascendc.h": (
        "#pragma once\n"
        "namespace platform_ascendc {\n"
        "struct PlatformAscendCManager {\n"
        "    static PlatformAscendCManager* GetInstance() {\n"
        "        static PlatformAscendCManager inst;\n"
        "        return &inst;\n"
        "    }\n"
        "    unsigned GetCoreNumAic() { return 2; }\n"
        "};\n"
        "}\n"
    ),
}

DRIVER = r"""#include <cassert>
#include <complex>
#include <new>
#include <vector>
void* operator new(std::size_t sz) {
    if (g_throw_next_new) {
        g_throw_next_new = false;
        throw std::bad_alloc();
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) { throw std::bad_alloc(); }
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
extern "C" aclsolverStatus_t aclsolverGetStream(
    aclsolverHandle_t h, aclrtStream* s) {
    *s = h;
    return ACLSOLVER_STATUS_SUCCESS;
}
void cpotrf_kernel_do(uint8_t*, bool, int, int, uint8_t*, uint8_t*, uint8_t*,
                      uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t,
                      void*) {}
static void ResetState(const void* devPtr, bool armOom, bool failSync) {
    g_device_ptr = devPtr;
    g_arm_oom_on_memset4 = armOom;
    g_throw_next_new = false;
    g_fail_sync = failSync;
    g_in_flight = false;
    g_memset_calls = g_sync_calls = g_unsafe_frees = g_live_count = 0;
}
int main() {
    int handle = 1;
    std::complex<float> mat[16] = {};
    int32_t info = 99;
    ResetState(mat, false, false);
    assert(aclsolverCpotrf(&handle, 'L', 4, mat, 4, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(info == 99);
    ResetState(&info, false, false);
    assert(aclsolverCpotrf(&handle, 'L', 4, mat, 4, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(info == 99);
    alignas(8) char unaligned[16] = {};
    int32_t* badAlign = reinterpret_cast<int32_t*>(unaligned + 1);
    ResetState(nullptr, false, false);
    assert(aclsolverCpotrf(&handle, 'L', 4, mat, 4, badAlign) ==
           ACL_ERROR_INVALID_PARAM);
    alignas(8) char unalignedABuf[16 * sizeof(std::complex<float>) + 8] = {};
    auto* badAlignA = reinterpret_cast<std::complex<float>*>(unalignedABuf + 1);
    info = 99;
    ResetState(nullptr, false, false);
    assert(aclsolverCpotrf(&handle, 'L', 4, badAlignA, 4, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(info == 99);
    std::vector<std::complex<float>> big(512 * 512, {1.0f, 0.0f});
    ResetState(nullptr, true, false);
    assert(aclsolverCpotrf(&handle, 'L', 512, big.data(), 512, &info) ==
           ACL_ERROR_INTERNAL_ERROR);
    assert(g_sync_calls == 1 && g_unsafe_frees == 0 && g_live_count == 0);
    ResetState(nullptr, true, true);
    assert(aclsolverCpotrf(&handle, 'L', 512, big.data(), 512, &info) ==
           ACL_ERROR_INTERNAL_ERROR);
    assert(g_sync_calls == 1 && g_unsafe_frees == 0 && g_live_count > 0);
    return 0;
}
"""


def _write_stubs(stubs: Path) -> None:
    """Create stub headers needed by cpotrf_host compilation."""
    (stubs / "acl").mkdir(parents=True, exist_ok=True)
    (stubs / "tiling/platform").mkdir(parents=True, exist_ok=True)
    (stubs / "acl/acl.h").write_text(ACL_STUB, encoding="utf-8")
    for rel, content in OTHER_STUBS.items():
        (stubs / rel).write_text(content, encoding="utf-8")


def test_cpotrf_host_guards_and_bad_alloc(tmp_path):
    """Verify host pointer checks and bad_alloc async DMA safety."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for cpotrf host guard tests")
    stubs = tmp_path / "stubs"
    _write_stubs(stubs)
    binary = tmp_path / "cpotrf_guard_bin"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-x",
        "c++",
        "-o",
        str(binary),
        "-I" + str(stubs),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
        "-I" + str(ROOT / "src" / "cpotrf"),
        "-include",
        str(ROOT / "src" / "cpotrf" / "cpotrf_host.cpp"),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    subprocess.run([str(binary)], check=True)

ORDER_DRIVER = r"""
#include <complex>
#include <cstdio>
#include <vector>
static int g_stream_calls = 0;
static int g_stream_ret = ACL_SUCCESS;
static aclrtStream g_stream_out = nullptr;
void cpotrf_kernel_do(uint8_t*, bool, int, int, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, void*) {}
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream) {
    ++g_stream_calls;
    if (stream != nullptr) { *stream = g_stream_out; }
    return static_cast<aclsolverStatus_t>(g_stream_ret);
}
int main() {
    int handle = 1;
    std::vector<std::complex<float>> buf(16, {1.0f, 0.0f});
    g_device_ptr = buf.data();
    int32_t info = 99;
    g_stream_calls = 0; g_stream_ret = 107; g_stream_out = &handle; g_ptr_attr_calls = 0;
    auto st1 = aclsolverCpotrf(&handle, 'L', 0, buf.data(), 1, &info);
    if (st1 != 107 || g_stream_calls != 1 || g_ptr_attr_calls != 0 || info != 99) {
        std::printf("FAIL1 st=%d sc=%d pc=%d info=%d\n", int(st1), g_stream_calls, g_ptr_attr_calls, info);
        return 1;
    }
    g_stream_ret = ACL_SUCCESS; g_stream_out = nullptr; g_ptr_attr_calls = 0;
    auto st2 = aclsolverCpotrf(&handle, 'L', 4, buf.data(), 4, &info);
    if (st2 != ACL_ERROR_INVALID_PARAM || g_stream_calls != 2 || g_ptr_attr_calls != 0 || info != 99) {
        std::printf("FAIL2 st=%d sc=%d pc=%d info=%d\n", int(st2), g_stream_calls, g_ptr_attr_calls, info);
        return 1;
    }
    g_stream_ret = ACL_SUCCESS; g_stream_out = &handle; g_ptr_attr_calls = 0;
    auto st3 = aclsolverCpotrf(&handle, 'L', 4, buf.data(), 4, &info);
    if (st3 != ACL_ERROR_INVALID_PARAM || g_ptr_attr_calls == 0) {
        std::printf("FAIL3 st=%d pc=%d\n", int(st3), g_ptr_attr_calls);
        return 1;
    }
    return 0;
}
"""


def test_cpotrf_handle_and_stream_precede_arg_checks(tmp_path):
    """Stream error and null-stream checks must run before shape and pointer attribute queries."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for cpotrf host guard tests")
    stubs = tmp_path / "stubs"
    _write_stubs(stubs)
    acl_h = stubs / "acl/acl.h"
    acl_h.write_text(
        acl_h.read_text(encoding="utf-8").replace(
            "inline aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {",
            "inline int g_ptr_attr_calls = 0;\n"
            "inline aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {\n"
            "    ++g_ptr_attr_calls;",
            1,
        ),
        encoding="utf-8",
    )
    binary = tmp_path / "cpotrf_order_bin"
    cmd = [
        compiler, "-std=c++17", "-O2", "-x", "c++", "-o", str(binary),
        "-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT),
        "-I" + str(ROOT / "src" / "cpotrf"),
        "-include", str(ROOT / "src" / "cpotrf" / "cpotrf_host.cpp"), "-",
    ]
    subprocess.run(cmd, input=ORDER_DRIVER, text=True, check=True)
    res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
