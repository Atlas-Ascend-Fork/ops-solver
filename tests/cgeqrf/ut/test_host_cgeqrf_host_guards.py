# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for cgeqrf device-pointer guard and async DMA cleanup (#1153)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src" / "cgeqrf" / "cgeqrf_host.cpp"

STUB_ACL = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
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
inline const void* g_device_ptr = nullptr;
inline int g_fail_async_at = 0;
inline int g_fail_sync_at = 0;
inline int g_malloc_calls = 0;
inline int g_async_calls = 0;
inline int g_sync_calls = 0;
inline int g_unsafe_frees = 0;
inline int g_dup_frees = 0;
inline bool g_in_flight = false;
inline std::set<void*> g_live;
inline aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    if (p == g_device_ptr) {
        a->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        return ACL_SUCCESS;
    }
    a->location.type = 0;
    return ACL_SUCCESS;
}
inline aclError aclrtMalloc(void** ptr, size_t n, int) {
    ++g_malloc_calls;
    *ptr = std::malloc(n ? n : 1);
    if (!*ptr) return ACL_ERROR_INTERNAL_ERROR;
    g_live.insert(*ptr);
    return ACL_SUCCESS;
}
inline aclError aclrtMallocHost(void** ptr, size_t n) {
    return aclrtMalloc(ptr, n, 0);
}
inline aclError aclrtFree(void* ptr) {
    if (!ptr) return ACL_SUCCESS;
    if (g_in_flight) ++g_unsafe_frees;
    if (!g_live.erase(ptr)) { ++g_dup_frees; return ACL_ERROR_INTERNAL_ERROR; }
    std::free(ptr);
    return ACL_SUCCESS;
}
inline aclError aclrtFreeHost(void* ptr) { return aclrtFree(ptr); }
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) {
    return ACL_SUCCESS;
}
inline aclError aclrtMemsetAsync(void*, size_t, int, size_t, aclrtStream) {
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpyAsync(void*, size_t, const void*, size_t, int,
                                 aclrtStream) {
    if (++g_async_calls == g_fail_async_at) return ACL_ERROR_INTERNAL_ERROR;
    g_in_flight = true;
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpy2dAsync(void*, size_t, const void*, size_t, size_t,
                                   size_t, int, aclrtStream) {
    g_in_flight = true;
    if (++g_async_calls == g_fail_async_at) return ACL_ERROR_INTERNAL_ERROR;
    return ACL_SUCCESS;
}
inline aclError aclrtSynchronizeStream(aclrtStream) {
    if (++g_sync_calls == g_fail_sync_at) return ACL_ERROR_INTERNAL_ERROR;
    g_in_flight = false;
    return ACL_SUCCESS;
}
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtGetHardwareSyncAddr(void** addr) {
    *addr = reinterpret_cast<void*>(0x1);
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
};
}
"""

DRIVER = r"""#include <cassert>
#include <cstring>
#include <vector>
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = h;
    return ACLSOLVER_STATUS_SUCCESS;
}
void cgeqrf_kernel_do(uint8_t*, int, int, int, int, uint8_t*, uint8_t*,
                      uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t,
                      void*) { g_in_flight = true; }
static void ResetState(const void* devPtr, int failAsyncAt, int failSyncAt) {
    g_device_ptr = devPtr;
    g_fail_async_at = failAsyncAt;
    g_fail_sync_at = failSyncAt;
    g_malloc_calls = g_async_calls = g_sync_calls = 0;
    g_unsafe_frees = g_dup_frees = 0;
    g_in_flight = false;
    g_live.clear();
}
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "";
    int handle = 1;
    int32_t info = 0;
    std::vector<std::complex<float>> a(16, {1.0f, 0.0f});
    std::vector<std::complex<float>> tau(4, {0.0f, 0.0f});
    if (std::strcmp(mode, "dev_a") == 0) {
        ResetState(a.data(), 0, 0);
        assert(aclsolverCgeqrf(&handle, 4, 4, a.data(), 4, tau.data(),
                               &info) == ACL_ERROR_INVALID_PARAM);
        assert(g_malloc_calls == 0);
    } else if (std::strcmp(mode, "dev_tau") == 0) {
        ResetState(tau.data(), 0, 0);
        assert(aclsolverCgeqrf(&handle, 4, 4, a.data(), 4, tau.data(),
                               &info) == ACL_ERROR_INVALID_PARAM);
        assert(g_malloc_calls == 0);
    } else if (std::strcmp(mode, "dev_info") == 0) {
        ResetState(&info, 0, 0);
        assert(aclsolverCgeqrf(&handle, 4, 4, a.data(), 4, tau.data(),
                               &info) == ACL_ERROR_INVALID_PARAM);
        assert(g_malloc_calls == 0);
    } else if (std::strcmp(mode, "h2d_2d_sync_fail") == 0) {
        ResetState(nullptr, 1, 1);
        assert(aclsolverCgeqrf(&handle, 4, 4, a.data(), 4, tau.data(),
                               &info) != 0);
        assert(g_sync_calls == 1 && g_unsafe_frees == 0 && !g_live.empty());
    } else if (std::strcmp(mode, "h2d_2d_sync_ok") == 0) {
        ResetState(nullptr, 1, 0);
        assert(aclsolverCgeqrf(&handle, 4, 4, a.data(), 4, tau.data(),
                               &info) != 0);
        assert(g_sync_calls == 1 && g_unsafe_frees == 0 && g_live.empty());
    } else if (std::strcmp(mode, "d2h_2d_sync_fail") == 0) {
        ResetState(nullptr, 4, 2);
        assert(aclsolverCgeqrf(&handle, 4, 4, a.data(), 4, tau.data(),
                               &info) != 0);
        assert(g_sync_calls == 2 && g_unsafe_frees == 0 && !g_live.empty());
    } else if (std::strcmp(mode, "lda_overflow") == 0) {
        // n * lda * sizeof(complex64) 超 int64：m=1、n=4、lda=2^60；旧式只单独查 lda 上界
        ResetState(nullptr, 0, 0);
        assert(aclsolverCgeqrf(&handle, 1, 4, a.data(), int64_t(1) << 60, tau.data(),
                               &info) == ACL_ERROR_INVALID_PARAM);
        assert(g_malloc_calls == 0);
    } else {
        return 2;
    }
    assert(g_dup_frees == 0);
    return 0;
}
"""


@pytest.fixture(scope="module")
def cgeqrf_binary(tmp_path_factory):
    """Compile cgeqrf_host.cpp onto minimal ACL/platform stubs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for cgeqrf Host guard tests")
    tmp = tmp_path_factory.mktemp("cgeqrf_host_guards")
    stubs = tmp / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(STUB_ACL, encoding="utf-8")
    (stubs / "securec.h").write_text("#pragma once\n", encoding="utf-8")
    (stubs / "tiling/platform/platform_ascendc.h").write_text(
        STUB_PLATFORM, encoding="utf-8"
    )
    out = tmp / "cgeqrf_guards"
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
        "-I" + str(ROOT),
        "-I" + str(SOURCE.parent),
        "-include",
        str(SOURCE),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    return out


def test_cgeqrf_host_guards_and_async_cleanup_contract():
    """Verify A2/A3 cgeqrf checks HasDeviceBuffer and syncs on 2D async fails."""
    text = SOURCE.read_text(encoding="utf-8")
    assert "HasDeviceBuffer(A, tau, info, nullptr)" in text
    for direction in ("HOST_TO_DEVICE", "DEVICE_TO_HOST"):
        copy_call = text.split("aclrtMemcpy2dAsync(")
        assert any(
            f"ACL_MEMCPY_{direction}, stream),\n                syncAndCleanup());"
            in call
            for call in copy_call[1:]
        )


@pytest.mark.parametrize(
    "mode",
    [
        "dev_a",
        "dev_tau",
        "dev_info",
        "h2d_2d_sync_fail",
        "h2d_2d_sync_ok",
        "d2h_2d_sync_fail",
        "lda_overflow",
    ],
)
def test_cgeqrf_host_guard_and_cleanup_execution(cgeqrf_binary, mode):
    """拒绝 Device 指针入参与 n·lda 字节间距溢出，并在 2D 异步拷贝失败时先同步流、同步失败时滞留防 UAF。"""
    subprocess.run([cgeqrf_binary, mode], check=True)
