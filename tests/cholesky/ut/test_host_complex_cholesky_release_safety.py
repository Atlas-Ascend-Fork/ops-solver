# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: Cholesky::CheckBatchedArraySpans retains pinned host slots when sync fails."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

SPAN_ACL_STUB = r"""#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using aclError = int;
using aclrtStream = void*;
struct aclrtPtrAttributes {
    struct {
        int type;
        unsigned long long id;
    } location;
};
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_RT_FAILURE = 107003;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 1;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 2;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0;
inline int g_span_allocs = 0;
inline int g_span_frees = 0;
inline int g_span_inflight = 0;
inline int g_span_freed_inflight = 0;
inline int g_span_fail_copy_at = 0;
inline int g_span_copy_calls = 0;
inline int g_span_sync_calls = 0;
inline bool g_span_sync_fail = false;
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtMallocHost(void** ptr, size_t n) {
    ++g_span_allocs;
    *ptr = std::calloc(1, n ? n : 1);
    return *ptr ? ACL_SUCCESS : ACL_ERROR_RT_FAILURE;
}
inline aclError aclrtFreeHost(void* ptr) {
    if (!ptr) {
        return ACL_SUCCESS;
    }
    ++g_span_frees;
    if (g_span_inflight > 0) {
        ++g_span_freed_inflight;
    }
    std::free(ptr);
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpy(void* dst, size_t, const void* src, size_t n, int) {
    if (dst && src && n) {
        std::memcpy(dst, src, n);
    }
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream) {
    ++g_span_copy_calls;
    if (g_span_fail_copy_at == g_span_copy_calls) {
        return ACL_ERROR_RT_FAILURE;
    }
    ++g_span_inflight;
    return ACL_SUCCESS;
}
inline aclError aclrtSynchronizeStream(aclrtStream) {
    ++g_span_sync_calls;
    if (g_span_sync_fail) {
        return ACL_ERROR_RT_FAILURE;
    }
    g_span_inflight = 0;
    return ACL_SUCCESS;
}
inline aclError aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* attr) {
    attr->location = {ACL_MEM_LOCATION_TYPE_DEVICE, 0};
    return ACL_SUCCESS;
}
inline aclError aclrtGetDevice(int* dev) {
    *dev = 0;
    return ACL_SUCCESS;
}
inline aclError aclrtMemGetAddressRange(void* p, void** base, size_t* size) {
    *base = p;
    *size = 0x100000;
    return ACL_SUCCESS;
}
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager obj;
        return &obj;
    }
    int GetCoreNumAiv() { return 48; }
};
}
"""

SPAN_DRIVER = r"""#include "src/utils/cholesky/cholesky_span.h"
#include <cassert>

int main() {
    uint64_t arr_a[2] = {0, 0};
    uint64_t arr_b[2] = {0, 0};
    Cholesky::BatchedPointerView two_views[2] = {
        {arr_a, 3, 64},
        {arr_b, 6, 64},
    };
    int stream_tok = 0;
    aclrtStream stream = &stream_tok;

    auto reset = [](int fail_copy, bool fail_sync) {
        g_span_allocs = g_span_frees = g_span_inflight = 0;
        g_span_freed_inflight = g_span_copy_calls = g_span_sync_calls = 0;
        g_span_fail_copy_at = fail_copy;
        g_span_sync_fail = fail_sync;
    };

    // Case 1: all D2H copies enqueued, stream sync fails -> retain pinned buffer.
    reset(0, true);
    assert(Cholesky::CheckBatchedArraySpans(two_views, 2, 2, stream, "cpotrf_batched") ==
           ACLSOLVER_STATUS_EXECUTION_FAILED);
    assert(g_span_sync_calls == 1 && g_span_frees == 0 && g_span_freed_inflight == 0);

    // Case 2: first copy fails before enqueue -> skip stream sync, safe to free.
    reset(1, true);
    assert(Cholesky::CheckBatchedArraySpans(two_views, 1, 2, stream, "cpotrf_batched") ==
           ACLSOLVER_STATUS_EXECUTION_FAILED);
    assert(g_span_sync_calls == 0 && g_span_frees == 1 && g_span_freed_inflight == 0);

    // Case 3: first copy enqueued, second fails, sync drains stream -> safe to free.
    reset(2, false);
    assert(Cholesky::CheckBatchedArraySpans(two_views, 2, 2, stream, "cpotrs_batched") ==
           ACLSOLVER_STATUS_EXECUTION_FAILED);
    assert(g_span_sync_calls == 1 && g_span_frees == 1 && g_span_freed_inflight == 0);

    // Case 4: first copy enqueued, second fails AND sync fails -> retain pinned buffer.
    reset(2, true);
    assert(Cholesky::CheckBatchedArraySpans(two_views, 2, 2, stream, "cpotrs_batched") ==
           ACLSOLVER_STATUS_EXECUTION_FAILED);
    assert(g_span_sync_calls == 1 && g_span_frees == 0 && g_span_freed_inflight == 0);

    // Case 5: normal completion frees pinned slots cleanly.
    reset(0, false);
    assert(Cholesky::CheckBatchedArraySpans(two_views, 2, 2, stream, "cpotrf_batched") ==
           ACLSOLVER_STATUS_SUCCESS);
    assert(g_span_sync_calls == 1 && g_span_frees == 1 && g_span_freed_inflight == 0);
    return 0;
}
"""


def test_cholesky_download_pointer_arrays_retains_on_sync_fail(tmp_path):
    """Ensure CheckBatchedArraySpans never frees in-flight pinned slots on sync failure."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ required for cholesky span release safety test")
    stubs = tmp_path / "span_stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(SPAN_ACL_STUB, encoding="utf-8")
    for rel in ("acl/acl_rt.h", "tiling/platform/platform_ascendc.h"):
        (stubs / rel).write_text('#include "acl/acl.h"\n', encoding="utf-8")
    src = tmp_path / "span_driver.cpp"
    src.write_text(SPAN_DRIVER, encoding="utf-8")
    exe = tmp_path / "span_release_ut"
    cmd = [
        gxx,
        "-std=c++17",
        "-O2",
        "-I" + str(stubs),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
        str(src),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
