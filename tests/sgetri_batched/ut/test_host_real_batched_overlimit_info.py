# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: over-limit batchSize writes single info slot."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
using aclrtStream = void*;
using aclrtContext = void*;
using aclrtEvent = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEM_MALLOC_NORMAL_ONLY = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 0;
struct aclrtMemLocation { int type; };
struct aclrtPtrAttributes { aclrtMemLocation location; };
inline const void* g_info_base = nullptr;
inline size_t g_info_len = 0;
inline const void* g_not_device = nullptr;
inline aclError aclrtGetCurrentContext(aclrtContext* c) { *c = nullptr; return 0; }
inline aclError aclrtMalloc(void**, size_t, int) { return 0; }
inline aclError aclrtMallocHost(void**, size_t) { return 0; }
inline aclError aclrtFree(void*) { return 0; }
inline aclError aclrtFreeHost(void*) { return 0; }
inline aclError aclrtMemcpyAsync(void*, size_t, const void*, size_t, int,
                                 aclrtStream) { return 0; }
inline aclError aclrtMemsetAsync(void*, size_t, int, size_t, aclrtStream) {
    return 0;
}
inline aclError aclrtSynchronizeStream(aclrtStream) { return 0; }
inline aclError aclrtCreateEvent(aclrtEvent*) { return 0; }
inline aclError aclrtRecordEvent(aclrtEvent, aclrtStream) { return 0; }
inline aclError aclrtStreamWaitEvent(aclrtStream, aclrtEvent) { return 0; }
inline aclError aclrtGetLastError(int) { return 0; }
inline aclError aclrtPeekAtLastError(int) { return 0; }
inline aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    if (p == g_not_device) {
        a->location.type = ACL_MEM_LOCATION_TYPE_HOST;
        return ACL_SUCCESS;
    }
    (void)p;
    a->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    return ACL_SUCCESS;
}
inline aclError aclrtMemGetAddressRange(void*, void** b, size_t* n) {
    *b = const_cast<void*>(g_info_base);
    *n = g_info_len;
    return ACL_SUCCESS;
}
"""

DRIVER = r"""#include <cassert>
#include "src/utils/real_lu_common.h"

static int g_fill_calls = 0;
static int g_last_count = 0;

extern "C" {
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = h ? static_cast<_aclsolver_handle*>(h)->stream : nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}
void real_lu_fill_info_do(void* info, int count, int value, aclrtStream) {
    ++g_fill_calls;
    g_last_count = count;
    int* p = static_cast<int*>(info);
    for (int i = 0; i < count; ++i) { p[i] = value; }
}
void real_lu_factor_do(void*, int, int, int, void*, void*, aclrtStream) {}
void real_lu_thin_factor_do(void*, void*, int, int, int, void*, void*, aclrtStream) {}
void real_lu_inverse_do(const void*, const void*, const void*, void*, int, int, int,
                        int, bool, bool, aclrtStream) {}
void real_lu_copy_do(const void*, void*, const void*, int, int, aclrtStream) {}
void real_lu_small_do(const void*, void*, const void*, void*, int, int, bool, bool,
                      aclrtStream) {}
void real_lu_finite_do(const void*, void*, int, int, int, int, bool, int,
                       aclrtStream) {}
int real_lu_vector_cores() { return 1; }
int real_lu_cube_cores() { return 1; }
int real_lu_blocked_factor_do(void*, void*, void*, void*, int, int, int, aclrtStream) {
    return 0;
}
int real_lu_gemm_do(const void*, const void*, void*, const void*, int, int, int, int,
                    int64_t, int, int64_t, int64_t, int64_t, bool, aclrtStream) {
    return 0;
}
int real_lu_blocked_inverse_do(const void*, const void*, const void*, void*, void*, int,
                               int, int, int, bool, bool, aclrtStream) {
    return 0;
}
}

int main() {
    int streamTok = 1;
    _aclsolver_handle h;
    h.stream = &streamTok;
    const float* aArr[2]{};
    float* cArr[2]{};
    alignas(16) int info[4] = {-99, -99, -99, -99};
    g_info_base = info;
    g_info_len = sizeof(info);
    const int over = real_lu::MAX_BATCH + 1;

    g_fill_calls = 0;
    info[0] = -99;
    info[1] = -99;
    assert(aclsolverSgetriBatched(&h, 2, aArr, 2, nullptr, cArr, 2, info, over) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_fill_calls == 1 && g_last_count == 1 && info[0] == -8 && info[1] == -99);

    g_fill_calls = 0;
    info[0] = -99;
    assert(aclsolverSgetriBatched(&h, -1, aArr, 2, nullptr, cArr, 2, info, over) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_fill_calls == 1 && g_last_count == 1 && info[0] == -1);

    g_fill_calls = 0;
    assert(aclsolverSgetriBatched(&h, -1, aArr, 2, nullptr, cArr, 2, info, 3) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_fill_calls == 1 && g_last_count == 3 && info[2] == -1);

    g_fill_calls = 0;
    info[0] = -99;
    info[1] = -99;
    assert(aclsolverSmatinvBatched(&h, 2, aArr, 2, cArr, 2, info, over) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_fill_calls == 1 && g_last_count == 1 && info[0] == -7 && info[1] == -99);

    g_fill_calls = 0;
    info[0] = -99;
    assert(aclsolverSmatinvBatched(&h, -1, aArr, 2, cArr, 2, info, over) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_fill_calls == 1 && g_last_count == 1 && info[0] == -1);

    // 首槽非有效 Device 槽位（docs batchSize 行口径）：不写、仍返回 INVALID_VALUE
    g_fill_calls = 0;
    info[0] = -99;
    g_not_device = info;
    assert(aclsolverSgetriBatched(&h, 2, aArr, 2, nullptr, cArr, 2, info, over) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_fill_calls == 0 && info[0] == -99);
    g_not_device = nullptr;

    g_fill_calls = 0;
    info[0] = -99;
    g_not_device = info;
    assert(aclsolverSmatinvBatched(&h, 2, aArr, 2, cArr, 2, info, over) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_fill_calls == 0 && info[0] == -99);
    g_not_device = nullptr;

    // info 为有效 Device 槽位但容量不足 count 个 int：同样不写（Invalid 的容量守卫）
    g_fill_calls = 0;
    info[0] = -99;
    const size_t saved_len = g_info_len;
    g_info_len = sizeof(int);
    assert(aclsolverSgetriBatched(&h, -1, aArr, 2, nullptr, cArr, 2, info, 3) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(g_fill_calls == 0 && info[0] == -99);
    g_info_len = saved_len;
    return 0;
}
"""


# 9866d16 起 real LU 批量族超限/负值回写仅 info[0] 单槽（上方行为测试为证）；
# 中英 docs 的 batchSize 参数行须保持同一口径，防止文档回退为旧的"超限写全部槽位"。
OVERLIMIT_DOC_SYNC = [
    ("docs/zh/sgetri_batched.md", "超限写全部", "仅写首槽"),
    (
        "docs/en/sgetri_batched.md",
        "written to all batchSize slots",
        "write only the first slot",
    ),
    ("docs/zh/smatinv_batched.md", "超限写全部", "仅写首槽"),
    (
        "docs/en/smatinv_batched.md",
        "written to all batchSize slots",
        "write only the first slot",
    ),
]


def test_overlimit_write_scope_docs_match_single_slot():
    """Docs must state single-slot write-back, never the stale all-slots claim."""
    for rel, stale, required in OVERLIMIT_DOC_SYNC:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert stale not in text, f"{rel} still claims all-slot over-limit writes"
        assert required in text, f"{rel} lacks single-slot over-limit wording"


# 首槽非有效 Device 槽位分支：中英两版须同时写明"不写"与"仍返回 INVALID_VALUE"
# （与 Invalid 实现的 Device/容量守卫一致），防止单侧回退或丢失返回码口径。
DEVICE_SLOT_CLAUSE = [
    ("docs/zh/sgetri_batched.md", "不写、仍返回 `ACLSOLVER_STATUS_INVALID_VALUE`"),
    (
        "docs/en/sgetri_batched.md",
        "nothing is written and the call still returns "
        "`ACLSOLVER_STATUS_INVALID_VALUE`",
    ),
    ("docs/zh/smatinv_batched.md", "不写、仍返回 `ACLSOLVER_STATUS_INVALID_VALUE`"),
    (
        "docs/en/smatinv_batched.md",
        "nothing is written and the call still returns "
        "`ACLSOLVER_STATUS_INVALID_VALUE`",
    ),
]


def test_overlimit_device_slot_clause_symmetric():
    """Both languages must pin the no-write branch and its INVALID_VALUE return."""
    for rel, clause in DEVICE_SLOT_CLAUSE:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert clause in text, f"{rel} lacks the device-slot no-write/return clause"


def test_real_batched_overlimit_writes_single_info(tmp_path):
    """Verify over-limit batchSize writes single info slot on Sgetri/Smatinv."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for batched inverse info host test")
    inc = tmp_path / "inc"
    (inc / "acl").mkdir(parents=True)
    (inc / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    drv = tmp_path / "driver.cpp"
    drv.write_text(DRIVER, encoding="utf-8")
    exe = tmp_path / "overlimit_info_test"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
        str(drv),
        str(ROOT / "src" / "sgetri_batched" / "sgetri_batched_host.cpp"),
        str(ROOT / "src" / "smatinv_batched" / "smatinv_batched_host.cpp"),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
