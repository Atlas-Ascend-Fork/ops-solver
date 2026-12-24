# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: real_lu::Ranges::Fits catches std::bad_alloc on cache insert."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

STUB_ACL = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
using aclrtContext = void*;
using aclrtEvent = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
struct aclrtMemLocation { int type; };
struct aclrtPtrAttributes { aclrtMemLocation location; };
inline const void* g_range_base = nullptr;
inline size_t g_range_len = 0;
inline aclError aclrtGetCurrentContext(aclrtContext* c) {
    *c = nullptr;
    return ACL_SUCCESS;
}
inline aclError aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n ? n : 1);
    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtMallocHost(void** p, size_t n) { return aclrtMalloc(p, n, 0); }
inline aclError aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline aclError aclrtCreateEvent(aclrtEvent* e) { *e = nullptr; return ACL_SUCCESS; }
inline aclError aclrtRecordEvent(aclrtEvent, aclrtStream) { return ACL_SUCCESS; }
inline aclError aclrtStreamWaitEvent(aclrtStream, aclrtEvent) { return ACL_SUCCESS; }
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    a->location.type = (g_range_base && p >= g_range_base)
        ? ACL_MEM_LOCATION_TYPE_DEVICE : 0;
    return ACL_SUCCESS;
}
inline aclError aclrtMemGetAddressRange(void*, void** base, size_t* len) {
    if (!g_range_base) return ACL_ERROR_INTERNAL_ERROR;
    *base = const_cast<void*>(g_range_base);
    *len = g_range_len;
    return ACL_SUCCESS;
}
"""

DRIVER = r"""#include <cassert>
#include <cstdlib>
#include <new>
#include "src/utils/real_lu_runtime.h"

static bool g_fail_new = false;
void* operator new(std::size_t sz) {
    if (g_fail_new) {
        throw std::bad_alloc();
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* s) {
    *s = nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}

int main() {
    alignas(16) int devBuf[64]{};
    g_range_base = devBuf;
    g_range_len = sizeof(devBuf);

    g_fail_new = true;
    assert(real_lu::InfoFits(devBuf, 4) == true);

    real_lu::Ranges ranges;
    assert(ranges.Fits(devBuf, 16) == true);
    assert(ranges.Fits(devBuf, sizeof(devBuf) + 4) == false);

    g_fail_new = false;
    assert(ranges.Fits(devBuf, 16) == true);
    assert(ranges.Fits(devBuf + 4, 16) == true);
    return 0;
}
"""


def test_ranges_fits_handles_map_allocation_oom(tmp_path):
    """Ensure Ranges::Fits and InfoFits return safely when std::map throws bad_alloc."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for real_lu Ranges OOM host test")
    inc = tmp_path / "inc"
    (inc / "acl").mkdir(parents=True)
    (inc / "acl" / "acl.h").write_text(STUB_ACL, encoding="utf-8")
    drv = tmp_path / "driver.cpp"
    drv.write_text(DRIVER, encoding="utf-8")
    exe = tmp_path / "ranges_oom_test"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
        str(drv),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
