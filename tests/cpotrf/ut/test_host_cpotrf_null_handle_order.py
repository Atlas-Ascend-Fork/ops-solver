# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：aclsolverCpotrf / RunInPlace / aclsolverCpotrfBatched 空句柄守卫。"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CPOTRF_SRC = ROOT / "src" / "cpotrf" / "arch35" / "cpotrf.cpp"
CPOTRF_BATCHED_SRC = ROOT / "src" / "cpotrf_batched" / "arch35" / "cpotrf_batched.cpp"

ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
using aclrtEvent = void*;
using aclrtContext = void*;
enum aclrtEventRecordedStatus { ACL_EVENT_RECORDED_STATUS_NOT_READY, ACL_EVENT_RECORDED_STATUS_COMPLETE };
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_HBM_MEM = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEM_LOCATION_TYPE_HOST = 1;
struct aclrtPtrAttributes {
    struct {
        int type;
        long long id;
    } location;
};
int aclrtPointerGetAttributes(const void* ptr, aclrtPtrAttributes* attr);
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
OK(aclrtGetDevice, (int* id), *id = 0)
OK(aclrtMemGetAddressRange, (void* p, void** b, size_t* n), *b = p, *n = 1 << 20)
OK(aclrtGetLastError, (int)) OK(aclrtPeekAtLastError, (int))
OK(aclrtMallocHost, (void** p, size_t n), *p = std::malloc(n))
OK(aclrtFreeHost, (void* p), std::free(p))
OK(aclrtSynchronizeStream, (aclrtStream))
OK(aclrtSynchronizeEvent, (aclrtEvent))
OK(aclrtDestroyEvent, (aclrtEvent))
OK(aclrtRecordEvent, (aclrtEvent, aclrtStream))
OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30)
OK(aclrtMemcpy, (void*, size_t, const void*, size_t, int))
OK(aclrtMemcpyAsync, (void*, size_t, const void*, size_t, int, aclrtStream))
OK(aclrtFree, (void* p), std::free(p))
OK(aclrtQueryEventStatus, (aclrtEvent, aclrtEventRecordedStatus* s), *s = ACL_EVENT_RECORDED_STATUS_COMPLETE)
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
inline int aclrtCreateEvent(aclrtEvent* e) { *e = (void*)0x1; return ACL_SUCCESS; }
inline int aclrtMalloc(void** p, size_t size, int) { *p = std::malloc(size); return *p == nullptr; }
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() { static PlatformAscendCManager instance; return &instance; }
    unsigned GetCoreNumAic() { return 2; }
    unsigned GetCoreNumAiv() { return 48; }
};
}
"""

DRIVER = r"""#include <acl/acl.h>
#include "cann_ops_solver.h"
#include "src/utils/cholesky/cholesky.h"
static int g_runtime_queries = 0;
static int g_attr_type = ACL_MEM_LOCATION_TYPE_HOST;
int aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* attr) {
    ++g_runtime_queries;
    attr->location = {g_attr_type, 0};
    return ACL_SUCCESS;
}
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream) {
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
namespace Cholesky {
aclsolverStatus_t ReportError(aclsolverStatus_t status, const char*) { return status; }
aclsolverStatus_t Finish(aclsolverHandle_t handle, int* info, int argument) {
    if (!handle) return ACLSOLVER_STATUS_NOT_INITIALIZED;
    if (argument) {
        if (info) *info = -argument;
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t AcquireScratch(aclsolverHandle_t handle, aclrtStream* stream, size_t, aclsolverFloatComplex**) {
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
bool UseBufferedSolve(int, int, int) { return false; }
void Factor(aclrtStream, bool, int, aclsolverFloatComplex*, aclsolverFloatComplex**, int, int*, int,
            aclsolverFloatComplex*) {}
void Inverse(aclrtStream, bool, int, aclsolverFloatComplex*, int, aclsolverFloatComplex*, int*) {}
}  // namespace Cholesky
int main() {
    aclsolverFloatComplex a[4] = {}, w[16] = {};
    aclsolverFloatComplex* array[2] = {a, a};
    void* dummy_handle = reinterpret_cast<void*>(0x1);
    for (int mode = 0; mode < 6; ++mode) {
        g_runtime_queries = 0;
        g_attr_type = ACL_MEM_LOCATION_TYPE_HOST;
        int info_buf = -99;
        aclsolverStatus_t status = ACLSOLVER_STATUS_SUCCESS;
        if (mode == 0) {
            status = aclsolverCpotrf(nullptr, ACLSOLVER_FILL_MODE_UPPER, 2, a, 2, w, 16, &info_buf);
        } else if (mode == 1) {
            status = Cholesky::RunInPlace(nullptr, ACLSOLVER_FILL_MODE_UPPER, 2, a, 2, w, 16, &info_buf, true);
        } else if (mode == 2) {
            status = aclsolverCpotrfBatched(nullptr, ACLSOLVER_FILL_MODE_UPPER, 2, array, 2, &info_buf, 2);
        } else if (mode == 3) {
            status = aclsolverCpotrf(dummy_handle, ACLSOLVER_FILL_MODE_UPPER, 2, a, 2, w, 16, &info_buf);
        } else if (mode == 4) {
            status = Cholesky::RunInPlace(dummy_handle, ACLSOLVER_FILL_MODE_UPPER, 2, a, 2, w, 16, &info_buf, true);
        } else {
            status = aclsolverCpotrfBatched(dummy_handle, ACLSOLVER_FILL_MODE_UPPER, 2, array, 2, &info_buf, 2);
        }
        std::printf("RESULT %d %d %d %d\n", mode, int(status), g_runtime_queries, info_buf);
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def cpotrf_order_binary(tmp_path_factory):
    """Compile cpotrf.cpp and cpotrf_batched.cpp onto ACL stubs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for cpotrf null-handle order tests")
    stubs = tmp_path_factory.mktemp("cpotrf_null_handle_order")
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(ACL_STUB)
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n')
    out = stubs / "entries"
    cmd = [
        compiler,
        "-std=c++17",
        "-x",
        "c++",
        "-o",
        str(out),
        "-Wl,--unresolved-symbols=ignore-all",
        "-I" + str(stubs),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
        str(CPOTRF_SRC),
        str(CPOTRF_BATCHED_SRC),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    run = subprocess.run([out], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines()]
    assert len(rows) == 6, run.stdout + run.stderr
    return {int(row[1]): " ".join(row[2:]) for row in rows}


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (0, "1 0 -99"),
        (1, "1 0 -99"),
        (2, "1 0 -99"),
        (3, "3 1 -99"),
        (4, "3 1 -99"),
        (5, "3 1 -99"),
    ],
)
def test_cpotrf_null_handle_order(cpotrf_order_binary, mode, expected):
    """handle==nullptr 优先返回 NOT_INITIALIZED 且不触发 DeviceSpan 查询。"""
    assert cpotrf_order_binary.get(mode) == expected
