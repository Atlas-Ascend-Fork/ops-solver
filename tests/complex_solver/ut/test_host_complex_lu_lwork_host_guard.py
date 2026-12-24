# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: aclsolverCgetrf_bufferSize / Cgetri_bufferSize reject Device Lwork pointers."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

LU_LWORK_ACL = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
struct aclrtPtrAttributes {
    struct {
        int type;
        int id;
    } location;
};
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INTERNAL = 500000;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0;
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 1;
inline const void* g_device_lwork_ptr = nullptr;
inline int g_attr_rc = ACL_SUCCESS;
inline int aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* attr) {
    if (g_attr_rc != ACL_SUCCESS) {
        return g_attr_rc;
    }
    attr->location.id = 0;
    attr->location.type =
        (p == g_device_lwork_ptr) ? ACL_MEM_LOCATION_TYPE_DEVICE
                                  : ACL_MEM_LOCATION_TYPE_HOST;
    return ACL_SUCCESS;
}
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
inline int aclrtGetLastError(int) { return ACL_SUCCESS; }
inline int aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream) { return ACL_SUCCESS; }
inline int aclrtMallocHost(void** p, size_t n) { *p = std::calloc(1, n ? n : 1); return *p ? 0 : 1; }
inline int aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }
inline int aclrtGetDevice(int* id) { *id = 0; return ACL_SUCCESS; }
inline int aclrtMemGetAddressRange(void* p, void** b, size_t* s) { *b = p; *s = 1 << 20; return ACL_SUCCESS; }
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() { static PlatformAscendCManager m; return &m; } unsigned GetCoreNumAiv() { return 48; } }; }
"""

LU_LWORK_DRIVER = r"""#include "cann_ops_solver.h"
#include "src/utils/complex_solver_launch.h"
#include <cassert>
#include <sys/mman.h>

extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* s) {
    *s = nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}
void ComplexSolverFillInfo(int*, int, int, uint32_t, void*) {}
void ComplexSolverGetrf(ComplexSolverShape, void*, void*, int*, int*, uint32_t, void*) {}
void ComplexSolverGetri(ComplexSolverShape, const void*, const int*, const void*, int*, bool, uint32_t, void*) {}
void ComplexSolverCopyInverse(int, int, const void*, void*, const int*, uint32_t, void*) {}
void ComplexSolverDistributedPanel(ComplexSolverShape, void*, void*, void*, void*, int, int, uint32_t, void*) {}
void ComplexSolverBlockedGetri(ComplexSolverShape, const void*, const int*, const void*, int*, bool, uint32_t, void*) {}
void ComplexSolverCubeUpdate(ComplexSolverShape, ComplexSolverUpdateGeometry, const void*, const void*, const int*, bool, bool, int, int, uint32_t, void*) {}

int main() {
    int token = 1;
    aclsolverHandle_t h = &token;
    void* trap_page = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(trap_page != MAP_FAILED);
    int* device_lwork = static_cast<int*>(trap_page);
    g_device_lwork_ptr = device_lwork;

    assert(aclsolverCgetrf_bufferSize(h, 4, 4, nullptr, 4, device_lwork) ==
           ACLSOLVER_STATUS_INVALID_VALUE);
    assert(aclsolverCgetri_bufferSize(h, 4, nullptr, 4, device_lwork) ==
           ACLSOLVER_STATUS_INVALID_VALUE);

    int host_lwork = -1;
    assert(aclsolverCgetrf_bufferSize(h, 4, 4, nullptr, 4, &host_lwork) ==
           ACLSOLVER_STATUS_SUCCESS);
    assert(host_lwork >= 0);

    host_lwork = -1;
    assert(aclsolverCgetri_bufferSize(h, 4, nullptr, 4, &host_lwork) ==
           ACLSOLVER_STATUS_SUCCESS);
    assert(host_lwork == 16);

    // Unregistered Host pointers where PointerGetAttributes fails must remain usable.
    g_attr_rc = ACL_ERROR_INTERNAL;
    host_lwork = -1;
    assert(aclsolverCgetrf_bufferSize(h, 800, 16, nullptr, 800, &host_lwork) ==
           ACLSOLVER_STATUS_SUCCESS);
    assert(host_lwork > 0);
    host_lwork = -1;
    assert(aclsolverCgetri_bufferSize(h, 6, nullptr, 6, &host_lwork) ==
           ACLSOLVER_STATUS_SUCCESS);
    assert(host_lwork == 36);

    munmap(trap_page, 4096);
    return 0;
}
"""


def test_complex_lu_buffer_size_rejects_device_lwork(tmp_path):
    """Ensure Cgetrf/Cgetri _bufferSize reject Device Lwork before dereferencing."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ required for complex LU bufferSize Lwork guard test")
    stubs = tmp_path / "lwork_stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(LU_LWORK_ACL, encoding="utf-8")
    for rel in ("acl/acl_rt.h", "tiling/platform/platform_ascendc.h"):
        (stubs / rel).write_text('#include "acl/acl.h"\n', encoding="utf-8")
    driver_cpp = tmp_path / "lwork_driver.cpp"
    driver_cpp.write_text(LU_LWORK_DRIVER, encoding="utf-8")
    binary = tmp_path / "complex_lu_lwork_guard"
    cmd = [
        gxx,
        "-std=c++17",
        "-O2",
        "-I" + str(stubs),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
        str(driver_cpp),
        str(ROOT / "src/cgetrf/cgetrf_host.cpp"),
        str(ROOT / "src/cgetri/cgetri_host.cpp"),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(binary)], check=True)
