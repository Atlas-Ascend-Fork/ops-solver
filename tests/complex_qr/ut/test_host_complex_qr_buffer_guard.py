# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：ComplexQrQueryBytes 与 ComplexQrQuery 拒绝 Device 侧 lwork 输出指针。"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src" / "utils" / "complex_qr" / "arch35" / "complex_qr_host.cpp"

ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
inline const void* g_device_lwork = nullptr;
inline const void* g_fail_query_lwork = nullptr;
inline int aclrtPointerGetAttributes(const void* ptr, aclrtPtrAttributes* attr) {
    if (ptr == g_fail_query_lwork) {
        return 1;
    }
    attr->location.id = 0;
    attr->location.type = (ptr == g_device_lwork) ? ACL_MEM_LOCATION_TYPE_DEVICE
                                                  : ACL_MEM_LOCATION_TYPE_HOST;
    return ACL_SUCCESS;
}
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
inline const char* aclrtGetSocName() { const char* soc = std::getenv("STUB_SOC"); return soc != nullptr ? soc : "Ascend950PR"; }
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

DRIVER = r"""#include <sys/mman.h>
struct _aclsolver_handle {};
static _aclsolver_handle g_handle;
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream) {
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
void ComplexQrInfo(int*, int, void*) {}
static int StubCheck(const ComplexQrCall&, bool) { return 0; }
static bool StubEmpty(const ComplexQrCall&) { return false; }
static bool StubWorkspace(const ComplexQrCall&, size_t& bytes) {
    bytes = 1024;
    return true;
}
static int StubExecCheck(const ComplexQrCall&, int*, bool) { return 0; }
static void StubValidate(const float*, const float*, const float*, int*, ComplexQrShape, void*) {}
static void StubExecute(float*, float*, float*, float*, float*, int*, ComplexQrShape, void*) {}
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "";
    void* guard_page = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guard_page == MAP_FAILED) return 2;
    size_t host_bytes = 0;
    int host_elems = 0;
    int fail_query_elems = 0;
    g_device_lwork = guard_page;
    g_fail_query_lwork = &fail_query_elems;
    const ComplexQrPolicy policy{StubCheck, StubEmpty, StubWorkspace, StubExecCheck,
                                 StubValidate, StubExecute, 10, 13, "aclsolverCgeqrf"};
    const ComplexQrCall call{ComplexQrOperation::Factor, 4, 4, 0, 0, 0, 0, 4, 0, 0,
                             nullptr, nullptr, nullptr, nullptr};
    aclsolverStatus_t st = ACLSOLVER_STATUS_SUCCESS;
    size_t out_val = 0;
    if (std::strcmp(mode, "dev_bytes") == 0) {
        st = ComplexQrQueryBytes(policy, &g_handle, call, static_cast<size_t*>(guard_page));
    } else if (std::strcmp(mode, "host_bytes") == 0) {
        st = ComplexQrQueryBytes(policy, &g_handle, call, &host_bytes);
        out_val = host_bytes;
    } else if (std::strcmp(mode, "dev_elems") == 0) {
        st = ComplexQrQuery(policy, &g_handle, call, static_cast<int*>(guard_page));
    } else if (std::strcmp(mode, "fail_query_elems") == 0) {
        st = ComplexQrQuery(policy, &g_handle, call, &fail_query_elems);
        out_val = static_cast<size_t>(fail_query_elems);
    } else if (std::strcmp(mode, "soc_bytes") == 0) {
        st = ComplexQrQueryBytes(policy, &g_handle, call, &host_bytes);
        out_val = host_bytes;
    } else if (std::strcmp(mode, "soc_elems") == 0) {
        st = ComplexQrQuery(policy, &g_handle, call, &host_elems);
        out_val = static_cast<size_t>(host_elems);
    } else {
        st = ComplexQrQuery(policy, &g_handle, call, &host_elems);
        out_val = static_cast<size_t>(host_elems);
    }
    std::printf("RESULT %d %zu\n", int(st), out_val);
    munmap(guard_page, 4096);
    return 0;
}
"""


@pytest.fixture(scope="module")
def complex_qr_query_binary(tmp_path_factory):
    """Compile complex_qr_host.cpp onto minimal ACL stubs with PROT_NONE lwork."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for complex_qr buffer guard tests")
    stubs = tmp_path_factory.mktemp("complex_qr_buffer_guard")
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(ACL_STUB)
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n')
    out = stubs / "complex_qr_buffer_guard"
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
        "-include",
        str(SOURCE),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    return out


def _run_mode(binary, mode):
    return subprocess.run([binary, mode], capture_output=True, text=True, check=True)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("dev_bytes", ["RESULT", "3", "0"]),
        ("host_bytes", ["RESULT", "0", "1024"]),
        ("dev_elems", ["RESULT", "3", "0"]),
        ("host_elems", ["RESULT", "0", "128"]),
        ("fail_query_elems", ["RESULT", "0", "128"]),
    ],
)
def test_complex_qr_query_device_lwork(complex_qr_query_binary, mode, expected):
    """Device lwork/bytes 指针返回 INVALID_VALUE 且不触发 Host 解引用崩溃。"""
    run = _run_mode(complex_qr_query_binary, mode)
    assert run.stdout.split() == expected


@pytest.mark.parametrize("mode", ["soc_bytes", "soc_elems"])
def test_complex_qr_query_rejects_non_ascend950(complex_qr_query_binary, mode):
    """非 Ascend950 SoC 上 bufferSize/查询入口返回 ARCH_MISMATCH 且不写输出。"""
    run = subprocess.run(
        [complex_qr_query_binary, mode],
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ, STUB_SOC="Ascend910B"),
    )
    assert run.stdout.split() == ["RESULT", "8", "0"], run.stdout + run.stderr
