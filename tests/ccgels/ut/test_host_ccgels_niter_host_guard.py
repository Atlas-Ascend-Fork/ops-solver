# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：ComplexQrRun / aclsolverCCgels 在写 *niter 前拦截 Device 指针。"""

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
inline const void* g_device_info = nullptr;
inline const void* g_device_work = nullptr;
inline const void* g_device_niter = nullptr;
inline const void* g_fail_query_niter = nullptr;
inline int aclrtPointerGetAttributes(const void* ptr, aclrtPtrAttributes* attr) {
    if (ptr == g_fail_query_niter) {
        return 1;
    }
    attr->location.id = 0;
    attr->location.type =
        (ptr == g_device_info || ptr == g_device_work || ptr == g_device_niter)
            ? ACL_MEM_LOCATION_TYPE_DEVICE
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
OK(aclrtMemcpy, (void* dst, size_t, const void*, size_t n, int kind),
   if (kind == ACL_MEMCPY_DEVICE_TO_HOST && dst) std::memset(dst, 0, n))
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

DRIVER = r"""#include <sys/mman.h>
struct _aclsolver_handle {};
static _aclsolver_handle g_handle;
static int g_info_calls = 0;
static int g_last_info = -99;
static int g_validates = 0;
static int g_executes = 0;
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream) {
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
void ComplexQrInfo(int* info, int value, void*) {
    ++g_info_calls;
    if (info) g_last_info = value;
}
static int StubCheck(const ComplexQrCall&, bool) { return 0; }
static bool StubEmpty(const ComplexQrCall&) { return false; }
static bool StubWorkspace(const ComplexQrCall&, size_t& bytes) { bytes = 64; return true; }
static int StubExecCheck(const ComplexQrCall&, int* niter, bool afterWorkspace) {
    return afterWorkspace && !niter ? 12 : 0;
}
static void StubValidate(const float*, const float*, const float*, int*, ComplexQrShape, void*) { ++g_validates; }
static void StubExecute(float*, float*, float*, float*, float*, int*, ComplexQrShape, void*) { ++g_executes; }
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "";
    int info_buf = 0;
    void* guard_page = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guard_page == MAP_FAILED) return 2;
    int host_niter = 77;
    int fail_query_niter = 55;
    alignas(16) int work_buf[64] = {};
    g_device_info = &info_buf;
    g_device_work = work_buf;
    g_device_niter = guard_page;
    g_fail_query_niter = &fail_query_niter;
    int* niter = &host_niter;
    if (std::strcmp(mode, "device_niter") == 0) niter = static_cast<int*>(guard_page);
    if (std::strcmp(mode, "null_niter") == 0) niter = nullptr;
    if (std::strcmp(mode, "fail_query") == 0) niter = &fail_query_niter;
    const ComplexQrPolicy policy{StubCheck, StubEmpty, StubWorkspace, StubExecCheck,
                                 StubValidate, StubExecute, 10, 13, "aclsolverCCgels"};
    const ComplexQrCall call{ComplexQrOperation::LeastSquares, 2, 2, 0, 1, 0, 0, 2, 2, 2,
                             nullptr, nullptr, nullptr, nullptr};
    const aclsolverStatus_t status = ComplexQrRun(policy, &g_handle, call, work_buf, sizeof(work_buf),
                                                  &info_buf, niter);
    const int reported = (std::strcmp(mode, "fail_query") == 0) ? fail_query_niter : host_niter;
    std::printf("RESULT %d %d %d %d %d %d\n", int(status), g_info_calls, g_last_info,
                g_validates, g_executes, reported);
    munmap(guard_page, 4096);
    return 0;
}
"""


@pytest.fixture(scope="module")
def ccgels_binary(tmp_path_factory):
    """Compile complex_qr_host.cpp onto a minimal ACL stub with PROT_NONE guard."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for ccgels niter guard tests")
    stubs = tmp_path_factory.mktemp("ccgels_niter_guard")
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(ACL_STUB)
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n')
    out = stubs / "ccgels_niter_guard"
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


def test_device_niter_rejected_before_host_dereference(ccgels_binary):
    """Device 指针作为 niter 时返回 INVALID_VALUE、写 -12 且不在 Host 解引用。"""
    run = _run_mode(ccgels_binary, "device_niter")
    expected = ["RESULT", "3", "1", "-12", "0", "0", "77"]
    assert run.stdout.split() == expected, run.stdout + run.stderr


def test_null_niter_rejected_with_arg_12(ccgels_binary):
    """空 niter 仍按参数 12 拒绝并回写 -12。"""
    run = _run_mode(ccgels_binary, "null_niter")
    expected = ["RESULT", "3", "1", "-12", "0", "0", "77"]
    assert run.stdout.split() == expected, run.stdout + run.stderr


def test_host_niter_zeroed_and_dispatched(ccgels_binary):
    """合法 Host niter 先清零再进入校验与执行分发。"""
    run = _run_mode(ccgels_binary, "host")
    expected = ["RESULT", "0", "0", "-99", "1", "1", "0"]
    assert run.stdout.split() == expected, run.stdout + run.stderr


def test_host_niter_fail_open_when_attr_query_fails(ccgels_binary):
    """属性查询返回非 ACL_SUCCESS 时按 Host 放行并正常清零分发。"""
    run = _run_mode(ccgels_binary, "fail_query")
    expected = ["RESULT", "0", "0", "-99", "1", "1", "0"]
    assert run.stdout.split() == expected, run.stdout + run.stderr
