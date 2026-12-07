# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""device_factor 的 devInfo 哨兵：算子不写 info 时不得凭新分配内存判过（#782）。"""

import ctypes as ct
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg.lapack import cgeqrf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test" / "common" / "complex_qr"))

import numerical_checks as nc  # noqa: E402


class FakeCtypes:
    """替换 numerical_checks 的 ctypes：byref 直接传 c_int 本体，假库可回填。"""

    c_int = ct.c_int

    @staticmethod
    def byref(value):
        return value


class Memory:
    """假设备内存：alloc 返回清零内存（新分配的设备内存常为 0）。"""

    def __init__(self):
        self.slots = []

    def alloc(self, nbytes):
        self.slots.append(np.zeros(max(int(nbytes), 32), dtype=np.uint8))
        return len(self.slots) - 1

    def upload(self, array):
        order = "F" if array.flags.f_contiguous else "C"
        raw = np.frombuffer(array.tobytes(order=order), dtype=np.uint8).copy()
        self.slots.append(raw)
        return len(self.slots) - 1

    def download(self, ptr, shape, dtype=np.complex64):
        count = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return (
            self.slots[ptr][:count]
            .view(dtype)
            .reshape(shape, order="F")
            .copy(order="F")
        )

    def write(self, ptr, array):
        raw = np.frombuffer(array.tobytes(order="F"), dtype=np.uint8)
        self.slots[ptr][: raw.size] = raw


class FakeDevice:
    """LAPACK 驱动的 Cgeqrf 假设备：写回 A/tau，writes_info=False 时不写 devInfo。"""

    def __init__(self, writes_info):
        self.handle = ct.c_void_p(1)
        self.writes_info = writes_info
        self.memory = Memory()
        symbols = {
            "aclsolverCgeqrf_bufferSize": self.buffer_size,
            "aclsolverCgeqrf": self.factor,
        }
        # runtime/numerical_checks 以 getattr(lib, ACL 符号名) 取函数
        self.lib = SimpleNamespace(**symbols)

    @staticmethod
    def buffer_size(h, m, n, da, ld, length):
        length.value = 64
        return 0

    def alloc(self, nbytes):
        return self.memory.alloc(nbytes)

    def upload(self, array):
        return self.memory.upload(array)

    def download(self, ptr, shape, dtype=np.complex64):
        return self.memory.download(ptr, shape, dtype)

    def factor(self, h, m, n, da, ld, dt, work, lwork, info):
        full = self.download(da, (ld, n))
        qr, tau, _, _ = cgeqrf(full[:m].copy(order="F"))
        full[:m] = qr.astype(np.complex64)
        self.memory.write(da, full)
        self.memory.write(dt, tau.astype(np.complex64))
        if self.writes_info:
            self.memory.write(info, np.array([0], np.int32))
        return 0


@pytest.mark.parametrize("m,n", [(3, 3), (5, 2), (2, 5)])
def test_device_factor_rejects_unwritten_devinfo(monkeypatch, m, n):
    monkeypatch.setattr(nc, "ct", FakeCtypes)
    device = FakeDevice(writes_info=False)
    original = np.eye(m, n, dtype=np.complex64) * 2
    with pytest.raises(AssertionError, match="devInfo"):
        nc.device_factor(device, original, m + 2)


@pytest.mark.parametrize("m,n", [(3, 3), (5, 2), (2, 5)])
def test_device_factor_accepts_written_zero_devinfo(monkeypatch, m, n):
    monkeypatch.setattr(nc, "ct", FakeCtypes)
    device = FakeDevice(writes_info=True)
    original = np.eye(m, n, dtype=np.complex64) * 2
    _, _, qr, tau = nc.device_factor(device, original, m + 2)
    assert qr.shape == (m, n) and tau.shape == (min(m, n),)


# ---- ComplexQrRun 数据缓冲区的设备归属校验------------------------------------------
# 公共运行时 complex_qr_host.cpp 与 ccgels_host.cpp 取真实源码在 Host 编译（含真实 DeviceSpan）；
# cgeqrf/cungqr/cunmqr 的 TU 依赖 CCE 工具链，按各入口签名镜像 policy 后走同一个 ComplexQrRun。
RUNTIME_ACL_STUB = r"""#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
using aclError = int;
using aclrtStream = void *;
using aclrtContext = void *;
using aclrtEvent = void *;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_DEVICE_TO_DEVICE = 2;
constexpr int ACL_RT_THREAD_LEVEL = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEM_LOCATION_TYPE_HOST = 1;
struct aclrtPtrAttributes { struct { int type; int id; } location; };
inline std::map<void *, size_t> deviceRange;  // aclrtMalloc 得到的 "Device" 内存；其余指针一律按 Host 内存对待
inline int aclrtMalloc(void **p, size_t n, int) { *p = std::malloc(n); deviceRange[*p] = n; return ACL_SUCCESS; }
inline int aclrtMemcpy(void *d, size_t, const void *s, size_t n, int) { std::memcpy(d, s, n); return ACL_SUCCESS; }
inline int aclrtMemcpyAsync(void *d, size_t, const void *s, size_t n, int, aclrtStream) { std::memcpy(d, s, n); return ACL_SUCCESS; }
inline int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline int aclrtGetDevice(int *d) { *d = 0; return ACL_SUCCESS; }
inline int aclrtPointerGetAttributes(const void *p, aclrtPtrAttributes *a)
{
    a->location.type = ACL_MEM_LOCATION_TYPE_HOST;
    if (deviceRange.count(const_cast<void *>(p))) a->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    a->location.id = 0;
    return ACL_SUCCESS;
}
inline int aclrtMemGetAddressRange(void *p, void **base, size_t *n) { *base = p; *n = deviceRange[p]; return ACL_SUCCESS; }
inline const char *aclrtGetSocName() { return "Ascend950PR"; }
inline int aclrtMallocHost(void **p, size_t n) { *p = std::malloc(n); return ACL_SUCCESS; }
inline int aclrtFreeHost(void *p) { std::free(p); return ACL_SUCCESS; }
"""
RUNTIME_PLATFORM_STUB = r"""#pragma once
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager *GetInstance() { static PlatformAscendCManager instance; return &instance; }
    unsigned GetCoreNumAic() { return 24; }
    unsigned GetCoreNumAiv() { return 48; }
};
}"""
RUNTIME_DRIVER = r"""#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "acl/acl.h"
#include "src/ccgels/arch35/ccgels_internal.h"
#include "src/ccgels/arch35/ccgels_host.cpp"                 // 真实 CCgels policy
#include "src/utils/complex_qr/arch35/complex_qr_host.cpp"   // 真实共享运行时 ComplexQrRun

inline int launches = 0;
// kernel 入口桩：只计数，不做设备侧计算
void ComplexQrInfo(int *info, int value, void *) { if (info) *info = value; }
void CcgelsValidate(const float *, const float *, const float *, int *info, ComplexQrShape, void *) { ++launches; *info = 0; }
void ComplexQrCopyMatrix(const float *, float *, uint32_t, uint32_t, uint64_t, uint64_t, bool, void *) { ++launches; }
void ComplexQrFactor(float *, float *, float *, ComplexQrShape, void *) { ++launches; }
void ComplexQrApply(float *, float *, float *, float *, ComplexQrShape, void *) { ++launches; }
void LaunchSolveKernel(uint32_t, void *, const float *, const float *, float *, int *info, ComplexQrShape)
{
    ++launches;
    *info = 0;
}
bool ComplexQrBlockWorkspace(uint32_t, uint32_t, uint64_t &elements) { elements = 0; return true; }
bool ComplexQrFactorWorkspace(const ComplexQrCall &, uint64_t &scratch) { scratch = 1 << 16; return true; }
uint32_t ComplexQrBlocks(uint32_t) { return 8; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream *stream)
{
    *stream = (void *)1;
    return ACLSOLVER_STATUS_SUCCESS;
}
// 镜像 policy：参数序号（workspace/info）与 cgeqrf/cungqr/cunmqr 的真实 POLICY 一致，形状校验与执行用桩
namespace
{
int NoCheck(const ComplexQrCall &) { return 0; }
bool NeverEmpty(const ComplexQrCall &) { return false; }
bool OneBlock(const ComplexQrCall &, size_t &bytes) { bytes = 1024; return true; }
int NoExecutionCheck(const ComplexQrCall &, int *, bool) { return 0; }
void NoValidate(const float *, const float *, const float *, int *info, ComplexQrShape, void *) { ++launches; *info = 0; }
void CountExecute(float *, float *, float *, float *, float *, int *, ComplexQrShape, void *) { ++launches; }
const ComplexQrPolicy POLICIES[] = {
    {NoCheck, NeverEmpty, OneBlock, NoExecutionCheck, NoValidate, CountExecute, 6, 8, "aclsolverCgeqrf"},
    {NoCheck, NeverEmpty, OneBlock, NoExecutionCheck, NoValidate, CountExecute, 7, 9, "aclsolverCungqr"},
    {NoCheck, NeverEmpty, OneBlock, NoExecutionCheck, NoValidate, CountExecute, 11, 13, "aclsolverCunmqr"}};
}  // namespace

// argv[1]：0/1/2 = Factor/Generate/Apply（镜像 policy），3 = 真实入口 aclsolverCCgels
// argv[2]：放到 Host 的缓冲区下标（0 A、1 tau/B、2 C/X、3 workspace），-1 表示全部在 Device
// argv[3]：z = 把在用缓冲 A 的 leading dimension 置 0（列数非 0），其余取值不影响
int main(int argc, char **argv)
{
    const int operation = std::atoi(argv[1]), onHost = std::atoi(argv[2]);
    const bool zeroLead = argc > 3 && argv[3][0] == 'z';
    void *buffer[5] = {};  // 0-3 为数据缓冲区，4 为 devInfo
    for (int i = 0; i < 5; ++i) aclrtMalloc(&buffer[i], 1 << 20, 0);
    if (onHost >= 0) buffer[onHost] = std::calloc(size_t(1) << 20, 1);  // 普通 Host 内存
    aclsolverHandle_t handle = (aclsolverHandle_t)&operation;
    int *info = static_cast<int *>(buffer[4]), niter = -1;
    aclsolverStatus_t status = ACLSOLVER_STATUS_INTERNAL_ERROR;
    if (operation < 3)
    {
        // 按三个真实入口的实参形状构造（cgeqrf/cungqr/cunmqr 的 _host.cpp）：未用缓冲的 leading dimension
        // 为 0、指针为 nullptr（cgeqrf/cungqr 的 B、X 与 cunmqr 的 X），足迹计算不得对其做除法
        ComplexQrCall call = {ComplexQrOperation(operation), 64, 32, 32, 0, 0, 0, 64, 0, 0,
                              (const aclsolverFloatComplex *)buffer[0], (const aclsolverFloatComplex *)buffer[1],
                              nullptr, nullptr};
        if (operation == 2)
        {
            call.ldb = 32;  // cunmqr 的 ldc
            call.b = (const aclsolverFloatComplex *)buffer[2];
        }
        if (zeroLead) call.lda = 0;  // 列数非 0 的缓冲 leading dimension 为 0
        status = ComplexQrRun(POLICIES[operation], handle, call, buffer[3], 1024, info);
    }
    else
    {
        status = aclsolverCCgels(handle, 64, 32, 4, (aclsolverFloatComplex *)buffer[0], 64,
                                 (aclsolverFloatComplex *)buffer[1], 64, (aclsolverFloatComplex *)buffer[2], 32,
                                 buffer[3], size_t(1) << 20, &niter, info);
    }
    std::printf("RESULT %d %d %d\n", int(status), launches, *info);
    return 0;
}
"""
INVALID_VALUE = 3
# (操作, 放到 Host 的缓冲区) -> 应回写的 -参数序号；None 表示该操作不使用此缓冲，照常下发
SPAN_EXPECTED = [[3, 5, None, 6], [4, 6, None, 7], [6, 8, 9, 11], [4, 6, 8, 10]]


@pytest.fixture(scope="module")
def complex_qr_runtime(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for the Host stub build")
    directory = tmp_path_factory.mktemp("complex_qr_runtime")
    stubs = directory / "stubs"
    for folder in [stubs / "acl", stubs / "tiling/platform"]:
        folder.mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(RUNTIME_ACL_STUB)
    (stubs / "acl/acl_rt.h").write_text('#include "acl.h"\n')
    (stubs / "tiling/platform/platform_ascendc.h").write_text(RUNTIME_PLATFORM_STUB)
    unit = directory / "driver.cpp"
    unit.write_text(RUNTIME_DRIVER)
    binary = directory / "driver"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(stubs),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT),
            str(unit),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def run_runtime(binary, operation, on_host, zero_lead=False):
    """返回驱动打印的 (status, launches, info)；zero_lead 把在用缓冲 A 的 leading dimension 置 0。"""
    completed = subprocess.run(
        [str(binary), str(operation), str(on_host), "z" if zero_lead else "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return tuple(map(int, completed.stdout.split("RESULT ")[1].split()))


@pytest.mark.parametrize("operation, expected", list(enumerate(SPAN_EXPECTED)))
def test_host_data_buffer_is_rejected_before_launch(
    complex_qr_runtime, operation, expected
):
    for on_host, argument in enumerate(expected):
        status, launches, info = run_runtime(complex_qr_runtime, operation, on_host)
        if argument is None:  # 该操作不使用此缓冲：Host 内存也不会被 kernel 访存
            assert status == 0 and launches > 0
        else:
            assert (status, launches, info) == (INVALID_VALUE, 0, -argument)


@pytest.mark.parametrize("operation", range(4))
def test_device_data_buffers_still_launch(complex_qr_runtime, operation):
    """对照：守卫不得拒绝普通的 Device 缓冲。"""
    status, launches, info = run_runtime(complex_qr_runtime, operation, -1)
    assert status == 0 and launches > 0 and info == 0


@pytest.mark.parametrize("operation", range(3))
def test_real_entry_shapes_with_zero_unused_leads(complex_qr_runtime, operation):
    """真实入口把未用缓冲的 leading dimension 传 0：足迹计算不得整数除零（x86 主机 SIGFPE），合法调用照常下发。"""
    status, launches, info = run_runtime(complex_qr_runtime, operation, -1)
    assert (status, info) == (0, 0) and launches > 0


# A 在三个镜像入口里的参数序号（cgeqrf / cungqr / cunmqr）
@pytest.mark.parametrize("operation, argument", [(0, 3), (1, 4), (2, 6)])
def test_zero_leading_dimension_of_used_buffer_is_rejected(
    complex_qr_runtime, operation, argument
):
    """列数非 0 的缓冲 leading dimension 传 0：足迹按 SIZE_MAX 饱和后被拒绝并回写 -参数序号，不做整数除法。"""
    status, launches, info = run_runtime(complex_qr_runtime, operation, -1, True)
    assert (status, launches, info) == (INVALID_VALUE, 0, -argument)
