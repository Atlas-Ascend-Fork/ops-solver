# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：Cholesky::AcquireScratch 的空流守卫必须先于零工作区早退。"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "utils" / "aclsolver_scratch.cpp"

# 只依赖标准库的最小桩：类型、句柄、ACL 运行时与 aclsolverGetStream 均按真实签名提供。
PREAMBLE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using aclrtStream = void*;
using aclsolverFloatComplex = float;
enum aclsolverStatus_t {
    ACLSOLVER_STATUS_SUCCESS = 0,
    ACLSOLVER_STATUS_INVALID_VALUE = 3,
    ACLSOLVER_STATUS_ALLOC_FAILED = 2,
    ACLSOLVER_STATUS_EXECUTION_FAILED = 5,
};
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
struct _aclsolver_handle {
    struct Scratch {
        void* ptr;
        size_t bytes;
        aclrtStream stream;
    };
    std::vector<Scratch> choleskyScratch;
};
using aclsolverHandle_t = _aclsolver_handle*;
using ScratchList = std::vector<_aclsolver_handle::Scratch>;
static int g_allocations = 0;
static int g_frees = 0;
static bool g_syncFailure = false;
static aclrtStream g_bound = nullptr;
static int aclrtMalloc(void** pointer, size_t size, int) {
    ++g_allocations;
    *pointer = std::malloc(size);
    return *pointer ? ACL_SUCCESS : 1;
}
static int aclrtFree(void* pointer) {
    ++g_frees;
    std::free(pointer);
    return ACL_SUCCESS;
}
static int aclrtSynchronizeStream(aclrtStream) {
    if (g_syncFailure) return 1;
    return ACL_SUCCESS;
}
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream) {
    *stream = g_bound;
    return ACLSOLVER_STATUS_SUCCESS;
}
namespace Cholesky {
aclsolverStatus_t ReportError(aclsolverStatus_t status, const char* message) {
    std::printf("ERROR %s\n", message);
    return status;
}
// 真实实现在同一源文件的匿名命名空间里；这里只保留「分配并入表」的最小行为。
aclsolverStatus_t AllocateScratch(ScratchList& scratch, aclrtStream stream,
                                  size_t capacity, aclsolverFloatComplex** work) {
    void* ptr = nullptr;
    if (aclrtMalloc(&ptr, capacity, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return ReportError(ACLSOLVER_STATUS_ALLOC_FAILED,
                           "Cholesky scratch allocation failed");
    }
    scratch.push_back({ptr, capacity, stream});
    *work = static_cast<aclsolverFloatComplex*>(ptr);
    return ACLSOLVER_STATUS_SUCCESS;
}
}

namespace Cholesky {
"""

DRIVER = r"""
}
// argv[1]=是否绑定流（0/1），argv[2]=第一次请求的字节数，argv[3]=第二次请求的字节数。
// argv[1]=streams：第二次请求发生在句柄改绑到另一条流之后；growth / growth-nosync：同一条流上扩容，
// 后者令扩容前的流同步失败。这三种模式输出：first second 分配次数 释放次数 第二次是否复用了首块。
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    int token = 0, other = 0;
    const bool streams = std::strcmp(argv[1], "streams") == 0;
    const bool growth = std::strcmp(argv[1], "growth") == 0;
    const bool growthNoSync = std::strcmp(argv[1], "growth-nosync") == 0;
    if (streams || growth || growthNoSync) {
        g_bound = &token;
        _aclsolver_handle handle;
        aclrtStream stream = nullptr;
        aclsolverFloatComplex* work = nullptr;
        auto first = Cholesky::AcquireScratch(&handle, &stream, std::atoi(argv[2]), &work);
        auto* firstBlock = work;
        if (streams) g_bound = &other;
        g_syncFailure = growthNoSync;
        stream = nullptr;
        auto second = Cholesky::AcquireScratch(&handle, &stream, std::atoi(argv[3]), &work);
        int reused = 0;
        if (work != nullptr && work == firstBlock) reused = 1;
        std::printf("RESULT %d %d %d %d %d\n", first, second, g_allocations, g_frees, reused);
        return 0;
    }
    g_bound = std::atoi(argv[1]) ? &token : nullptr;
    _aclsolver_handle handle;
    aclrtStream stream = nullptr;
    aclsolverFloatComplex* work = nullptr;
    auto first = Cholesky::AcquireScratch(&handle, &stream, std::atoi(argv[2]), &work);
    int allocationsAfterFirst = g_allocations;
    int workAfterFirst = work != nullptr ? 1 : 0;
    auto second = Cholesky::AcquireScratch(&handle, &stream, std::atoi(argv[3]), &work);
    int workAfterSecond = work != nullptr ? 1 : 0;
    std::printf("RESULT %d %d %d %d %d %d\n", first, allocationsAfterFirst,
                workAfterFirst, second, g_allocations, workAfterSecond);
    return 0;
}
"""


def extract_acquire_scratch():
    """Return the AcquireScratch text taken verbatim from the production source."""
    text = SOURCE.read_text(encoding="utf-8")
    start = text.index("aclsolverStatus_t AcquireScratch(")
    end = text.index("\n}\n", start) + len("\n}\n")
    return text[start:end]


def run_case(binary, bound, first_bytes, second_bytes):
    """Run one driver case and return the six integers of its RESULT line."""
    completed = subprocess.run(
        [str(binary), str(bound), str(first_bytes), str(second_bytes)],
        capture_output=True,
        text=True,
        check=True,
    )
    # ReportError 的诊断行与结果行共用 stdout，只解析 RESULT 行
    result_line = ""
    for line in completed.stdout.splitlines():
        if line.startswith("RESULT"):
            result_line = line
    assert result_line, completed.stdout + completed.stderr
    fields = result_line.split()
    return [int(value) for value in fields[1:]]


@pytest.fixture(scope="module")
def scratch_binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted AcquireScratch")
    directory = tmp_path_factory.mktemp("cholesky_scratch")
    source = directory / "scratch.cpp"
    source.write_text(PREAMBLE + extract_acquire_scratch() + DRIVER, encoding="utf-8")
    binary = directory / "scratch"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    return binary


def test_unbound_handle_is_rejected_before_zero_workspace_early_return(scratch_binary):
    # 零工作区形状（aclsolverCpotrfBatched 在 n<=32 时 bytes 为 0）同样必须拒绝未绑定流的 handle
    status, allocations, work, _, _, _ = run_case(scratch_binary, 0, 0, 0)
    assert status == 3, "unbound-stream handle must get ACLSOLVER_STATUS_INVALID_VALUE"
    rejected = (allocations, work) == (0, 0)
    assert rejected, "rejected call must not allocate or publish scratch"


def test_unbound_handle_is_rejected_for_nonzero_workspace(scratch_binary):
    status, allocations, work, second, _, _ = run_case(scratch_binary, 0, 64, 64)
    assert (status, second) == (3, 3)
    assert (allocations, work) == (0, 0)


def test_bound_handle_zero_workspace_succeeds_without_allocation(scratch_binary):
    status, allocations, work, second, _, work2 = run_case(scratch_binary, 1, 0, 0)
    assert (status, second) == (0, 0)
    assert (allocations, work, work2) == (0, 0, 0)


def test_bound_handle_nonzero_workspace_allocates_and_reuses(scratch_binary):
    # 首次 64 字节触发一次分配；同流再次请求 32 字节复用已有块，不产生第二次分配
    status, allocations, work, second, allocations2, work2 = run_case(
        scratch_binary, 1, 64, 32
    )
    assert (status, second) == (0, 0)
    assert (allocations, work) == (1, 1)
    assert (allocations2, work2) == (1, 1)


def test_scratch_block_is_not_shared_between_streams(scratch_binary):
    # 块按流归属：句柄改绑后，另一条流上的请求不得复用仍可能在途的现有块
    assert run_case(scratch_binary, "streams", 64, 32) == [0, 0, 2, 0, 0]


def test_growth_synchronizes_then_frees_the_replaced_block(scratch_binary):
    # issue #323：同流扩容后旧块必须释放，否则随每次变长请求按流累积驻留设备内存
    assert run_case(scratch_binary, "growth", 64, 128)[:4] == [0, 0, 2, 1]


def test_growth_sync_failure_keeps_the_old_block(scratch_binary):
    # 同步失败不能证明旧块上的在途任务已停止：按执行失败上报，旧块保留并交由句柄销毁回收
    status, second, allocations, frees, work = run_case(
        scratch_binary, "growth-nosync", 64, 128
    )
    assert (status, second) == (0, 5)
    assert (allocations, frees, work) == (1, 0, 0)


# ---- 复数 LU 族入口的设备缓冲区两两重叠校验（aclsolverCgetrf / aclsolverCgetri）----
# 落点说明：登记新测试所需的 tests/host/README.md 与 .pre-commit-config.yaml 正被在审 PR 改动，用例暂挂本文件末尾，之后
# 迁到独立文件并登记 hook。三个桩头指向同一份桩（指针均按 Device 内存应答、区间 1 MiB）；被测 Host 源码经 -include 先于
# 从 stdin 读入的驱动进入翻译单元；handle 直接充当流令牌（非空即已绑定流），FillInfo 同步写回 info，计算 kernel 只计数。
LU_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
using aclError = int; using aclrtStream = void*;
struct aclrtPtrAttributes { struct { int type; int id; } location; };
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEM_LOCATION_TYPE_DEVICE = 0;
static aclrtPtrAttributes g_attr = {{ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
static int aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* attr) { *attr = g_attr; return ACL_SUCCESS; }
static int aclrtGetDevice(int* id) { *id = 0; return ACL_SUCCESS; }
static int aclrtMemGetAddressRange(void* p, void** b, size_t* n) { *b = p; *n = 1 << 20; return ACL_SUCCESS; }
static const char* aclrtGetSocName() { return "Ascend950PR"; }
static int aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
static int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
static int aclrtMemcpyAsync(void* dst, size_t, const void* src, size_t count, int, aclrtStream) {
    std::memcpy(dst, src, count);
    return ACL_SUCCESS;
}
static int aclrtMallocHost(void** pointer, size_t size) { *pointer = std::malloc(size); return *pointer == nullptr; }
static int aclrtFreeHost(void* pointer) { std::free(pointer); return ACL_SUCCESS; }
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
    static PlatformAscendCManager instance; return &instance; } unsigned GetCoreNumAiv() { return 48; } }; }
"""
# 每个场景输出一行：RESULT <场景> <status> <info> <FillInfo 次数> <计算 kernel 次数>。
LU_DRIVER = r"""static aclFloatComplex g_device[1 << 17];
static int g_fills = 0, g_kernels = 0;
void ComplexSolverFillInfo(int* info, int, int value, uint32_t, void*) { ++g_fills; *info = value; }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(ComplexSolverGetrf, (ComplexSolverShape, void*, void*, int*, int*, uint32_t, void*))
STUB(ComplexSolverGetri, (ComplexSolverShape, const void*, const int*, const void*, int*, bool, uint32_t, void*))
STUB(ComplexSolverCopyInverse, (int, int, const void*, void*, const int*, uint32_t, void*))
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream) {
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    for (int mode = 0; mode < 4; ++mode) {
        g_fills = g_kernels = 0;
        int handle = 0;
        auto *a = g_device, *work = a + 13824;  // cgetrf(800, 16)：A 占 [0, 102400)，Workspace 占 270336 字节
        auto *pivots = reinterpret_cast<int*>(a + 98304), *devInfo = pivots + 16;
        if (mode == 0) work = a + 32;  // 场景 0：Workspace 落入 A 区间
        if (mode == 1) devInfo = reinterpret_cast<int*>(a + 32);  // 场景 1：devInfo 落入 A 区间
        if (mode == 2) pivots = reinterpret_cast<int*>(a + 32);  // 场景 2：devIpiv / pivots 落入 A 区间
        *devInfo = -99;  // info 哨兵：Host 未回写时应保持不变
#ifdef SCENARIO_cgetrf
        auto status = aclsolverCgetrf(&handle, 800, 16, a, 800, work, pivots, devInfo);
#else
        auto status = aclsolverCgetri(&handle, 8, a, 8, pivots, work, 64, devInfo);
#endif
        std::printf("RESULT %d %d %d %d %d\n", mode, int(status), *devInfo, g_fills, g_kernels);
    }
}
"""


def run_lu_driver(tmp_path_factory, entry, driver):
    """Compile src/<entry>/<entry>_host.cpp against LU_STUB with the given driver, then run the binary."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("complex_lu_" + entry)
    for name in ["acl", "tiling/platform"]:
        (stubs / name).mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(LU_STUB)
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n')
    out = stubs / entry  # 被测源码固定为 src/<entry>/<entry>_host.cpp
    cmd = [compiler, "-std=c++17", "-x", "c++", "-DSCENARIO_" + entry, "-o", str(out)]
    cmd += ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(ROOT / "src" / entry / f"{entry}_host.cpp"), "-"]
    subprocess.run(cmd, input=driver, text=True, check=True)
    return subprocess.run([str(out)], capture_output=True, text=True, check=True)


@pytest.fixture(scope="module", params=["cgetrf", "cgetri"])
def complex_lu_overlap(request, tmp_path_factory):
    """Compile one complex LU Host source against the stub, then map every scenario to its RESULT fields."""
    run = run_lu_driver(tmp_path_factory, request.param, LU_DRIVER)
    rows = [line.split() for line in run.stdout.splitlines() if line[:6] == "RESULT"]
    results = {int(row[1]): [int(value) for value in row[2:]] for row in rows}
    assert len(results) == 4, run.stdout + run.stderr
    return results, dict(enumerate(LU_EXPECTED.get(request.param)))


# 场景 → (status, info, FillInfo 次数, 计算 kernel 次数)。0：A 与 Workspace 重叠；1：A 与 devInfo 重叠，info 保持哨兵；
# 2：A 与 devIpiv / pivots 重叠，info 为其归参序号（cgetrf 6 / cgetri 4；#370 的原始缺陷即视图表漏掉 pivots）；
# 3：四缓冲区互不重叠的正向对照（cgetri 的 info 由计算 kernel 回写，桩不模拟，Host 侧不触碰故保持哨兵）。
LU_EXPECTED = {
    "cgetrf": [[3, -5, 1, 0], [3, -99, 0, 0], [3, -6, 1, 0], [0, 0, 1, 1]],
    "cgetri": [[3, -5, 1, 0], [3, -99, 0, 0], [3, -4, 1, 0], [0, -99, 0, 2]],
}


@pytest.mark.parametrize("mode", range(4))
def test_complex_lu_overlap_guard(complex_lu_overlap, mode):
    # 场景 0/1/2：A 与 Workspace / devInfo / pivots 重叠，守卫返回 INVALID_VALUE 且不下发计算 kernel；与 devInfo 重叠时
    # 区间不可信、不回写 info，其余按归参序号回写。场景 3 为正向对照，守卫误伤时正常调用会被拒或不下发 kernel。
    results, expected = complex_lu_overlap
    assert results.get(mode) == expected.get(mode)


# ---- 复数批量求逆入口的入参守卫与跨缓冲重叠校验（aclsolverCgetriBatched / aclsolverCmatinvBatched，#371 / #329）----
# !916 只守护了单矩阵入口；这里经 run_lu_driver 用同一份桩编译两个 batched 翻译单元，每个场景输出一行 RESULT。
BATCHED_DRIVER = r"""static aclFloatComplex g_block[1 << 15];
static int g_fills = 0, g_kernels = 0, g_hostInfo[2] = {-99, -99};
void ComplexSolverFillInfo(int* info, int count, int value, uint32_t, void*) {
    for (++g_fills; count > 0; --count) *info++ = value;
}
void ComplexSolverGetri(ComplexSolverShape, const void*, const int*, const void*, int*, bool, uint32_t, void*) { ++g_kernels; }
void ComplexSolverMatinv(ComplexSolverShape, const void*, const void*, int*, uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = h; return ACLSOLVER_STATUS_SUCCESS; }
int main() {
    for (int mode = 0; mode < 11; ++mode) {
        g_fills = g_kernels = 0;
        g_attr.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        auto* base = reinterpret_cast<char*>(g_block);  // A[0] [0,128) A[1] [128,256)，C[0] [1024,1152) C[1] [1152,1280)
        const aclFloatComplex* a[2] = {reinterpret_cast<aclFloatComplex*>(base), reinterpret_cast<aclFloatComplex*>(base + 128)};
        aclFloatComplex* c[2] = {reinterpret_cast<aclFloatComplex*>(base + 1024), reinterpret_cast<aclFloatComplex*>(base + 1152)};
        auto* pivots = reinterpret_cast<int*>(base + 4096);  // PivotArray [4096,4128)
        int* info = reinterpret_cast<int*>(base + 8192);
        int handle = 0, n = 4, lda = 4, batch = 2;  // handle 非空即已绑定流；n=4、batch=2（单个矩阵 128 字节）
        if (mode == 1) pivots = reinterpret_cast<int*>(base + 144);  // 场景 1：PivotArray 落入 A[1]
        if (mode == 2) info = reinterpret_cast<int*>(base + 1032);  // 场景 2：info 落入 C[0]
        if (mode == 4) lda = 3;  // 场景 4：lda < n
        if (mode == 7 || mode == 8) { a[0] = a[1] = nullptr; c[0] = c[1] = nullptr; }
        if (mode == 7) batch = 0;  // 场景 7：batch=0
        if (mode == 8) { n = 0; pivots = nullptr; }  // 场景 8：n=0
        if (mode == 9) batch = -1;  // 场景 9：batch<0
        if (mode == 10) c[0] = reinterpret_cast<aclFloatComplex*>(base);  // 场景 10：C[0] 落入 A[0]
#ifdef SCENARIO_cgetri_batched
        if (mode == 3) info = reinterpret_cast<int*>(base + 4112);  // 场景 3：info 落入 PivotArray
        if (mode == 5) batch = ComplexSolver::MAX_BATCH + 1;  // 场景 5：batch 超上限
#else
        if (mode == 3) info = reinterpret_cast<int*>(base + 8);  // 场景 3：info 落入 A[0]
        if (mode == 5) batch = ComplexSolver::MAX_BATCH_MATINV + 1;
#endif
        if (mode == 6) { g_attr.location.type = 1; info = g_hostInfo; }  // 场景 6：info 为 Host 指针
        info[0] = info[1] = -99;  // 哨兵在重定向之后写入：Host 未回写时应保持不变
#ifdef SCENARIO_cgetri_batched
        auto status = aclsolverCgetriBatched(&handle, n, a, lda, pivots, c, 4, info, batch);
#else
        auto status = aclsolverCmatinvBatched(&handle, n, a, lda, c, 4, info, batch);
#endif
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), info[0], info[1], g_fills, g_kernels);
    }
}
"""


@pytest.fixture(scope="module", params=["cgetri_batched", "cmatinv_batched"])
def complex_batched_inverse(request, tmp_path_factory):
    """Compile one complex batched inverse Host source against LU_STUB, then map every scenario to its RESULT fields."""
    run = run_lu_driver(tmp_path_factory, request.param, BATCHED_DRIVER)
    rows = [line.split() for line in run.stdout.splitlines() if line[:6] == "RESULT"]
    results = {int(row[1]): " ".join(row[2:]) for row in rows}
    assert len(results) == 11, run.stdout + run.stderr
    return results, dict(enumerate(BATCHED_EXPECTED.get(request.param).split("|")))


# 场景 → 期望的 RESULT 字段（status info[0] info[1] FillInfo 次数 计算 kernel 次数）。0：正向对照（info 由 kernel
# 回写，桩不模拟；cmatinv_batched 的场景 1 同）；重叠时区间含 info（2 / 3）不回写，否则按归参序号整批回写（1：-4；
# 10：输出矩阵落入输入矩阵：-5 / -4）；4：lda<n 回写 -3；5：batch 超上限（1000000 / 10000000）、9：batch<0，只回写
# info[0]（-8 / -7）；6：info 为 Host 指针，不下发；7：batch=0 直接成功、不触碰任何指针；8：n=0，info 全量回写 0。
BATCHED_EXPECTED = {
    "cgetri_batched": "0 -99 -99 0 1|3 -4 -4 1 0|3 -99 -99 0 0|3 -99 -99 0 0|3 -3 -3 1 0|3 -8 -99 1 0|"
    "3 -99 -99 0 0|0 -99 -99 0 0|0 0 0 1 0|3 -8 -99 1 0|3 -5 -5 1 0",
    "cmatinv_batched": "0 -99 -99 0 1|0 -99 -99 0 1|3 -99 -99 0 0|3 -99 -99 0 0|3 -3 -3 1 0|3 -7 -99 1 0|"
    "3 -99 -99 0 0|0 -99 -99 0 0|0 0 0 1 0|3 -7 -99 1 0|3 -4 -4 1 0",
}


@pytest.mark.parametrize("mode", range(11))
def test_complex_batched_inverse_guards(complex_batched_inverse, mode):
    # 重叠视图按归参序号回写 info，归参为 info 自身时不回写；形状 / 上限 / Device 校验失败时不下发计算 kernel。
    results, expected = complex_batched_inverse
    assert results.get(mode) == expected.get(mode)


# ---- 复数 Cholesky 批量入口（src/{cpotrf_batched,cpotrs_batched}/arch35/*.cpp）的入参守卫 ----
# 两个 Host 翻译单元与 src/utils/aclsolver_scratch.cpp（ReportError / AcquireScratch，含空流守卫）用 -include 整体编译到
# 精简 ACL 桩上：FactorArg / SolveArg / DeviceSpan / LaunchStatus 为真实实现；设备侧的 Finish 与 Factor / Solve 为计数桩
# （Finish 对空 info 拒绝、否则预写 info[0] = -argument）。RESULT 各列：场景 / status / info[0] / 预写 / kernel / 分配。
CPLX_ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
using V = void*; using CV = const void*; using aclError = int; using aclrtStream = V; using aclrtEvent = V;
using aclrtContext = V; constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_HOST_TO_DEVICE = 0;
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
struct aclrtPtrAttributes { struct { int type; long long id; } location; }; OK(aclrtFreeHost, (V p), std::free(p))
int g_info[4]; static int g_unbound = 0, g_allocs = 0; static size_t g_span = 1 << 20;
inline int aclrtPointerGetAttributes(CV p, aclrtPtrAttributes* a) {
    *a = aclrtPtrAttributes{{ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
    return ACL_SUCCESS; }
OK(aclrtMemGetAddressRange, (V p, V* b, size_t* n), *b = p, *n = g_span) OK(aclrtGetDevice, (int* id), *id = 0)
OK(aclrtPeekAtLastError, (int)) inline const char* aclrtGetSocName() { return "Ascend950PR"; }
OK(aclrtMemcpy, (V, size_t, CV, size_t, int)) OK(aclrtMallocHost, (V* p, size_t n), *p = std::malloc(n))
OK(aclrtMemcpyAsync, (V, size_t, CV, size_t, int, aclrtStream)) OK(aclrtSynchronizeStream, (aclrtStream))
OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30) OK(aclrtFree, (V p), std::free(p))
inline int aclrtMalloc(void** p, size_t size, int) { ++g_allocs; *p = std::malloc(size); return *p == nullptr; }
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
    static PlatformAscendCManager instance; return &instance; } unsigned GetCoreNumAiv() { return 48; } }; }
"""
CPLX_DRIVER = r"""using C = aclsolverFloatComplex; static C g_a[1 << 17], g_b[1 << 12];
static C *g_list[2] = {g_a, g_a + 40960}, *g_blist[2] = {g_b, g_b + 1024};
static int g_writes = 0, g_kernels = 0;
namespace Cholesky {
aclsolverStatus_t Finish(aclsolverHandle_t, int* info, int argument) {
    if (!info) return ACLSOLVER_STATUS_INVALID_VALUE;
    *info = -argument; ++g_writes;
    return argument ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS; }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(Factor, (aclrtStream, bool, int, C*, C**, int, int*, int, C*))
STUB(Solve, (aclrtStream, bool, int, int, const C*, const C* const*, int, C*, C**, int, int, C*))
bool UseBufferedSolve(int, int, int) { return false; }
}  // namespace Cholesky
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = g_unbound ? nullptr : h;
    return ACLSOLVER_STATUS_SUCCESS; }
int main() { for (int mode = 0; mode < 19; ++mode) {
    g_writes = g_kernels = g_allocs = g_unbound = 0; g_info[0] = -99; g_span = 1 << 20;
    _aclsolver_handle st; aclsolverHandle_t handle = &st; aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER;
    int n = 200, nrhs = 1, batch = 2; int* info = g_info; C** list = g_list; C** blist = g_blist;
    if (mode == 1) n = 4097; if (mode == 16) { n = 0; nrhs = 2; } int lda = n > 0 ? n : 1, ldb = lda;
    if (mode == 0) uplo = aclsolverFillMode_t(2); if (mode == 2) list = nullptr; if (mode == 3) lda = 1;
    if (mode == 4 || mode == 12) info = nullptr; if (mode == 5 || mode == 13) batch = -1; if (mode == 7) g_span = 4;
    if (mode == 6 || mode == 14) { batch = 1000001; g_span = 1 << 24; } if (mode == 8) { batch = 0; list = nullptr; }
    if (mode == 11) nrhs = 2; if (mode == 17) { batch = 0; list = nullptr; nrhs = 2; }
    if (mode == 10 || mode == 18) g_unbound = 1;
    aclsolverStatus_t status = ACLSOLVER_STATUS_INTERNAL_ERROR;
    if (mode < 11) status = aclsolverCpotrfBatched(handle, uplo, n, list, lda, info, batch);
    else status = aclsolverCpotrsBatched(handle, uplo, n, nrhs, list, lda, blist, ldb, info, batch);
    std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), g_info[0], g_writes, g_kernels, g_allocs);
} }
"""


@pytest.fixture(scope="module")
def complex_cholesky_batched_binary(tmp_path_factory):
    """Compile the complex Cholesky batched Host TUs onto a stub and map scenarios to RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("g++ required")
    stubs = tmp_path_factory.mktemp("complex_cholesky_batched")
    for folder in ["acl", "tiling/platform"]:
        (stubs / folder).mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(CPLX_ACL_STUB)
    (stubs / "tiling/platform/platform_ascendc.h").write_text('#include "acl/acl.h"\n')
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(stubs / "entries")]
    cmd += ["-Wl,--unresolved-symbols=ignore-all", "-I" + str(stubs)]
    cmd += ["-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    for unit in ["utils/aclsolver_scratch", "cpotrf_batched/arch35/cpotrf_batched"]:
        cmd += ["-include", str(ROOT / "src" / (unit + ".cpp"))]
    cmd += ["-include", str(ROOT / "src/cpotrs_batched/arch35/cpotrs_batched.cpp")]
    subprocess.run(cmd + ["-"], input=CPLX_DRIVER, text=True, check=True)
    run = subprocess.run(
        [str(stubs / "entries")], capture_output=True, text=True, check=True
    )
    rows = [line.split() for line in run.stdout.splitlines() if line[0] == "R"]
    assert len(rows) == 19, run.stdout + run.stderr
    return {int(row[1]): " ".join(row[2:]) for row in rows}


# 场景 → 期望的 RESULT 字段（哨兵 -99 = 未回写）。0~10：CpotrfBatched 的 uplo 非法 / n 超上限 / 数组缺失 / lda 下界 /
# info 缺失 / 负 batch / batch 超上限 / info 容量按 batch 计 / batch=0 允许空数组 / 正向对照 / 未绑定流；11~18：
# CpotrsBatched 的 nrhs≠1 / info 缺失 / 负 batch / batch 超上限 / 正向对照 / n=0 时 nrhs 不受限 / batch=0 / 未绑定流。
CPLX_BATCHED_EXPECTED = (
    "3 -1 1 0 0|3 -2 1 0 0|3 -3 1 0 0|3 -4 1 0 0|3 -99 0 0 0|3 -6 1 0 0|3 -6 1 0 0|3 -99 0 0 0|0 0 1 0 0|0 0 1 1 1|"
    "3 0 1 0 0|3 -3 1 0 0|3 -99 0 0 0|3 -9 1 0 0|3 -9 1 0 0|0 0 1 1 1|0 0 1 0 0|0 0 1 0 0|3 0 1 0 0"
)


@pytest.mark.parametrize("mode", range(19))
def test_complex_cholesky_batched_entry_guards(complex_cholesky_batched_binary, mode):
    expected = dict(enumerate(CPLX_BATCHED_EXPECTED.split("|")))
    assert complex_cholesky_batched_binary.get(mode) == expected.get(mode)
