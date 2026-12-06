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


@pytest.fixture(scope="module", params=["cgetrf", "cgetri"])
def complex_lu_overlap(request, tmp_path_factory):
    """Compile one complex LU Host source against the stub, then map every scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("complex_lu_overlap")
    for name in ["acl", "tiling/platform"]:
        (stubs / name).mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(LU_STUB)
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n')
    entry = request.param  # 被测源码固定为 src/<entry>/<entry>_host.cpp
    out = stubs / entry
    cmd = [compiler, "-std=c++17", "-x", "c++", "-DSCENARIO_" + entry, "-o", str(out)]
    cmd += ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(ROOT / "src" / entry / f"{entry}_host.cpp"), "-"]
    subprocess.run(cmd, input=LU_DRIVER, text=True, check=True)
    run = subprocess.run([str(out)], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines() if line[:6] == "RESULT"]
    results = {int(row[1]): [int(value) for value in row[2:]] for row in rows}
    assert len(results) == 4, run.stdout + run.stderr
    return results, dict(enumerate(LU_EXPECTED.get(entry)))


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
