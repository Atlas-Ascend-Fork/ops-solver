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

ROOT = Path(__file__).resolve().parents[3]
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
static bool g_freeFailure = false;
static aclrtStream g_bound = nullptr;
static int aclrtMalloc(void** pointer, size_t size, int) {
    ++g_allocations;
    *pointer = std::malloc(size);
    return *pointer ? ACL_SUCCESS : 1;
}
static int aclrtFree(void* pointer) {
    if (g_freeFailure) return 1;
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
    const bool growthFreeFail = std::strcmp(argv[1], "growth-freefail") == 0;
    if (streams || growth || growthNoSync || growthFreeFail) {
        g_bound = &token;
        _aclsolver_handle handle;
        aclrtStream stream = nullptr;
        aclsolverFloatComplex* work = nullptr;
        auto first = Cholesky::AcquireScratch(&handle, &stream, std::atoi(argv[2]), &work);
        auto* firstBlock = work;
        if (streams) g_bound = &other;
        g_syncFailure = growthNoSync;
        g_freeFailure = growthFreeFail;
        stream = nullptr;
        auto second = Cholesky::AcquireScratch(&handle, &stream, std::atoi(argv[3]), &work);
        int reused = 0;
        if (work != nullptr && work == firstBlock) reused = 1;
        if (growthFreeFail && (work != nullptr || handle.choleskyScratch.size() != 1)) {
            return 3;
        }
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
    """Return ReleaseScratchForGrowth and AcquireScratch verbatim from source."""
    text = SOURCE.read_text(encoding="utf-8")
    start = text.index("aclsolverStatus_t ReleaseScratchForGrowth(")
    anchor = text.index("aclsolverStatus_t AcquireScratch(")
    end = text.index("\n}\n", anchor) + len("\n}\n")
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


def test_growth_free_failure_keeps_the_old_block(scratch_binary):
    """Retain old scratch entry and abort growth when aclrtFree returns failure."""
    status, second, allocations, frees, work = run_case(
        scratch_binary, "growth-freefail", 64, 128
    )
    assert (status, second) == (0, 5)
    assert (allocations, frees, work) == (1, 0, 0)
