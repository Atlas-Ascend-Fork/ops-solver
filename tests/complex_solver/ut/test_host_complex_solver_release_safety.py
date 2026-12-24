# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cover pinned host buffer lifetime when metadata copy or sync fails."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HOST_HDR = ROOT / "src/utils/complex_solver_host.h"

STUBS = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <new>
#include <vector>
using aclError = int;
using aclrtStream = void*;
using aclsolverStatus_t = int;
struct aclFloatComplex { float real; float imag; };
struct ComplexSolverShape { int m; int n; int lda; int ldc; int batch; };
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_RT_FAILURE = 107003;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 2;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0;
constexpr int ACLSOLVER_STATUS_SUCCESS = 0;
constexpr int ACLSOLVER_STATUS_ALLOC_FAILED = 2;
constexpr int ACLSOLVER_STATUS_INVALID_VALUE = 3;
constexpr int ACLSOLVER_STATUS_EXECUTION_FAILED = 5;
constexpr int ACLSOLVER_STATUS_INTERNAL_ERROR = 6;
struct aclMemLocation { int type; unsigned long long id; };
struct aclrtPtrAttributes { aclMemLocation location; };
#define OP_LOGE(op, fmt, ...) \
    std::fprintf(stderr, "[ERROR] %s: " fmt "\n", op, ##__VA_ARGS__)
inline int g_allocs = 0;
inline int g_frees = 0;
inline int g_inFlight = 0;
inline int g_freedWhileInFlight = 0;
inline int g_failCopyAt = 0;
inline int g_copyCalls = 0;
inline int g_syncCalls = 0;
inline bool g_syncFail = false;
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtMallocHost(void** p, size_t bytes) {
    ++g_allocs;
    *p = std::calloc(1, bytes ? bytes : 1);
    return *p ? ACL_SUCCESS : 1;
}
inline aclError aclrtFreeHost(void* p) {
    if (!p) {
        return ACL_SUCCESS;
    }
    ++g_frees;
    if (g_inFlight > 0) {
        ++g_freedWhileInFlight;
    }
    std::free(p);
    return ACL_SUCCESS;
}
inline aclError aclrtMemcpyAsync(void*, size_t, const void*, size_t, int,
                                 aclrtStream) {
    ++g_copyCalls;
    if (g_failCopyAt == g_copyCalls) {
        return ACL_ERROR_RT_FAILURE;
    }
    ++g_inFlight;
    return ACL_SUCCESS;
}
inline aclError aclrtSynchronizeStream(aclrtStream) {
    ++g_syncCalls;
    if (g_syncFail) {
        return ACL_ERROR_RT_FAILURE;
    }
    g_inFlight = 0;
    return ACL_SUCCESS;
}
inline aclError aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* attr) {
    attr->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attr->location.id = 0;
    return ACL_SUCCESS;
}
inline aclError aclrtGetDevice(int* dev) { *dev = 0; return ACL_SUCCESS; }
inline aclError aclrtMemGetAddressRange(void*, void** base, size_t* size) {
    *base = reinterpret_cast<void*>(0x10000);
    *size = 0x100000;
    return ACL_SUCCESS;
}
namespace ComplexSolver {
"""

DRIVER = r"""
int main(int argc, char** argv) {
    if (argc != 4) {
        return 2;
    }
    const char* path = argv[1];
    g_failCopyAt = std::atoi(argv[2]);
    g_syncFail = std::atoi(argv[3]) != 0;
    int streamToken = 0;
    aclrtStream stream = &streamToken;
    aclsolverStatus_t status = -1;
    if (std::strcmp(path, "getri") == 0) {
        int pivots = 0, info = 0;
        status = ComplexSolver::CompleteGetri(
            &pivots, &info, 1, stream, "aclsolverCgetri");
    } else {
        void* devA = reinterpret_cast<void*>(0x20000);
        void* devC = reinterpret_cast<void*>(0x40000);
        ComplexSolverShape shape{2, 2, 2, 2, 1};
        int bad = 0;
        status = ComplexSolver::ValidateMatrices(
            devA, devC, shape, 2, 4, bad, stream, "aclsolverCgetriBatched");
    }
    const int retained = g_allocs - g_frees;
    std::cout << "RESULT " << status << " " << g_frees << " " << retained << " "
              << g_freedWhileInFlight << " " << g_syncCalls << std::endl;
    return 0;
}
"""


def complete_function(text, prefix):
    start = text.index(prefix)
    opening = text.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


def complete_struct(text, prefix):
    start = text.index(prefix)
    end = text.index("};", start) + 2
    return text[start:end]


def build_tu():
    text = HOST_HDR.read_text(encoding="utf-8")
    body = "\n\n".join(
        [
            complete_function(text, "inline aclsolverStatus_t DevicePointer("),
            complete_function(text, "inline aclsolverStatus_t LaunchStatus("),
            complete_function(text, "inline aclsolverStatus_t CompleteGetri("),
            complete_function(text, "inline bool Overlap("),
            complete_struct(text, "struct ExtraView"),
            complete_function(text, "inline aclsolverStatus_t CheckExtraViewOverlaps("),
            complete_struct(text, "struct MatrixRange"),
            complete_function(text, "inline int CheckRanges("),
            complete_function(text, "inline aclsolverStatus_t ReadPointerArrays("),
            complete_function(text, "inline aclsolverStatus_t MatrixAllocation("),
            complete_function(text, "inline int CheckSortedMatrices("),
            complete_function(text, "inline aclsolverStatus_t CheckMatrixMetadata("),
            complete_function(text, "inline aclsolverStatus_t ValidateMatrices("),
        ]
    )
    return "\n\n".join([STUBS, body, "}  // namespace ComplexSolver", DRIVER])


@pytest.fixture(scope="module")
def host_binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for complex solver release safety test")
    directory = tmp_path_factory.mktemp("complex_release_safety")
    cpp = directory / "release_safety.cpp"
    cpp.write_text(build_tu(), encoding="utf-8")
    binary = directory / "release_safety"
    compiled = subprocess.run(
        [compiler, "-std=c++17", str(cpp), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    return binary


@pytest.mark.parametrize(
    "path,fail_copy,fail_sync,expected_frees,expected_syncs",
    [
        ("getri", 0, 1, 0, 1),
        ("getri", 1, 1, 1, 0),
        ("validate", 0, 1, 0, 1),
        ("validate", 1, 1, 1, 0),
        ("validate", 2, 0, 1, 1),
        ("validate", 2, 1, 0, 1),
    ],
)
def test_pinned_buffer_release_after_copy_or_sync_failure(
    host_binary, path, fail_copy, fail_sync, expected_frees, expected_syncs
):
    run = subprocess.run(
        [str(host_binary), path, str(fail_copy), str(fail_sync)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split() == [
        "RESULT",
        "5",
        str(expected_frees),
        str(1 - expected_frees),
        "0",
        str(expected_syncs),
    ]
