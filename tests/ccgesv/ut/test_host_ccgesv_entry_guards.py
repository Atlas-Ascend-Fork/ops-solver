# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host guards of the CCgesv entry: argument rejection and the refinement orchestration.

The real Host translation unit is compiled against the shared ACL stub. Device launchers are
replaced by counters, so the refinement loop, its early exits and the negative dinfo indexes are
verified without a device.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

# Declared before the translation unit. The shared stub answers every pointer query with one global
# location; this override reports "Device" only for addresses inside g_device_block, so a Host
# scalar output and Device data buffers can be told apart. aclrtMemcpy is the synchronous readback.
PRELUDE = r"""#include "acl/acl.h"
#include <cstdint>
#include <cstring>
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
static const char* g_device_block = nullptr;
static size_t g_device_bytes = 0;
static int ccgesv_attributes(const void* pointer, aclrtPtrAttributes* attributes) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    const auto begin = reinterpret_cast<uintptr_t>(g_device_block);
    const bool device = address >= begin && address < begin + g_device_bytes;
    attributes->location.type = device ? ACL_MEM_LOCATION_TYPE_DEVICE : 1;
    attributes->location.id = 0;
    return ACL_SUCCESS;
}
#define aclrtPointerGetAttributes ccgesv_attributes
static int aclrtMemcpy(void* destination, size_t capacity, const void* source, size_t count, int) {
    if (count > capacity || (count && (!destination || !source))) return 1;
    std::memcpy(destination, source, count);
    return ACL_SUCCESS;
}
"""

# Device launchers become counters. Finalize replays the convergence script of the scenario.
DRIVER = r"""#include <cstdio>
static int g_getrf = 0, g_copies = 0, g_unbound = 0;
namespace Ccgesv {
int g_script = 0, g_assess = 0, g_info = 0, g_nonfinite = 0;
int g_lowers = 0, g_uppers = 0, g_residuals = 0, g_accumulates = 0;
int Flag() {
    ++g_assess;
    if (g_script == 0) return g_assess == 1 ? CONTINUE : CONVERGED;
    if (g_script == 1) return CONVERGED;
    if (g_script == 2) return CONTINUE;
    return NONFINITE;
}
void Validate(const float*, const float*, int* info, Matrix, uint32_t, uint64_t, void*) { *info = g_nonfinite ? 3 : 0; }
void LowerSolve(const float*, uint64_t, const int*, const float*, uint64_t, float*, const int*, uint32_t, uint32_t, void*) { ++g_lowers; }
void UpperSolve(const float*, uint64_t, const float*, float*, uint64_t, int*, uint32_t, uint32_t, void*) { ++g_uppers; }
void Accumulate(float*, uint64_t, const float*, uint32_t, uint32_t, void*) { ++g_accumulates; }
void Residual(const float*, uint64_t, const float*, uint64_t, const float*, uint64_t, float*, uint32_t, uint32_t, void*) { ++g_residuals; }
void RowNorms(const float*, uint64_t, uint32_t, uint32_t, float*, uint32_t, void*) {}
void CopyMatrix(const float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, void*) { ++g_copies; }
void LuFactorize(float*, uint64_t, int*, int* info, uint32_t, void*) { ++g_getrf; *info = g_info; }
void SetInfo(int* info, int value, void*) { *info = value; }
void Finalize(const float*, const int* info, int* status, float, uint32_t, void*) { status[0] = Flag(); status[1] = *info; }
}
void ComplexSolverFillInfo(int* info, int, int value, uint32_t, void*) { *info = value; }
void ComplexQrInfo(int* info, int value, void*) { *info = value; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream) {
    *stream = handle;
    if (handle == &g_unbound) *stream = nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}
static float g_block[1 << 16];
static int* const g_pivots = reinterpret_cast<int*>(g_block + 64);   // [64, 80)
static int* const g_dinfo = reinterpret_cast<int*>(g_block + 80);   // dinfo lives on the Device
static float* const g_work = g_block + 256;                          // workspace [256, 65536)
static void Reset() {
    Ccgesv::g_assess = Ccgesv::g_info = Ccgesv::g_nonfinite = 0;
    Ccgesv::g_lowers = Ccgesv::g_uppers = Ccgesv::g_residuals = Ccgesv::g_accumulates = 0;
    g_getrf = g_copies = g_launch_error = 0;
    *g_dinfo = -99;
}
static void Print(int mode, aclsolverStatus_t status, int infoValue, int niter) {
    std::printf("RESULT %d %d %d %d %d %d %d %d %d %d\n", mode, int(status), infoValue, niter, g_getrf, g_copies,
                Ccgesv::g_lowers, Ccgesv::g_uppers, Ccgesv::g_residuals, Ccgesv::g_accumulates);
}
int main() {
    g_device_block = reinterpret_cast<const char*>(g_block);
    g_device_bytes = sizeof(g_block);
    for (int mode = 0; mode < 23; ++mode) {
        Reset();
        // Script 0 converges on the second assessment, 1 at once, 2 never and 3 with a non-finite residual.
        Ccgesv::g_script = mode == 0 || mode == 19 ? 0 : mode == 3 ? 2 : mode == 4 ? 3 : 1;
        aclsolverHandle_t handle = &g_getrf;
        int niter = -99;
        int n = 4, nrhs = 1, lda = 4;
        size_t bytes = 0;
        // The workspace is queried for the same shape as the call, so a large right-hand-side count is set first.
        if (mode == 19) { n = 1; nrhs = 129; lda = 1; }        // the right-hand-side count has no upper bound
        if (aclsolverDnCCgesv_bufferSize(handle, n, nrhs, nullptr, lda, nullptr, nullptr, lda, nullptr, lda, nullptr,
                                       &bytes) != 0)
            return 2;
        if (mode == 2 || mode == 17) Ccgesv::g_info = 5;        // a zero pivot reported by dinfo
        if (mode == 5 || mode == 20 || mode == 21) bytes -= 32; // short workspace
        if (mode == 7) *g_dinfo = -99;                          // null dinfo: the sentinel must survive
        if (mode == 8) n = -1;
        if (mode == 9) lda = 3;
        if (mode == 10) { n = 0; nrhs = 0; lda = 1; }           // empty problem
        if (mode == 11) Ccgesv::g_nonfinite = 1;                // non-finite A
        if (mode == 12) handle = &g_unbound;                    // no bound stream
        if (mode == 13) handle = nullptr;
        if (mode == 18) n = -2147483647 - 1;                    // the most negative order
        if (mode == 14) g_launch_error = 96;                    // the first kernel cannot be enqueued
        int* niterOut = &niter;
        if (mode == 16) niterOut = nullptr;                     // null niter
        if (mode == 15) niterOut = g_dinfo;                     // niter points into Device memory
        void* work = mode == 6 || mode == 10 ? nullptr : g_work;
        if (mode == 10) bytes = 0;
        // For the default shape (n = 4, lda = 4), A occupies [0, 128) bytes (16 complex values), B [64, 96)
        // and X [128, 160). A and B overlap; the entry allows that. Mode 19 places B and X apart instead.
        auto* matrix = reinterpret_cast<aclsolverFloatComplex*>(g_block);
        // 129 right-hand sides need room: place B and X clear of the workspace view inside the block.
        auto* bPtr = mode == 19 ? matrix + 3000 : matrix + 8;
        auto* xPtr = mode == 22 ? nullptr : (mode == 19 ? matrix + 4000 : matrix + 16);
        int* infoOut = mode == 7 ? nullptr : g_dinfo;
        if (mode == 20 || mode == 22) infoOut = reinterpret_cast<int*>(matrix);
        if (mode == 21) infoOut = reinterpret_cast<int*>(static_cast<char*>(work) + bytes);
        if (infoOut) *infoOut = -99;
        const auto status = aclsolverDnCCgesv(handle, n, nrhs, matrix, lda, g_pivots, bPtr, lda, xPtr, lda, work,
                                           bytes, niterOut, infoOut);
        Print(mode, status, infoOut ? *infoOut : *g_dinfo, niter);
    }
    size_t bytes = 0;
    aclsolverHandle_t handle = &g_getrf;
    const int a0 = aclsolverDnCCgesv_bufferSize(handle, 4, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr, &bytes);
    const int a1 = aclsolverDnCCgesv_bufferSize(handle, -1, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr, &bytes);
    const int a2 = aclsolverDnCCgesv_bufferSize(handle, 4, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr, nullptr);
    const int a3 = aclsolverDnCCgesv_bufferSize(nullptr, 4, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr, &bytes);
    const int a4 = aclsolverDnCCgesv_bufferSize(&g_unbound, 4, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr, &bytes);
    // The order has no upper bound: a large order is accepted by the query.
    const int a5 = aclsolverDnCCgesv_bufferSize(handle, 1048576, 0, nullptr, 1048576, nullptr, nullptr, 1048576, nullptr,
                                              1048576, nullptr, &bytes);
    std::printf("QUERY %d %d %d %d %d %d %zu\n", a0, a1, a2, a3, a4, a5, bytes);
    return 0;
}
"""

SUCCESS, INVALID, HANDLE, EXECUTION = 0, 3, 9, 5
# A failed solve (niter < 0) is reported through this status.
IRS_OUT_OF_RANGE = 14

# mode: (status, dinfo, niter, LuFactorize, CopyMatrix, LowerSolve, UpperSolve, Residual, Accumulate)
EXPECTED = {
    0: (SUCCESS, 0, 2, 1, 1, 2, 2, 2, 1),  # continue once, then converge
    1: (SUCCESS, 0, 1, 1, 1, 1, 1, 1, 0),  # converged by the first assessment
    2: (IRS_OUT_OF_RANGE, 5, -3, 1, 1, 1, 1, 1, 0),  # singular: no refinement
    3: (
        IRS_OUT_OF_RANGE,
        0,
        -50,
        1,
        2,
        50,
        50,
        50,
        49,
    ),  # exhausted: dA receives the factorization
    4: (
        IRS_OUT_OF_RANGE,
        0,
        -5,
        1,
        2,
        1,
        1,
        1,
        0,
    ),  # non-finite residual: dA receives the factorization
    5: (INVALID, -11, -99, 0, 0, 0, 0, 0, 0),  # short workspace
    6: (INVALID, -10, -99, 0, 0, 0, 0, 0, 0),  # null workspace
    7: (INVALID, -99, -99, 0, 0, 0, 0, 0, 0),  # null dinfo: nothing is written
    8: (INVALID, -1, -99, 0, 0, 0, 0, 0, 0),  # negative order
    9: (INVALID, -4, -99, 0, 0, 0, 0, 0, 0),  # lda below n
    10: (SUCCESS, 0, 0, 0, 0, 0, 0, 0, 0),  # empty problem
    11: (
        INVALID,
        3,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ),  # non-finite A; niter was reset before the input scan
    12: (INVALID, -99, -99, 0, 0, 0, 0, 0, 0),  # no bound stream
    13: (HANDLE, -99, -99, 0, 0, 0, 0, 0, 0),  # null handle
    14: (
        EXECUTION,
        None,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ),  # the first kernel cannot be enqueued; dinfo is unspecified
    15: (INVALID, -12, -99, 0, 0, 0, 0, 0, 0),  # niter points into Device memory
    16: (INVALID, -12, -99, 0, 0, 0, 0, 0, 0),  # null niter
    17: (IRS_OUT_OF_RANGE, 5, -3, 1, 1, 1, 1, 1, 0),  # dinfo wins over a converged flag
    18: (INVALID, -1, -99, 0, 0, 0, 0, 0, 0),  # the most negative order
    19: (
        SUCCESS,
        0,
        2,
        1,
        1,
        2,
        2,
        2,
        1,
    ),  # a large right-hand-side count solves like the baseline
    20: (INVALID, -99, -99, 0, 0, 0, 0, 0, 0),  # short workspace + dinfo aliases dA
    21: (INVALID, -99, -99, 0, 0, 0, 0, 0, 0),  # short workspace + dinfo aliases work
    22: (INVALID, -99, -99, 0, 0, 0, 0, 0, 0),  # null dX + dinfo aliases dA
}
QUERY_EXPECTED = (0, 3, 3, 9, 0, 0)


@pytest.fixture(scope="module")
def ccgesv_guards(tmp_path_factory):
    """Compile the CCgesv Host translation unit against the ACL stub and map every scenario to its fields."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("ccgesv_guards")
    for name in ["acl", "tiling/platform"]:
        (stubs / name).mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/utils/lu_acl_stub.h", stubs / "acl/acl.h")
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n', encoding="utf-8")
    prelude = stubs / "prelude.h"
    prelude.write_text(PRELUDE, encoding="utf-8")
    out = stubs / "ccgesv"
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(out)]
    cmd += ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += [
        "-include",
        str(prelude),
        "-include",
        str(ROOT / "src" / "ccgesv" / "arch35" / "ccgesv_host.cpp"),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    run = subprocess.run([str(out)], capture_output=True, text=True, check=True)
    results, query = {}, None
    for line in run.stdout.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "RESULT":
            results[int(fields[1])] = tuple(int(value) for value in fields[2:])
        elif fields[0] == "QUERY":
            query = [int(value) for value in fields[1:]]
    assert len(results) == len(EXPECTED) and query is not None, run.stdout + run.stderr
    return results, query


@pytest.mark.parametrize("mode", sorted(EXPECTED))
def test_ccgesv_entry_scenario(ccgesv_guards, mode):
    # Guards removed: the entry dispatches the factorization or accepts an invalid argument.
    results, _ = ccgesv_guards
    actual, expected = results[mode], EXPECTED[mode]
    # None marks a field the contract leaves unspecified after an execution failure.
    assert all(want is None or want == got for want, got in zip(expected, actual))


def test_ccgesv_query_guards(ccgesv_guards):
    """Valid queries succeed without data buffers or a bound stream; invalid ones are rejected."""
    _, query = ccgesv_guards
    assert query[:6] == list(QUERY_EXPECTED)
    assert query[6] > 0
