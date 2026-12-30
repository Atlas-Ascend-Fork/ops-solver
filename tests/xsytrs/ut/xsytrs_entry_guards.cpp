/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cann_ops_solver.h"
#include "utils/bunch_kaufman/solve_host.h"
#include "xsytrs/kernel/xsytrs_launch.h"

namespace
{
constexpr int WARP_ORDER = 32;
constexpr int WARP_LDA = 33;
constexpr int WARP_LDB = 35;
float warpMatrix[WARP_LDA * WARP_ORDER]{};
float warpRhs[WARP_LDB]{};
int64_t warpPivots[WARP_ORDER]{};

size_t WarpCapacity(const void* ptr)
{
    if (ptr == warpMatrix)
    {
        return sizeof(warpMatrix);
    }
    if (ptr == warpRhs)
    {
        return sizeof(warpRhs);
    }
    return ptr == warpPivots ? sizeof(warpPivots) : 0;
}

void Require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}
}  // namespace

int aclrtMemGetAddressRange(void* ptr, void** base, size_t* capacity)
{
    const auto bytes = WarpCapacity(ptr);
    if (bytes == 0)
    {
        return SmallAddressRange(ptr, base, capacity);
    }
    *base = ptr;
    *capacity = bytes;
    return ACL_SUCCESS;
}

int aclrtPointerGetAttributes(const void* ptr, aclrtPtrAttributes* attr)
{
    if (WarpCapacity(ptr) == 0)
    {
        return SmallPointerAttributes(ptr, attr);
    }
    attr->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attr->location.id = 0;
    return ACL_SUCCESS;
}

extern "C" int CheckInvalidEnum(aclsolverHandle_t, int*, int);

extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream)
{
    if (Mock::failGetStream)
    {
        return ACLSOLVER_STATUS_INTERNAL_ERROR;
    }
    *stream = Mock::stream;
    return ACLSOLVER_STATUS_SUCCESS;
}

void Xsytrs::Launch(void* stream, bool upper, bool complexData, int64_t n, int64_t nrhs, const float* a, int64_t lda,
                    const int64_t* pivots, float* b, int64_t ldb, int* info)
{
    Require(stream == Mock::stream && info == &Mock::info, "wrong launch stream or info");
    if (a == warpMatrix)
    {
        Require(upper && !complexData, "wrong warp triangle or data type");
        Require(n == WARP_ORDER && nrhs == 1, "wrong warp dimensions");
        Require(lda == WARP_LDA && ldb == WARP_LDB, "wrong warp strides");
        Require(pivots == warpPivots && b == warpRhs, "wrong warp buffers");
        Require(UseWarpSolve(n, nrhs), "warp path not selected at the lower boundary");
    }
    else
    {
        Require(!upper && complexData, "unexpected launch triangle or data type");
        Require(n == 2 && nrhs == 2 && lda == 3 && ldb == 4, "unexpected launch dimensions");
        Require(static_cast<const void*>(a) == Mock::matrix && static_cast<void*>(b) == Mock::rhs,
                "wrong launch matrix or right-hand side");
        Require(pivots == Mock::pivots, "wrong launch pivots");
    }
    ++Mock::launches;
}

void Xsytrs::LaunchPack(void* stream, bool upper, bool complexData, int64_t n, const void* a, int64_t lda, void* packed,
                        int64_t first, int64_t count)
{
    Require(stream == Mock::stream && std::this_thread::get_id() == Mock::callerThread, "wrong packing context");
    Require(a == Mock::batchFactors.data() && packed == Mock::pack.buffer.data(), "wrong packing buffers");
    const bool ok = Mock::pack.PackColumns(upper, complexData, n, lda, first, count);
    Require(ok, "invalid packing range, type or capacity");
}

namespace
{
using namespace Mock;
alignas(void*) int tokenHandle;
constexpr auto success = ACLSOLVER_STATUS_SUCCESS;
constexpr auto invalid = ACLSOLVER_STATUS_INVALID_VALUE;
constexpr auto unsupported = ACLSOLVER_STATUS_NOT_SUPPORTED;
constexpr auto failed = ACLSOLVER_STATUS_EXECUTION_FAILED;
constexpr auto c32 = ACLSOLVER_C_32F;
constexpr auto c64 = ACLSOLVER_C_64F;

struct Call
{
    aclsolverHandle_t handle = &tokenHandle;
    aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_LOWER;
    int64_t n = 2, nrhs = 2, lda = 3, ldb = 4;
    aclsolverDataType_t type = c64, typeB = c64;
    const void* a = matrix;
    void* b = rhs;
    const int64_t* ip = pivots;
    double work[14]{};
    void* host = work;
    size_t bytes = sizeof(work);
    int* output = &info;
    int hostInfo = 0;

    aclsolverStatus_t Query(size_t* d, size_t* h) const
    {
        return aclsolverDnXsytrs_bufferSize(handle, uplo, n, nrhs, type, a, lda, ip, typeB, b, ldb, d, h);
    }
    aclsolverStatus_t Run() const
    {
        return aclsolverDnXsytrs(handle, uplo, n, nrhs, type, a, lda, ip, typeB, b, ldb, nullptr, 0, host, bytes,
                                 output);
    }
    void Expect(aclsolverStatus_t status, int result = 99) const
    {
        Require(Run() == status, "unexpected solver status");
        Require(info == result, "wrong solver info");
        Require(launches == 0, "unexpected kernel launch");
    }
};

void Query()
{
    Call f;
    f.a = f.b = stream = nullptr;
    size_t d = 33, h = 44;
    Require(f.Query(&d, nullptr) == invalid, "accepted a missing host size");
    Require(f.Query(nullptr, &h) == invalid, "accepted a missing device size");
    Require(f.Query(&d, &d) == invalid, "accepted aliased workspace outputs");
    Require(f.Query(reinterpret_cast<size_t*>(matrix), &h) == invalid, "accepted a device workspace size pointer");
    f.lda = INT64_MAX;
    Require(f.Query(&d, &h) == invalid, "accepted overflowing matrix span");
    f.lda = 2;
    f.nrhs = INT64_MAX;
    Require(f.Query(&d, &h) == invalid, "accepted overflowing right-hand side span");
    f.nrhs = 2;
    f.typeB = c32;
    Require(f.Query(&d, &h) == unsupported && d == 33 && h == 44, "wrong mixed precision query result");
    f.typeB = c64;
    failAttributesFor = &d;
    Require(f.Query(&d, &h) == success && d == 0 && h == 112, "wrong pivoted complex FP64 workspace");
    f.ip = nullptr;
    Require(f.Query(&d, &h) == success && h == 96, "wrong unpivoted complex FP64 workspace");
    f.type = f.typeB = c32;
    Require(f.Query(&d, &h) == success && d == 0 && h == 0, "wrong complex FP32 workspace");
    f.type = f.typeB = ACLSOLVER_R_64F;
    Require(f.Query(&d, &h) == success && h == 48, "wrong real FP64 workspace");
}

void CheckQueryFailures()
{
    Call f;
    size_t d = 33, h = 44;
    hasContext = false;
    Require(f.Query(&d, &h) == ACLSOLVER_STATUS_NOT_INITIALIZED, "query accepted a missing context");
    hasContext = true;
    soc = nullptr;
    Require(f.Query(&d, &h) == ACLSOLVER_STATUS_ARCH_MISMATCH, "query accepted an unknown architecture");
    soc = "Ascend950DT";
    deviceAddress = f.handle;
    Require(f.Query(&d, &h) == invalid, "query accepted a device handle");
    deviceAddress = &h;
    Require(f.Query(&d, &h) == invalid, "query accepted a device pointer for host bytes");
    deviceAddress = nullptr;
    alignas(size_t) unsigned char output[sizeof(size_t) + 1]{};
    Require(f.Query(&d, reinterpret_cast<size_t*>(output + 1)) == invalid, "query accepted a misaligned output");
    Require(d == 33 && h == 44, "failed query modified the output sizes");
    f.type = f.typeB = ACLSOLVER_R_32F;
    Require(f.Query(&d, &h) == success && d == 0 && h == 0, "wrong real FP32 workspace");
}

// Largest square complex FP64 array that fits in PTRDIFF_MAX bytes.
// The query only inspects dimensions and pivot presence, so no large allocation is needed.
void CheckWorkspaceLimit()
{
    Call f;
    f.a = f.b = nullptr;
    f.nrhs = 1;
    f.n = f.lda = f.ldb = sizeof(void*) == 8 ? 759250124 : 11585;
    size_t d = 33, h = 44;
    if constexpr (sizeof(void*) == 8)
    {
        Require(f.Query(&d, &h) == success, "rejected the largest representable matrix");
        const size_t n = static_cast<size_t>(f.n);
        Require(d == 0 && h == 16 * n * (n + 1) + sizeof(int64_t) * n, "wrong workspace near the address limit");
    }
    else
    {
        // The matrix fits on a 32-bit host, but adding one RHS column overflows.
        Require(f.Query(&d, &h) == invalid, "accepted overflowing host workspace");
        Require(d == 33 && h == 44, "workspace overflow modified the outputs");
    }
    ++f.n;
    f.lda = f.ldb = f.n;
    d = 33;
    h = 44;
    Require(f.Query(&d, &h) == invalid, "accepted oversized matrix");
    Require(d == 33 && h == 44, "matrix overflow modified the outputs");
}

void CheckRealBlockSwap()
{
    Call f;
    f.type = f.typeB = ACLSOLVER_R_64F;
    f.n = f.lda = 3;
    f.nrhs = 1;
    double scratch[15]{};
    f.host = scratch;
    f.bytes = sizeof(scratch);
    pivots[0] = pivots[1] = -3;
    matrix[1] = 2;
    matrix[8] = 4;
    rhs[0] = 6;
    rhs[1] = 8;
    rhs[2] = 12;
    rhs[3] = 71;
    f.Expect(success, 0);
    Require(rhs[0] == 6 && rhs[1] == 2 && rhs[2] == 3, "wrong real two-by-two block solve");
    Require(rhs[3] == 71, "real block solve modified padding");
}

void CheckRealUpper()
{
    Call f;
    f.type = f.typeB = ACLSOLVER_R_64F;
    f.uplo = ACLSOLVER_FILL_MODE_UPPER;
    f.ip = nullptr;
    matrix[0] = 2;
    matrix[3] = 1;
    matrix[4] = 4;
    rhs[0] = 6;
    rhs[1] = 4;
    f.Expect(success, 0);
    Require(rhs[0] == 1 && rhs[1] == 0, "wrong real upper solve");
}

// [0,z';z,0] with two right-hand sides, padded columns and a poisoned
// opposite triangle. Reverse the orientation without changing the system.
void Block(bool upper, double magnitude)
{
    Call f;
    const double sign = 1;
    f.uplo = upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    pivots[0] = pivots[1] = upper ? -1 : -2;
    matrix[upper ? 7 : 3] = upper ? sign * magnitude : magnitude;
    const int opposite = upper ? 2 : 6;
    matrix[opposite] = 75;
    for (int j = 0; j < 2; ++j)
    {
        rhs[j * 8 + 1] = sign * magnitude * (j + 1);
        rhs[j * 8 + 2] = -magnitude;
        rhs[j * 8 + 4] = 51;
    }
    f.Expect(success, 0);
    for (int j = 0; j < 2; ++j)
    {
        Require(std::abs(rhs[j * 8]) < 1e-14 && std::abs(rhs[j * 8 + 1] - 1) < 1e-14, "wrong first solution component");
        Require(std::abs(rhs[j * 8 + 2] - (j + 1)) < 1e-14 && std::abs(rhs[j * 8 + 3]) < 1e-14,
                "wrong second solution component");
        Require(rhs[j * 8 + 4] == 51, "modified right-hand side padding");
    }
    Require(matrix[opposite] == 75, "modified opposite triangle");
}

void Swap(bool block)
{
    Call f;
    f.n = f.lda = 3;
    f.nrhs = 1;
    double workspace[27]{};
    f.host = workspace;
    f.bytes = sizeof(workspace);
    rhs[0] = 6;
    rhs[2] = 8;
    rhs[4] = 12;
    if (block)
    {
        pivots[0] = pivots[1] = -3;
        matrix[2] = 2;
        matrix[16] = 4;
        f.Expect(success, 0);
        Require(rhs[0] == 6 && rhs[2] == 2 && rhs[4] == 3, "wrong block interchange result");
    }
    else
    {
        pivots[0] = 3;
        matrix[0] = 2;
        matrix[8] = 4;
        matrix[16] = 6;
        f.Expect(success, 0);
        Require(rhs[0] == 1 && rhs[2] == 2 && rhs[4] == 6, "wrong scalar interchange result");
    }
}

struct GuardCase
{
    const char* name;
    void (*prepare)(Call&);
    aclsolverStatus_t status;
    int expectedInfo = 99;
};

constexpr GuardCase GUARD_CASES[] = {
    {"null_handle", [](Call& f) { f.handle = nullptr; }, ACLSOLVER_STATUS_HANDLE_IS_NULLPTR},
    {"missing_context", [](Call&) { hasContext = false; }, ACLSOLVER_STATUS_NOT_INITIALIZED},
    {"wrong_soc", [](Call&) { soc = "Ascend910"; }, ACLSOLVER_STATUS_ARCH_MISMATCH},
    {"stream", [](Call&) { stream = nullptr; }, invalid},
    {"get_stream", [](Call&) { failGetStream = true; }, ACLSOLVER_STATUS_INTERNAL_ERROR},
    {"sync", [](Call&) { syncError = 1; }, failed},
    {"sync_invalid",
     [](Call& f)
     {
         syncError = 1;
         f.n = -1;
     },
     failed},
    {"range", [](Call&) { failRangeFor = matrix; }, invalid, -5},
    {"unknown_rhs", [](Call&) { failAttributesFor = rhs; }, invalid, -9},
    {"negative_n", [](Call& f) { f.n = -1; }, invalid, -2},
    {"negative_rhs", [](Call& f) { f.nrhs = -1; }, invalid, -3},
    {"short_lda", [](Call& f) { f.lda = 1; }, invalid, -6},
    {"short_ldb", [](Call& f) { f.ldb = 1; }, invalid, -10},
    {"wrong_type", [](Call& f) { f.typeB = c32; }, unsupported, -8},
    {"missing_a", [](Call& f) { f.a = nullptr; }, invalid, -5},
    {"missing_b", [](Call& f) { f.b = nullptr; }, invalid, -9},
    {"overlap_ab", [](Call& f) { f.b = matrix; }, invalid, -9},
    {"overlap_pivot", [](Call& f) { f.ip = reinterpret_cast<int64_t*>(matrix); }, invalid, -7},
    {"alias_info", [](Call& f) { f.output = reinterpret_cast<int*>(rhs); }, invalid},
    {"host_info", [](Call& f) { f.output = &f.hostInfo; }, invalid},
    {"missing_work", [](Call& f) { f.host = nullptr; }, invalid, -13},
    {"short_work", [](Call& f) { --f.bytes; }, invalid, -14},
    {"device_work", [](Call& f) { f.host = matrix; }, invalid, -13},
    {"misaligned_work", [](Call& f) { f.host = reinterpret_cast<char*>(f.work) + 1; }, invalid, -13},
    {"unknown_host", [](Call& f) { failAttributesFor = f.work; }, success, 0},
    {"copy_a", [](Call& f) { failCopyTo = f.work; }, failed},
    {"copy_b", [](Call& f) { failCopyTo = f.work + (f.type == c64 ? 8 : 4); }, failed},
    {"copy_pivot", [](Call& f) { failCopyTo = f.work + (f.type == c64 ? 12 : 6); }, failed},
    {"write_b", [](Call&) { failCopyTo = rhs; }, failed},
    {"write_info", [](Call&) { failCopyTo = &info; }, failed},
    {"zero_pivot", [](Call&) { pivots[0] = 0; }, success, -7},
    {"invalid_pair", [](Call&) { pivots[0] = -2; }, success, -7},
    {"bad_target", [](Call&) { pivots[1] = 1; }, success, -7},
    {"overflow_pivot", [](Call&) { pivots[1] = INT64_MIN; }, success, -7},
    {"null_info", [](Call& f) { f.output = nullptr; }, invalid},
    {"misaligned_matrix", [](Call& f) { f.a = reinterpret_cast<const char*>(matrix) + 1; }, invalid, -5},
    {"short_factor_span", [](Call& f) { f.lda = 7; }, invalid, -5},
    {"unknown_pivots", [](Call&) { failAttributesFor = pivots; }, invalid, -7},
    {"pivots_in_rhs", [](Call& f) { f.ip = reinterpret_cast<const int64_t*>(rhs); }, invalid, -9},
    {"alias_info_matrix", [](Call& f) { f.output = reinterpret_cast<int*>(matrix); }, invalid},
    {"alias_info_pivots", [](Call& f) { f.output = reinterpret_cast<int*>(pivots); }, invalid},
    {"partial_block", [](Call&) { pivots[1] = -2; }, success, -7},
    {"positive_pivot_overflow", [](Call&) { pivots[0] = 3; }, success, -7},
    {"second_rhs_write", [](Call&) { failCopyTo = rhs + 8; }, failed},
};

void CheckGuard(Call& f, const std::string& scenario)
{
    // Exercise the same failure points in both real and complex FP64 specializations.
    const bool real = scenario.rfind("real_", 0) == 0;
    if (real)
    {
        f.type = f.typeB = ACLSOLVER_R_64F;
    }
    const auto name = real ? scenario.substr(5) : scenario;
    for (const auto& test : GUARD_CASES)
    {
        if (name == test.name)
        {
            test.prepare(f);
            f.Expect(test.status, test.expectedInfo);
            return;
        }
    }
    throw std::runtime_error("unknown guard scenario");
}

void CheckLaunch(Call& f, bool expectFailure)
{
    f.type = f.typeB = c32;
    f.host = nullptr;
    f.bytes = 0;
    launchError = expectFailure;
    Require(f.Run() == (launchError ? failed : success), "unexpected launch status");
    Require(launches == 1, "expected one kernel launch");
}

void CheckPlan(int64_t nrhs, uint32_t cores, uint32_t blocks, uint32_t warps, int64_t n = 1024)
{
    const auto plan = Xsytrs::PlanRhs(n, nrhs, cores);
    Require(plan.blocks == blocks, "wrong number of RHS blocks");
    Require(plan.warps == warps, "wrong number of warps per RHS block");
    if (Xsytrs::UseTiledSolve(n))
    {
        Require(plan.warps <= 1, "tiled solve must not share the cache across warps");
        return;
    }
    Require(n * plan.warps <= Xsytrs::RHS_TILE_ELEMENTS, "RHS columns exceed the UB tile");
}

void CheckWarpChoice(int64_t n, int64_t nrhs, bool expected)
{
    Require(Xsytrs::UseWarpSolve(n, nrhs) == expected, "unexpected warp selection");
}

void CheckTilePlan(int64_t n, int64_t nrhs, uint32_t blocks, uint32_t warps, bool tiled)
{
    CheckWarpChoice(n, nrhs, true);
    Require(Xsytrs::UseTiledSolve(n) == tiled, "unexpected tiled solve selection");
    CheckPlan(nrhs, 72, blocks, warps, n);
}

void CheckWarpEntry(int64_t nrhs)
{
    Call f;
    f.type = f.typeB = ACLSOLVER_R_32F;
    f.uplo = ACLSOLVER_FILL_MODE_UPPER;
    CheckWarpChoice(WARP_ORDER, nrhs, nrhs > 0);
    f.n = WARP_ORDER;
    f.nrhs = nrhs;
    f.lda = WARP_LDA;
    f.ldb = WARP_LDB;
    f.a = warpMatrix;
    f.b = warpRhs;
    f.ip = warpPivots;
    f.host = nullptr;
    f.bytes = 0;
    size_t d = 44, h = 33;
    const auto query = f.Query(&d, &h);
    Require(query == success && h == 0 && d == 0, "unexpected FP32 workspace");
    if (nrhs == 0)
    {
        CheckWarpChoice(f.n, f.nrhs, false);
        f.Expect(success, 0);
        return;
    }
    const auto status = f.Run();
    Require(status == success && launches == 1, "expected one successful FP32 launch");
    Require(info == 99, "host wrote info before the kernel ran");
}

void CheckEmpty(Call& f, bool emptyMatrix)
{
    (emptyMatrix ? f.n : f.nrhs) = 0;
    f.a = f.b = f.host = nullptr;
    size_t d = 44, h = 33;
    Require(f.Query(&d, &h) == success && h == 0 && d == 0, "wrong empty workspace");
    f.Expect(success, 0);
}

void Execute(const std::string& scenario)
{
    Call f;
    matrix[0] = 2;
    matrix[8] = 4;
    if (scenario == "launch" || scenario == "launch_failure")
    {
        CheckLaunch(f, scenario == "launch_failure");
        return;
    }
    if (scenario == "invalid_uplo" || scenario == "invalid_type")
    {
        Require(CheckInvalidEnum(f.handle, &info, scenario == "invalid_uplo"), "wrong invalid enum result");
        return;
    }
    if (scenario == "empty" || scenario == "no_rhs")
    {
        CheckEmpty(f, scenario == "empty");
        return;
    }
    if (scenario == "unpivoted")
    {
        f.ip = nullptr;
        matrix[3] = 1;
        rhs[0] = 2;
        rhs[3] = 6;
        f.Expect(success, 0);
        Require(rhs[0] == 2, "wrong first unpivoted solution component");
        Require(rhs[3] == 1, "wrong second unpivoted solution component");
        return;
    }
    if (scenario == "real")
    {
        f.type = f.typeB = ACLSOLVER_R_64F;
        matrix[4] = 4;
        rhs[0] = 2;
        rhs[1] = 8;
        f.Expect(success, 0);
        Require(rhs[0] == 1 && rhs[1] == 2, "wrong real solution");
        return;
    }
    CheckGuard(f, scenario);
}

struct Scenario
{
    const char* name;
    void (*run)();
};

enum class BatchMode
{
    SOLVE,
    NO_PIVOTS,
    BAD_PIVOT,
    READ_ERROR,
    WRITE_ERROR,
    TAIL_READ_ERROR,
    TAIL_WRITE_ERROR
};

struct BatchCase
{
    aclsolverFillMode_t side;
    int64_t columns;
    int64_t padding;
    BatchMode mode = BatchMode::SOLVE;
    aclsolverDataType_t type = c64;
};

void PrepareBatch(Call& f, const BatchCase& test, int64_t width)
{
    f.nrhs = test.columns;
    f.lda = f.n + test.padding;
    f.ldb = f.n + 2 * test.padding;
    f.type = f.typeB = test.type;
    f.uplo = test.side;
    // A = 2I. Poison the unused triangle and both leading-dimension gaps.
    batchFactors.assign(width * f.lda * f.n, 31.0);
    batchPivots.resize(f.n);
    const bool upper = test.side == ACLSOLVER_FILL_MODE_UPPER;
    for (int64_t j = 0; j < f.n; ++j)
    {
        const auto first = upper ? 0 : j;
        const auto rows = upper ? j + 1 : f.n - j;
        std::fill_n(batchFactors.data() + width * (j * f.lda + first), width * rows, 0.0);
        batchFactors[width * (j * f.lda + j)] = 2.0;
        batchPivots[j] = j + 1;
    }
    if (test.mode == BatchMode::BAD_PIVOT)
    {
        batchPivots.back() = 0;
    }
    batchRhs.assign(width * f.ldb * f.nrhs, -7.0);
    for (int64_t j = 0; j < f.nrhs; ++j)
    {
        for (int64_t i = 0; i < width * f.n; ++i)
        {
            const auto index = j * width * f.ldb + i;
            batchRhs[index] = 2.0 * (index + 1);
        }
    }
    f.a = batchFactors.data();
    f.ip = test.mode == BatchMode::NO_PIVOTS ? nullptr : batchPivots.data();
    f.b = batchRhs.data();
}

int64_t RunBatch(const Call& f, BatchMode mode, int64_t width)
{
    // At n=62 the free half holds 31 complete columns. At n=63 it holds exactly 32.
    const int64_t batch = f.n == 62 ? 31 : 32;
    if (mode == BatchMode::BAD_PIVOT)
    {
        f.Expect(success, -7);
        Require(rhsWrites == 0, "wrote B despite an invalid pivot");
        return 0;
    }
    if (mode == BatchMode::SOLVE || mode == BatchMode::NO_PIVOTS)
    {
        f.Expect(success, 0);
        const size_t transfers = f.ldb == f.n ? (f.nrhs + batch - 1) / batch : f.nrhs;
        Require(rhsReads == transfers && rhsWrites == transfers, "unexpected FP64 RHS transfer count");
        return f.nrhs;
    }
    const bool tail = mode == BatchMode::TAIL_READ_ERROR || mode == BatchMode::TAIL_WRITE_ERROR;
    const bool read = mode == BatchMode::READ_ERROR || mode == BatchMode::TAIL_READ_ERROR;
    const int64_t completed = tail ? batch : 0;
    (read ? failCopyFrom : failCopyTo) = batchRhs.data() + width * f.ldb * completed;
    f.Expect(failed);
    return completed;
}

void CheckPackTrace(int64_t n)
{
    const bool fallback = pack.fault == PackFault::ALLOC;
    Require(pack.allocations == (n >= 32 ? 1 : 0), "incorrect allocation threshold or scratch reuse");
    if (pack.fault == PackFault::SYNC)
    {
        Require(pack.checked && pack.syncs == 2 && pack.copies == 0, "invalid stream cleanup retry");
        Require(pack.releases == 0 && !pack.buffer.empty(), "released busy packing buffer");
        return;
    }
    Require(pack.buffer.empty(), "packing buffer was not released");
    if (n < 32 || fallback)
    {
        Require(pack.directReads == n && pack.launches == 0 && pack.releases == 0, "expected column transfers");
        return;
    }
    Require(pack.releases == 1 && pack.directReads == 0, "wrong release count or redundant column transfers");
    Require(pack.launches > 0 && pack.checked, "packing launch was not checked");
    if (pack.fault == PackFault::SYNC_ONCE)
    {
        Require(pack.synced && pack.syncs == 2 && pack.copies == 0, "invalid cleanup after transient sync error");
        return;
    }
    if (pack.fault == PackFault::LAUNCH)
    {
        Require(pack.copies == 0, "copied data from a failed packing kernel");
        return;
    }
    Require(pack.synced && pack.copies == pack.launches, "missing stream synchronization or packed copy");
    if (pack.fault == PackFault::SECOND_COPY)
    {
        Require(pack.copies == 2, "did not stop at the failing packed transfer");
        return;
    }
    Require(pack.nextColumn == n, "incomplete factor transfer");
    Require(n < 1450 || pack.copies > 1, "failed to split a triangle larger than 16 MiB");
}

void CheckBatch(const BatchCase& test, int64_t order = 256)
{
    Call f;
    f.n = order;
    const int64_t width = test.type == c64 ? 2 : 1;
    PrepareBatch(f, test, width);
    size_t device = 99;
    const auto status = f.Query(&device, &f.bytes);
    Require(status == success && device == 0 && f.bytes > 0, "invalid FP64 batch workspace");
    std::vector<double> work(f.bytes / sizeof(double) + 2, -99.0);
    f.host = work.data() + 1;
    const auto factors = batchFactors;
    const auto indices = batchPivots;
    auto expected = batchRhs;
    int64_t completed = 0;
    if (pack.fault == PackFault::NONE || pack.fault == PackFault::ALLOC)
    {
        completed = RunBatch(f, test.mode, width);
    }
    else
    {
        f.Expect(failed);
        Require(rhsReads == 0 && rhsWrites == 0, "accessed B after a factor transfer failure");
    }
    CheckPackTrace(order);
    for (int64_t j = 0; j < completed; ++j)
    {
        for (int64_t i = 0; i < width * f.n; ++i)
        {
            expected[j * width * f.ldb + i] *= 0.5;
        }
    }
    Require(batchRhs == expected, "wrong FP64 results, padding or partial write on failure");
    Require(batchFactors == factors && batchPivots == indices, "modified FP64 inputs");
    Require(work.front() == -99.0 && work.back() == -99.0, "exceeded the queried host workspace");
}

void CheckPackCase(aclsolverFillMode_t side, int64_t n, PackFault fault)
{
    pack.fault = fault;
    CheckBatch({side, 1, 3}, n);
}

void CheckRealPlan()
{
    using BunchKaufman::HostWorkers;
    Require(HostWorkers(127, 256, 8, false) == 1, "short real matrix selected threads");
    Require(HostWorkers(128, 16, 8, false) == 2, "missed minimum real matrix order");
    Require(HostWorkers(512, 7, 8, false) == 1, "too few real RHS columns selected threads");
    Require(HostWorkers(512, 8, 8, false) == 4, "missed minimum real RHS count");
    Require(HostWorkers(128, 15, 8, false) == 1, "real solve below two-worker threshold");
    Require(HostWorkers(128, 16, 8, false) == 2, "real solve at two-worker threshold");
    Require(HostWorkers(128, 31, 8, false) == 2, "real solve below four-worker threshold");
    Require(HostWorkers(128, 32, 8, false) == 4, "real solve at four-worker threshold");
    Require(HostWorkers(128, 32, 0, false) == 1, "unsafe real fallback worker count");
    Require(HostWorkers(128, 32, 2, false) == 2, "real worker count exceeded CPU count");
    Require(HostWorkers(INT64_MAX, INT64_MAX, 8, false) == 4, "real work estimate overflowed");
}

void CheckHostPlan(const std::string& scenario)
{
    using BunchKaufman::HostWorkers;
    if (scenario == "fp64_plan_rows")
    {
        Require(HostWorkers(127, 128, 8, true) == 1, "parallelized a short matrix");
        Require(HostWorkers(128, 128, 8, true) == 4, "missed minimum parallel order");
    }
    else if (scenario == "fp64_plan_columns")
    {
        Require(HostWorkers(512, 7, 8, true) == 1, "parallelized fewer than eight RHS columns");
        Require(HostWorkers(512, 8, 8, true) == 4, "missed minimum parallel RHS count");
    }
    else if (scenario == "fp64_plan_work")
    {
        Require(HostWorkers(128, 8, 8, true) == 2, "missed the two-worker threshold");
        Require(HostWorkers(128, 15, 8, true) == 2, "too many workers below the four-worker threshold");
        Require(HostWorkers(128, 16, 8, true) == 4, "missed the four-worker threshold");
        Require(HostWorkers(256, 15, 8, true) == 4, "did not scale with the matrix order");
        Require(HostWorkers(256, 16, 8, true) == 4, "missed the work threshold");
        Require(HostWorkers(INT64_MAX, INT64_MAX, 8, true) == 4, "work estimate overflowed");
    }
    else if (scenario == "fp64_plan_cores")
    {
        Require(HostWorkers(256, 32, 0, true) == 1 && HostWorkers(256, 32, 1, true) == 1,
                "unsafe fallback worker count");
        Require(HostWorkers(256, 32, 2, true) == 2 && HostWorkers(256, 32, 72, true) == 4,
                "ignored CPU or worker limit");
    }
    else
    {
        throw std::runtime_error("unknown FP64 case");
    }
}

void CheckHostCase(const std::string& scenario)
{
    constexpr auto lower = ACLSOLVER_FILL_MODE_LOWER;
    constexpr auto upper = ACLSOLVER_FILL_MODE_UPPER;
    constexpr Scenario cases[] = {
        {"fp64_pool_reuse", [] { Require(CheckTeam<BunchKaufman::HostTeam>(4, 32), "worker reuse"); }},
        {"fp64_pool_reduce", [] { Require(CheckTeam<BunchKaufman::HostTeam>(2, 17), "reduced team"); }},
        {"fp64_pool_tail", [] { Require(CheckTeam<BunchKaufman::HostTeam>(1, 1), "serial tail"); }},
        {"fp64_packed_below", [] { CheckBatch({lower, 32, 0}, 62); }},
        {"fp64_packed_exact", [] { CheckBatch({upper, 32, 0}, 63); }},
        {"fp64_full_batch", [] { CheckBatch({lower, 32, 0}); }},
        {"fp64_tail", [] { CheckBatch({upper, 33, 0}); }},
        {"fp64_padded", [] { CheckBatch({lower, 35, 3}); }},
        {"fp64_no_pivots", [] { CheckBatch({upper, 33, 1, BatchMode::NO_PIVOTS}); }},
        {"fp64_bad_pivot", [] { CheckBatch({lower, 33, 0, BatchMode::BAD_PIVOT}); }},
        {"fp64_read", [] { CheckBatch({lower, 33, 0, BatchMode::READ_ERROR}); }},
        {"fp64_write", [] { CheckBatch({upper, 33, 0, BatchMode::WRITE_ERROR}); }},
        {"fp64_tail_read", [] { CheckBatch({lower, 33, 0, BatchMode::TAIL_READ_ERROR}); }},
        {"fp64_tail_write", [] { CheckBatch({upper, 33, 0, BatchMode::TAIL_WRITE_ERROR}); }},
        {"fp64_pack_below", [] { CheckPackCase(lower, 31, PackFault::NONE); }},
        {"fp64_pack_exact", [] { CheckPackCase(upper, 32, PackFault::NONE); }},
        {"fp64_pack_above", [] { CheckPackCase(lower, 33, PackFault::NONE); }},
        {"fp64_pack_alloc", [] { CheckPackCase(upper, 65, PackFault::ALLOC); }},
        {"fp64_pack_launch", [] { CheckPackCase(lower, 64, PackFault::LAUNCH); }},
        {"fp64_pack_retry", [] { CheckPackCase(lower, 64, PackFault::SYNC_ONCE); }},
        {"fp64_pack_sync", [] { CheckPackCase(upper, 64, PackFault::SYNC); }},
        {"fp64_pack_copy", [] { CheckPackCase(lower, 65, PackFault::COPY); }},
        {"fp64_pack_free", [] { CheckPackCase(upper, 65, PackFault::FREE); }},
        {"fp64_pack_split", [] { CheckPackCase(lower, 1450, PackFault::NONE); }},
        {"fp64_pack_split_copy", [] { CheckPackCase(upper, 1450, PackFault::SECOND_COPY); }},
        {"fp64_middle_read", [] { CheckBatch({lower, 65, 0, BatchMode::TAIL_READ_ERROR}); }},
        {"fp64_middle_write", [] { CheckBatch({upper, 65, 0, BatchMode::TAIL_WRITE_ERROR}); }},
        {"fp64_real_plan", CheckRealPlan},
        {"fp64_real_two_workers", [] { CheckBatch({lower, 24, 0, BatchMode::SOLVE, ACLSOLVER_R_64F}, 128); }},
        {"fp64_real_four_workers", [] { CheckBatch({upper, 32, 1, BatchMode::SOLVE, ACLSOLVER_R_64F}, 384); }},
        {"fp64_real_tail", [] { CheckBatch({lower, 33, 0, BatchMode::SOLVE, ACLSOLVER_R_64F}); }},
        {"fp64_real_padded", [] { CheckBatch({upper, 32, 2, BatchMode::SOLVE, ACLSOLVER_R_64F}); }},
    };
    for (const auto& test : cases)
    {
        if (scenario == test.name)
        {
            test.run();
            return;
        }
    }
    CheckHostPlan(scenario);
}

void CheckEmptyPlan()
{
    CheckPlan(0, 80, 0, 0);
    CheckWarpChoice(4097, 0, false);
    CheckPlan(0, 80, 0, 0, 4097);
    CheckPlan(1, 80, 0, 0, 0);
    CheckPlan(1, 80, 0, 0, -1);
}

void CheckPanelBoundaries(bool upper, int negativeCount)
{
    constexpr int edge = Xsytrs::SINGLE_PANEL;
    constexpr int n = 2 * edge + 1;
    // Consecutive 2x2 blocks may all name the same remote target.
    int64_t indices[n]{};
    using Column = BunchKaufman::Column<float, true, false, const float*, float*, const int64_t*>;
    const Column col{{nullptr, n, n, upper}, nullptr, negativeCount == 0 ? nullptr : indices};
    const int first = edge - negativeCount;
    for (int i = 0; i < n; ++i)
    {
        const auto row = col.a.Physical(i);
        const bool paired = negativeCount != 0 && i >= first && i < first + 8;
        indices[row] = paired ? -(col.a.Physical(n - 1) + 1) : row + 1;
    }
    Require(col.ValidPivots(), "invalid pivot test data");
    for (int cut = 0; cut <= n; ++cut)
    {
        const bool split = negativeCount != 0 && cut > first && cut < first + 8 && (cut - first) % 2 == 1;
        const int actual = Xsytrs::PanelBoundary(col, cut);
        Require(actual == cut + (split ? 1 : 0), "panel boundary split a pair or skipped a full block");
    }
}

void CheckSinglePivotCase(const std::string& scenario)
{
    constexpr Scenario cases[] = {
        {"single_no_pivots", [] { CheckPanelBoundaries(false, 0); }},
        {"single_lower_split", [] { CheckPanelBoundaries(false, 3); }},
        {"single_upper_split", [] { CheckPanelBoundaries(true, 3); }},
        {"single_lower_aligned", [] { CheckPanelBoundaries(false, 4); }},
        {"single_upper_aligned", [] { CheckPanelBoundaries(true, 4); }},
    };
    for (const auto& test : cases)
    {
        if (scenario == test.name)
        {
            test.run();
            return;
        }
    }
    throw std::runtime_error("unknown single RHS case");
}

void CheckSingleCase(const std::string& scenario)
{
    using Xsytrs::SINGLE_MIN_ROWS;
    using Xsytrs::SingleBlocks;
    using Xsytrs::UseSingleRhs;
    if (scenario == "single_threshold")
    {
        Require(!UseSingleRhs(SINGLE_MIN_ROWS - 1, 1, 72), "small matrix selected panels");
        Require(UseSingleRhs(SINGLE_MIN_ROWS, 1, 72), "missed first panel solve");
        Require(UseSingleRhs(SINGLE_MIN_ROWS + 1, 1, 72), "missing panel tail");
    }
    else if (scenario == "single_fallback")
    {
        Require(!UseSingleRhs(4097, 0, 72) && !UseSingleRhs(4097, 2, 72), "incorrect RHS dispatch");
        Require(!UseSingleRhs(4097, 1, 1), "single core must keep the column path");
    }
    else if (scenario == "single_core_count")
    {
        Require(UseSingleRhs(4097, 1, 0) && SingleBlocks(4097, 0) == 32, "wrong default core count");
        Require(UseSingleRhs(4097, 1, 2) && SingleBlocks(4097, 2) == 2, "ignored core limit");
    }
    else if (scenario == "single_block_tail")
    {
        Require(SingleBlocks(-1, 72) == 0 && SingleBlocks(0, 72) == 0, "empty tail launched blocks");
        Require(SingleBlocks(1, 72) == 1 && SingleBlocks(128, 72) == 1, "wrong first block");
        Require(SingleBlocks(129, 72) == 2 && SingleBlocks(4097, 72) == 33, "missed a partial block");
    }
    else if (scenario == "single_block_limit")
    {
        Require(SingleBlocks(9216, 72) == 72 && SingleBlocks(9217, 72) == 72, "exceeded available cores");
        Require(SingleBlocks(INT64_MAX, 72) == 72, "block rounding overflowed");
    }
    else
    {
        CheckSinglePivotCase(scenario);
    }
}

void CheckPanelGrid(int columns, uint32_t cores, int perColumn)
{
    Require(Xsytrs::UseFewRhs(4097, columns, cores), "large solve not distributed");
    Require(Xsytrs::PanelCores(columns, cores) == static_cast<uint32_t>(perColumn), "wrong core budget");
    for (int count : {1, perColumn})
    {
        for (int rank = 0; rank < count; ++rank)
        {
            for (int j = 0; j < columns; ++j)
            {
                const auto group = Xsytrs::PanelAssignment(rank * columns + j, count * columns, columns);
                Require(group.column == j && group.rank == rank && group.size == count, "incorrect panel assignment");
            }
        }
    }
}

void CheckDeferredBits()
{
    int flags = (1 << Xsytrs::MAX_PANEL_RHS) - 1;
    for (int column = 0; column < Xsytrs::MAX_PANEL_RHS; ++column)
    {
        const int bit = Xsytrs::DeferredBit(column);
        Require(bit > 0 && (flags & bit) == 0, "deferred flag overlaps another column or solve mode");
        flags |= bit;
    }
}

void CheckScaledCancellation()
{
    const float term = Xsytrs::ScaledProduct(1024.0F, 0x1p117F);
    const float pair = term + term;
    Require(std::isfinite(pair) && pair > 0, "scaled subtotal must stay finite");
    const float result = (pair - term - term) * Xsytrs::DOT_UP;
    Require(result == 0.0F, "scaled terms did not cancel");
}

void CheckNonFiniteTail()
{
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    Require(Xsytrs::DeferTail(inf, 0.0F) && Xsytrs::DeferTail(0.0F, nan), "non-finite subtotal");
}

void CheckScaledFactors()
{
    const auto x = Xsytrs::ScaledProduct(0x1p-120F, 0x1p120F);
    const auto y = Xsytrs::ScaledProduct(-0x1p120F, 0x1p-120F);
    Require(x == Xsytrs::DOT_DOWN && y == -x, "scaled product lost a small operand");
}

void CheckWideProducts()
{
    Xsytrs::PanelSum sum{};
    sum.Add(0x1p123F, 0x1p112F);
    sum.Add(2.0F, 3.0F);
    sum.Add(-0x1p123F, 0x1p112F);
    Require(sum.SubtractFrom(7.0F) == 1.0F, "wide products masked an ordinary contribution");
}

void CheckFewCase(const std::string& scenario)
{
    using Xsytrs::DeferTail;
    using Xsytrs::PanelAssignment;
    using Xsytrs::PanelCores;
    using Xsytrs::UseFewRhs;
    constexpr Scenario cases[] = {
        {"few_wide_products", CheckWideProducts},
        {"few_deferred_bits", CheckDeferredBits},
        {"few_tail_limit", [] { Require(!DeferTail(FLT_MAX * 0.5F, -FLT_MAX * 0.5F), "within cutoff"); }},
        {"few_tail_real", [] { Require(DeferTail(-0x1p127F, 0.0F), "negative real overflow risk"); }},
        {"few_tail_imag", [] { Require(DeferTail(0.0F, 0x1p127F), "imaginary overflow risk"); }},
        {"few_tail_nonfinite", CheckNonFiniteTail},
        {"few_scaled_cancel", CheckScaledCancellation},
        {"few_scaled_factors", CheckScaledFactors},
        {"few_single_group",
         []
         {
             const auto single = PanelAssignment(31, 32, 1);
             Require(single.column == 0 && single.rank == 31 && single.size == 32, "wrong single column assignment");
         }},
        {"few_min_rows", [] { Require(!UseFewRhs(511, 2, 72) && UseFewRhs(512, 2, 72), "wrong order threshold"); }},
        {"few_rhs_range",
         [] { Require(!UseFewRhs(1024, 1, 72) && !UseFewRhs(1024, 9, 72), "unexpected panel count"); }},
        {"few_empty", [] { Require(!UseFewRhs(512, 0, 0) && PanelCores(-1, 0) == 0, "invalid column count"); }},
        {"few_large_rhs", [] { Require(!UseFewRhs(4097, INT64_MAX, 72), "column count truncated"); }},
        {"few_core_limit", [] { Require(!UseFewRhs(512, 8, 15) && UseFewRhs(512, 8, 16), "incorrect core fallback"); }},
        {"few_default_cores", [] { Require(PanelCores(8, 0) == 4 && UseFewRhs(4097, 8, 0), "missing default cores"); }},
        {"few_zero_group", [] { Require(PanelAssignment(0, 0, 0).size == 0, "empty group"); }},
        {"few_two_columns", [] { CheckPanelGrid(2, 72, 36); }},
        {"few_three_columns", [] { CheckPanelGrid(3, 32, 10); }},
        {"few_four_columns", [] { CheckPanelGrid(4, 72, 18); }},
        {"few_five_columns", [] { CheckPanelGrid(5, 72, 14); }},
        {"few_six_columns", [] { CheckPanelGrid(6, 32, 5); }},
        {"few_seven_columns", [] { CheckPanelGrid(7, 72, 10); }},
        {"few_eight_columns", [] { CheckPanelGrid(8, 72, 9); }},
    };
    for (const auto& test : cases)
    {
        if (scenario == test.name)
        {
            test.run();
            return;
        }
    }
    throw std::runtime_error("unknown multi-column panel case");
}

bool RunNamedCase(const std::string& scenario)
{
    constexpr Scenario cases[] = {
        {"query", Query},
        {"query_failures", CheckQueryFailures},
        {"workspace_limit", CheckWorkspaceLimit},
        {"warp_below_min_rows", [] { CheckWarpChoice(31, 1, false); }},
        {"warp_max_rows", [] { CheckWarpChoice(512, 32, true); }},
        {"warp_above_max_rows", [] { CheckWarpChoice(513, 32, true); }},
        {"warp_max_rhs", [] { CheckWarpChoice(32, 32, true); }},
        {"warp_above_max_rhs", [] { CheckWarpChoice(32, 33, true); }},
        {"warp_partial_tail", [] { CheckWarpChoice(65, 3, true); }},
        {"warp_last_order", [] { CheckWarpChoice(1024, 1025, true); }},
        {"warp_fallback_order", [] { CheckWarpChoice(1025, 32, true); }},
        {"plan_empty_rhs", CheckEmptyPlan},
        {"warp_order_4095", [] { CheckTilePlan(4095, 289, 72, 4, false); }},
        {"warp_order_4096", [] { CheckTilePlan(4096, 289, 72, 4, false); }},
        {"warp_order_4097", [] { CheckTilePlan(4097, 289, 72, 1, true); }},
        {"tiled_single_rhs", [] { CheckTilePlan(4097, 1, 1, 1, true); }},
        {"tiled_multiple_rounds", [] { CheckTilePlan(8193, 145, 72, 1, true); }},
        {"tiled_large_order", [] { CheckTilePlan(INT64_MAX, INT64_MAX, 72, 1, true); }},
        {"plan_15_columns", [] { CheckPlan(1081, 72, 72, 15, 1025); }},
        {"plan_8_columns", [] { CheckPlan(577, 72, 72, 8, 2048); }},
        {"plan_7_columns", [] { CheckPlan(505, 72, 72, 7, 2049); }},
        {"plan_4_columns", [] { CheckPlan(289, 72, 72, 4, 4096); }},
        {"plan_one_wide_column", [] { CheckPlan(1, 72, 1, 1, 4096); }},
        {"plan_one_rhs", [] { CheckPlan(1, 80, 1, 1); }},
        {"plan_parallel_rhs", [] { CheckPlan(32, 80, 32, 1); }},
        {"plan_full_device", [] { CheckPlan(72, 72, 72, 1); }},
        {"plan_partial_group", [] { CheckPlan(73, 72, 72, 2); }},
        {"plan_full_group", [] { CheckPlan(1024, 64, 64, 16); }},
        {"plan_multiple_rounds", [] { CheckPlan(1025, 64, 64, 16); }},
        {"plan_unknown_cores", [] { CheckPlan(33, 0, 32, 2); }},
        {"plan_large_rhs", [] { CheckPlan(INT64_MAX, 96, 96, 16); }},
        {"warp_launch", [] { CheckWarpEntry(1); }},
        {"warp_no_rhs", [] { CheckWarpEntry(0); }},
        {"real_block_swap", CheckRealBlockSwap},
        {"real_upper", CheckRealUpper},
    };
    for (const auto& test : cases)
    {
        if (scenario == test.name)
        {
            test.run();
            return true;
        }
    }
    return false;
}

void RunCase(const std::string& scenario)
{
    if (scenario.rfind("fp64_", 0) == 0)
    {
        CheckHostCase(scenario);
        return;
    }
    if (scenario.rfind("few_", 0) == 0)
    {
        CheckFewCase(scenario);
        return;
    }
    if (scenario.rfind("single_", 0) == 0)
    {
        CheckSingleCase(scenario);
        return;
    }
    if (RunNamedCase(scenario))
    {
        return;
    }
    if (scenario == "upper" || scenario == "lower")
    {
        Block(scenario == "upper", 2);
    }
    else if (scenario == "huge")
    {
        Block(false, 4e307);
    }
    else if (scenario == "tiny")
    {
        Block(true, 1e-280);
    }
    else if (scenario == "swap" || scenario == "block_swap")
    {
        Swap(scenario == "block_swap");
    }
    else
    {
        Execute(scenario);
    }
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        Require(argc == 2, "expected one scenario");
        RunCase(argv[1]);
    }
    catch (const std::runtime_error& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
