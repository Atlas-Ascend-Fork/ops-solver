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
#include <limits>

#include "../../utils/host_common.h"
#include "../../utils/jacobi/syevj_info_internal.h"
#include "ssyevj_host.h"
#include "ssyevj_tiling_data.h"

namespace
{
aclsolverStatus_t WriteInfo(aclrtStream stream, int* info, int value)
{
    // A preceding operation on the caller's stream may still be using info.
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS || WriteInfoSync(info, value) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    return value < 0 ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS;
}

struct ErrorReporter
{
    const char* op;
    aclrtStream stream = nullptr;
    int* info = nullptr;

    bool ValidInfo(uint64_t bytes) const
    {
        return bytes == 0 || ComplexSolver::DeviceSpan(info, bytes, alignof(int), op, 9) == ACLSOLVER_STATUS_SUCCESS;
    }

    // info[0] uses the negative solve argument position, excluding the handle.
    aclsolverStatus_t Reject(int position, const char* reason = nullptr) const
    {
        if (reason) OP_LOGE(op, "%s", reason);
        // Queries and empty batches have no status slot. Scalar failures only require info[0].
        if (!info || !ValidInfo(sizeof(int))) return ACLSOLVER_STATUS_INVALID_VALUE;
        return WriteInfo(stream, info, -position);
    }

    aclsolverStatus_t Reject(int position, const char* reason, int value) const
    {
        OP_LOGE(op, "%s, got %d", reason, value);
        return Reject(position);
    }

    aclsolverStatus_t CheckBuffer(const float* ptr, uint64_t bytes, int position) const
    {
        if (ComplexSolver::DeviceSpan(ptr, bytes, alignof(float), op, position) != ACLSOLVER_STATUS_SUCCESS)
            return Reject(position);
        return ACLSOLVER_STATUS_SUCCESS;
    }
};

int MixedBlocks()
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform) return 0;
    // A single VF merges one partial norm per AIV. A mixed block contains two AIVs.
    return std::min<uint32_t>({platform->GetCoreNumAiv() / 2, platform->GetCoreNumAic(), Syevj::THREADS / 2});
}

bool UseLocalKernel(const Syevj::LaunchParams& shape, int blocks)
{
    if (shape.n <= Syevj::PANEL) return true;
    if (shape.n > Syevj::LOCAL_LIMIT || shape.batchSize == 1) return false;
    // Up to order 64 a mixed group needs only one block to update both panels.
    // A5 measurements favor UB below these orders or when a mixed wave cannot fit the batch.
    const int localCrossover = shape.vectors ? 46 : 54;
    return shape.n <= localCrossover || shape.batchSize > blocks;
}

aclsolverStatus_t doTiling(const ErrorReporter& errors, Syevj::LaunchParams& shape, int& required,
                           Syevj::MixedPlan* mixed)
{
    const int n = shape.n;
    const int batchSize = shape.batchSize;
    if (n == 0 || batchSize == 0)
    {
        required = 0;
        return ACLSOLVER_STATUS_SUCCESS;
    }
    const bool vectors = shape.vectors;
    const int blocks = n > Syevj::PANEL && (batchSize > 1 || mixed) ? MixedBlocks() : 0;
    const bool local = UseLocalKernel(shape, blocks);
    const uint64_t multiple = local ? 2 : Syevj::PANEL;
    const uint64_t order = (static_cast<uint64_t>(n) + multiple - 1) / multiple * multiple;
    const uint64_t offset = local ? 0 : order * order * (vectors ? 2 : 1) + order;
    const uint64_t stride = offset + (local ? Syevj::RESULT_FLOATS : order * Syevj::PANEL);
    if (stride > std::numeric_limits<int>::max())
        return errors.Reject(3, "n requires more than INT_MAX workspace floats per matrix", n);

    shape.order = static_cast<int>(order);
    shape.rotationOffset = static_cast<int>(offset);
    shape.workStride = static_cast<int>(stride);
    if (!local)
    {
        const int maxGroups = std::numeric_limits<int>::max() / shape.workStride;
        const auto waves = Syevj::PlanMixedWaves(shape.order / Syevj::PANEL, batchSize, blocks, vectors, maxGroups);
        shape.groupCount = waves.full.groups;
        if (mixed) *mixed = waves;
    }
    // Each matrix normally owns a disjoint slot for the lifetime of the kernel.
    // For very large batches retain the previous mixed workspace bound without narrowing lwork.
    shape.reuseWorkspace = !local && stride * batchSize > std::numeric_limits<int>::max();
    const uint64_t count = stride * (shape.reuseWorkspace ? shape.groupCount : batchSize);
    if (count > std::numeric_limits<int>::max())
        return errors.Reject(11, "batchSize requires more than INT_MAX workspace floats", batchSize);
    required = static_cast<int>(count);
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t PrepareLaunch(const ErrorReporter& errors, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, int n,
                                int lda, int batchSize, Syevj::LaunchParams& shape, int& required,
                                Syevj::MixedPlan* mixed = nullptr)
{
    if (jobz != ACLSOLVER_EIG_MODE_NOVECTOR && jobz != ACLSOLVER_EIG_MODE_VECTOR)
        return errors.Reject(1, "jobz must be NOVECTOR or VECTOR", jobz);
    if (uplo != ACLSOLVER_FILL_MODE_LOWER && uplo != ACLSOLVER_FILL_MODE_UPPER)
        return errors.Reject(2, "uplo must be LOWER or UPPER", uplo);
    if (n < 0) return errors.Reject(3, "n must be nonnegative", n);
    if (lda < std::max(1, n)) return errors.Reject(5, "lda must be at least max(1, n)", lda);
    if (batchSize < 0) return errors.Reject(11, "batchSize must be nonnegative", batchSize);

    const uint64_t matrixBytes = static_cast<uint64_t>(n) * lda * sizeof(float);
    if (batchSize > 0 && matrixBytes > std::numeric_limits<uint64_t>::max() / batchSize)
        return errors.Reject(11, "batchSize causes the packed matrix byte count to overflow uint64_t", batchSize);

    shape.n = n;
    shape.lda = lda;
    shape.batchSize = batchSize;
    shape.upper = uplo == ACLSOLVER_FILL_MODE_UPPER;
    shape.vectors = jobz == ACLSOLVER_EIG_MODE_VECTOR;
    return doTiling(errors, shape, required, mixed);
}

aclsolverStatus_t CheckJacobiParams(const ErrorReporter& errors, aclsolverSyevjInfo_t params)
{
    if (!QRHostOutput(params)) return errors.Reject(10, "params must be a host pointer");
    if (!std::isfinite(params->tolerance) || params->tolerance < 0.0)
        return errors.Reject(10, "params->tolerance must be finite and nonnegative");
    if (params->maxSweeps <= 0) return errors.Reject(10, "params->maxSweeps must be positive", params->maxSweeps);
    return ACLSOLVER_STATUS_SUCCESS;
}

// The failing check has already logged its reason and reported info when applicable.
#define SYEVJ_RETURN_IF_ERROR(call)                            \
    do                                                         \
    {                                                          \
        const auto status = (call);                            \
        if (status != ACLSOLVER_STATUS_SUCCESS) return status; \
    } while (0)

aclsolverStatus_t CheckBuffers(const ErrorReporter& errors, const Syevj::LaunchParams& shape, float* a, float* w,
                               float* work, int lwork, int required)
{
    const uint64_t infoBytes = shape.batchSize * sizeof(int);
    if (!errors.ValidInfo(infoBytes)) return ACLSOLVER_STATUS_INVALID_VALUE;
    if (shape.n == 0 || shape.batchSize == 0)
    {
        if (lwork < 0) return errors.Reject(8, "lwork must be nonnegative", lwork);
        return ACLSOLVER_STATUS_SUCCESS;
    }
    const uint64_t valueBytes = static_cast<uint64_t>(shape.n) * shape.batchSize * sizeof(float);
    const uint64_t matrixBytes = valueBytes * shape.lda;
    const uint64_t workBytes = required * sizeof(float);
    if (ComplexSolver::Overlap(errors.info, infoBytes, a, matrixBytes) ||
        ComplexSolver::Overlap(errors.info, infoBytes, w, valueBytes) ||
        ComplexSolver::Overlap(errors.info, infoBytes, work, workBytes))
    {
        OP_LOGE(errors.op, "info must not overlap A, W or work");
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    SYEVJ_RETURN_IF_ERROR(errors.CheckBuffer(a, matrixBytes, 4));
    SYEVJ_RETURN_IF_ERROR(errors.CheckBuffer(w, valueBytes, 6));
    if (ComplexSolver::Overlap(a, matrixBytes, w, valueBytes)) return errors.Reject(6, "W must not overlap A");
    if (!work) return errors.Reject(7, "work must not be null");
    if (lwork < required)
    {
        OP_LOGE(errors.op, "invalid lwork=%d, expected at least %d floats", lwork, required);
        return errors.Reject(8);
    }
    SYEVJ_RETURN_IF_ERROR(errors.CheckBuffer(work, workBytes, 7));
    if (ComplexSolver::Overlap(a, matrixBytes, work, workBytes) ||
        ComplexSolver::Overlap(w, valueBytes, work, workBytes))
        return errors.Reject(7, "work must not overlap A or W");
    return ACLSOLVER_STATUS_SUCCESS;
}

// Squaring the mantissa separately preserves the full range of the double tolerance.
Syevj::Scaled SquaredTolerance(double tolerance)
{
    if (tolerance == 0.0) tolerance = std::numeric_limits<float>::epsilon();
    int exponent = 0;
    const double fraction = std::frexp(tolerance, &exponent);
    return {static_cast<uint64_t>(std::ldexp(fraction * fraction, 64)), 2 * exponent};
}

aclsolverStatus_t Submit(Syevj::LaunchParams shape, Syevj::MixedPlan mixed, float* a, float* w, float* work, int* info,
                         uint32_t cores, aclrtStream stream, const char* op)
{
    const uint32_t blocks = shape.groupCount ? mixed.LaunchBlocks() : std::min<uint32_t>(cores, shape.batchSize);
    if (!blocks) return ACLSOLVER_STATUS_ARCH_MISMATCH;
    shape.workers = 1;
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    Syevj::Launch(shape, a, w, work, info, blocks, mixed, stream);
    return ComplexSolver::LaunchStatus(op);
}

aclsolverStatus_t ReadResult(aclrtStream stream, const float* scratch, aclsolverSyevjInfo_t params)
{
    Syevj::Result result{};
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
        aclrtMemcpy(&result, sizeof(result), scratch, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_EXECUTION_FAILED;

    const double residual = static_cast<double>(result.offScale) * std::sqrt(static_cast<double>(result.offSum));
    params->RecordResult(residual / result.scale, result.sweeps);
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t FinishEmpty(aclrtStream stream, int* info, aclsolverSyevjInfo_t params, int batchSize, bool batched)
{
    if (!batched)
    {
        const auto status = WriteInfo(stream, info, 0);
        if (status == ACLSOLVER_STATUS_SUCCESS) params->RecordResult(0.0, 0);
        return status;
    }
    if (batchSize > 0)
    {
        const size_t bytes = batchSize * sizeof(int);
        if (aclrtMemsetAsync(info, bytes, 0, bytes, stream) != ACL_SUCCESS) return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    params->RecordBatched();
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace

aclsolverStatus_t Syevj::QueryWorkspace(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
                                        int n, int lda, int* lwork, aclsolverSyevjInfo_t params, int batchSize,
                                        const char* op)
{
    if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    if (!QRHostOutput(handle) || !QRHostOutput(lwork)) return ACLSOLVER_STATUS_INVALID_VALUE;
    const ErrorReporter errors{op};
    SYEVJ_RETURN_IF_ERROR(CheckJacobiParams(errors, params));
    LaunchParams shape{};
    return PrepareLaunch(errors, jobz, uplo, n, lda, batchSize, shape, *lwork);
}

aclsolverStatus_t Syevj::Execute(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, int n,
                                 float* a, int lda, float* w, float* work, int lwork, int* info,
                                 aclsolverSyevjInfo_t params, int batchSize, bool batched)
{
    if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    if (!QRHostOutput(handle)) return ACLSOLVER_STATUS_INVALID_VALUE;
    const char* op = batched ? "aclsolverDnSsyevjBatched" : "aclsolverDnSsyevj";
    aclrtStream stream = nullptr;
    uint32_t cores = 0;
    SYEVJ_RETURN_IF_ERROR(ComplexSolver::Context(handle, stream, cores, op));

    const ErrorReporter errors{op, stream, batchSize == 0 ? nullptr : info};
    LaunchParams shape{};
    int required = 0;
    MixedPlan mixed{};
    SYEVJ_RETURN_IF_ERROR(PrepareLaunch(errors, jobz, uplo, n, lda, batchSize, shape, required, &mixed));
    SYEVJ_RETURN_IF_ERROR(CheckBuffers(errors, shape, a, w, work, lwork, required));
    SYEVJ_RETURN_IF_ERROR(CheckJacobiParams(errors, params));

    if (n == 0 || batchSize == 0) return FinishEmpty(stream, info, params, batchSize, batched);

    shape.maxSweeps = params->maxSweeps;
    shape.toleranceSquared = SquaredTolerance(params->tolerance);
    shape.sortEig = !batched || params->sortEig;
    SYEVJ_RETURN_IF_ERROR(Submit(shape, mixed, a, w, work, info, cores, stream, op));
    if (!batched) return ReadResult(stream, work + shape.rotationOffset, params);
    params->RecordBatched();
    return ACLSOLVER_STATUS_SUCCESS;
}

#undef SYEVJ_RETURN_IF_ERROR

extern "C" aclsolverStatus_t aclsolverDnSsyevj_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                          aclsolverFillMode_t uplo, int n, const float*, int lda,
                                                          const float*, int* lwork, aclsolverSyevjInfo_t params)
{
    return Syevj::QueryWorkspace(handle, jobz, uplo, n, lda, lwork, params, 1, __func__);
}

extern "C" aclsolverStatus_t aclsolverDnSsyevj(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                               aclsolverFillMode_t uplo, int n, float* A, int lda, float* W,
                                               float* work, int lwork, int* info, aclsolverSyevjInfo_t params)
{
    return Syevj::Execute(handle, jobz, uplo, n, A, lda, W, work, lwork, info, params, 1, false);
}
