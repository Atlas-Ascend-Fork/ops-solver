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
#include "cheevj_host.h"
#include "cheevj_tiling_data.h"

namespace Cheevj
{
namespace
{
using Complex = aclsolverFloatComplex;
constexpr int MAX_ELEMENTS = std::numeric_limits<int>::max();
static_assert(sizeof(Complex) == 2 * sizeof(float));
static_assert(sizeof(Result) % sizeof(Complex) == 0);

struct Plan
{
    LaunchParams shape{};
    int elements = 0;

    uint32_t LaunchBlocks(uint32_t cores, const JacobiBatch::MixedPlan& mixed) const
    {
        if (shape.n > PANEL) return mixed.LaunchBlocks();
        // A batch of scalars uses one thread per matrix and needs no workspace.
        const int tasks = shape.workStride ? shape.batchSize : JacobiBatch::CeilDiv(shape.batchSize, THREADS);
        return std::min<uint32_t>(cores, tasks);
    }
};

int MixedBlocks()
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform) return 0;
    // A single VF merges one partial norm per AIV. Each mixed block has two AIVs.
    return std::min<uint32_t>({platform->GetCoreNumAiv() / 2, platform->GetCoreNumAic(), THREADS / 2});
}

int PrepareMixedWorkspace(Plan& plan, JacobiBatch::MixedPlan* mixed)
{
    auto& shape = plan.shape;
    // A and optional Q each occupy two FP32 planes. The m real diagonal
    // corrections precede four signed rotation planes per panel pair.
    const uint64_t m = (static_cast<uint64_t>(shape.n) + PANEL - 1) / PANEL * PANEL;
    const uint64_t offset = (shape.vectors ? 2 : 1) * m * m + m / 2;
    const uint64_t count = offset + 2 * PANEL * m;
    if (count > MAX_ELEMENTS) return 3;
    shape.order = static_cast<int>(m);
    shape.rotationOffset = static_cast<uint32_t>(2 * offset);
    shape.workStride = static_cast<int>(count);
    const int maxGroups = MAX_ELEMENTS / shape.workStride;
    // Ordinary workspace queries do not need the platform. Only a bounded
    // workspace depends on how many matrices can be processed in one wave.
    shape.reuseWorkspace = shape.batchSize > maxGroups;
    int slots = shape.batchSize;
    if (mixed || shape.reuseWorkspace)
    {
        const int panels = shape.order / PANEL;
        const int strips = shape.vectors ? panels * JacobiBatch::CeilDiv(shape.order, VECTOR_WIDTH) : 0;
        const auto waves = JacobiBatch::PlanMixedWaves(panels, shape.batchSize, MixedBlocks(), strips, maxGroups);
        if (mixed) *mixed = waves;
        if (shape.reuseWorkspace) slots = waves.full.groups;
    }
    plan.elements = slots * shape.workStride;
    return 0;
}

// Return the invalid argument position, counted from jobz. The query and
// execution paths use exactly the same padding and workspace layout.
int Prepare(Plan& plan, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, int n, int lda, Batch batch,
            JacobiBatch::MixedPlan* mixed = nullptr)
{
    if (jobz != ACLSOLVER_EIG_MODE_VECTOR && jobz != ACLSOLVER_EIG_MODE_NOVECTOR) return 1;
    if (uplo != ACLSOLVER_FILL_MODE_UPPER && uplo != ACLSOLVER_FILL_MODE_LOWER) return 2;
    if (n < 0) return 3;
    if (lda < std::max(n, 1)) return 5;
    if (batch.count < 0) return 11;
    if (n == 0 || batch.count == 0) return 0;

    // Check the single matrix before multiplying by the batch count or element size.
    constexpr auto maxMatrix = std::numeric_limits<uint64_t>::max() / sizeof(Complex);
    const uint64_t matrix = static_cast<uint64_t>(lda) * n;
    if (matrix > maxMatrix) return 3;
    if (matrix > maxMatrix / batch.count) return 11;

    auto& shape = plan.shape;
    shape.n = n;
    shape.lda = lda;
    shape.upper = uplo == ACLSOLVER_FILL_MODE_UPPER;
    shape.vectors = jobz == ACLSOLVER_EIG_MODE_VECTOR;
    shape.workers = 1;
    shape.batchSize = batch.count;
    if (n == 1 && batch.batched) return 0;
    if (n > PANEL) return PrepareMixedWorkspace(plan, mixed);

    shape.order = n + n % 2;
    shape.workStride = sizeof(Result) / sizeof(Complex);
    if (batch.count > MAX_ELEMENTS / shape.workStride) return 11;
    plan.elements = batch.count * shape.workStride;
    return 0;
}

bool ValidParams(aclsolverSyevjInfo_t params)
{
    return QRHostOutput(params) && params->maxSweeps > 0 && std::isfinite(params->tolerance) && params->tolerance >= 0;
}

int CheckBuffers(const Plan& plan, Complex* a, float* w, Complex* work, int lwork, int* info, const char* op)
{
    const auto& shape = plan.shape;
    if (!shape.n) return lwork < 0 ? 8 : 0;
    const uint64_t values = static_cast<uint64_t>(shape.n) * shape.batchSize;
    const uint64_t matrixBytes = values * shape.lda * sizeof(Complex);
    const uint64_t eigenBytes = values * sizeof(float);
    const uint64_t infoBytes = shape.batchSize * sizeof(int);
    const uint64_t workBytes = plan.elements * sizeof(Complex);
    using ComplexSolver::DeviceSpan;
    using ComplexSolver::Overlap;
    // Overwriting info must never corrupt one of the caller's other buffers.
    if (Overlap(info, infoBytes, a, matrixBytes) || Overlap(info, infoBytes, w, eigenBytes) ||
        (workBytes && Overlap(info, infoBytes, work, workBytes)))
        return 9;
    if (DeviceSpan(a, matrixBytes, alignof(Complex), op, 4) != ACLSOLVER_STATUS_SUCCESS) return 4;
    if (DeviceSpan(w, eigenBytes, alignof(float), op, 6) != ACLSOLVER_STATUS_SUCCESS ||
        Overlap(w, eigenBytes, a, matrixBytes))
        return 6;
    if (!workBytes) return lwork < 0 ? 8 : 0;
    if (!work) return 7;
    if (lwork < plan.elements) return 8;
    if (DeviceSpan(work, workBytes, alignof(Complex), op, 7) != ACLSOLVER_STATUS_SUCCESS ||
        Overlap(work, workBytes, a, matrixBytes) || Overlap(work, workBytes, w, eigenBytes))
        return 7;
    return 0;
}

aclsolverStatus_t Report(aclrtStream stream, int* info, int position, const char* op)
{
    if (position) OP_LOGE(op, "invalid argument %d", position);
    if (position == 9 || !info) return ACLSOLVER_STATUS_INVALID_VALUE;
    // Earlier operations on this stream may still use the status slot.
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS || WriteInfoSync(info, -position) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    return position ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t FinishEmpty(aclrtStream stream, int* info, aclsolverSyevjInfo_t params, Batch batch, const char* op)
{
    if (!batch.batched)
    {
        const auto status = Report(stream, info, 0, op);
        if (status == ACLSOLVER_STATUS_SUCCESS) params->RecordResult(0.0, 0);
        return status;
    }
    const size_t bytes = batch.count * sizeof(int);
    if (bytes && aclrtMemsetAsync(info, bytes, 0, bytes, stream) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    params->RecordBatched();
    return ACLSOLVER_STATUS_SUCCESS;
}

Scaled SquareTolerance(double tolerance)
{
    const double tol = tolerance > 0 ? tolerance : std::numeric_limits<float>::epsilon();
    int exponent = 0;
    const double fraction = std::frexp(tol, &exponent);
    int adjustment = 0;
    const double square = std::frexp(fraction * fraction, &adjustment);
    return {static_cast<uint64_t>(std::ldexp(square, 64)), 2 * exponent + adjustment};
}

aclsolverStatus_t Collect(aclrtStream stream, const float* source, aclsolverSyevjInfo_t params)
{
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return ACLSOLVER_STATUS_EXECUTION_FAILED;
    Result result{};
    if (aclrtMemcpy(&result, sizeof(result), source, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    const double norm = result.offScale * std::sqrt(static_cast<double>(result.offSum));
    params->RecordResult(norm / result.scale, result.sweeps);
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace

aclsolverStatus_t QueryWorkspace(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, int n,
                                 int lda, int* lwork, aclsolverSyevjInfo_t params, Batch batch)
{
    if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    if (!QRHostOutput(handle) || !QRHostOutput(lwork) || !ValidParams(params)) return ACLSOLVER_STATUS_INVALID_VALUE;
    Plan plan;
    if (Prepare(plan, jobz, uplo, n, lda, batch) != 0) return ACLSOLVER_STATUS_INVALID_VALUE;
    *lwork = plan.elements;
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t Execute(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, int n,
                          Complex* a, int lda, float* w, Complex* work, int lwork, int* info,
                          aclsolverSyevjInfo_t params, Batch batch)
{
    if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    if (!QRHostOutput(handle)) return ACLSOLVER_STATUS_INVALID_VALUE;
    const char* op = batch.batched ? "aclsolverDnCheevjBatched" : "aclsolverDnCheevj";
    aclrtStream stream = nullptr;
    uint32_t cores = 0;
    const auto status = ComplexSolver::Context(handle, stream, cores, op);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;

    Plan plan;
    JacobiBatch::MixedPlan mixed{};
    int bad = Prepare(plan, jobz, uplo, n, lda, batch, &mixed);
    // Invalid scalar arguments require only info[0]. An empty batch never writes info.
    const size_t slots = batch.count == 0 ? 0 : (bad ? 1 : batch.count);
    if (slots && ComplexSolver::DeviceSpan(info, slots * sizeof(int), alignof(int), op, 9) != ACLSOLVER_STATUS_SUCCESS)
        return ACLSOLVER_STATUS_INVALID_VALUE;
    if (!bad) bad = CheckBuffers(plan, a, w, work, lwork, info, op);
    if (!bad && !ValidParams(params)) bad = 10;
    if (bad) return Report(stream, slots ? info : nullptr, bad, op);
    if (n == 0 || batch.count == 0) return FinishEmpty(stream, info, params, batch, op);

    auto& shape = plan.shape;
    const uint32_t blocks = plan.LaunchBlocks(cores, mixed);
    if (!blocks) return ACLSOLVER_STATUS_ARCH_MISMATCH;
    shape.maxSweeps = params->maxSweeps;
    shape.toleranceSquared = SquareTolerance(params->tolerance);
    shape.sortEig = !batch.batched || params->sortEig;
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    Launch(shape, a, w, work, info, blocks, mixed, stream);
    const auto launch = ComplexSolver::LaunchStatus(op);
    if (launch != ACLSOLVER_STATUS_SUCCESS) return launch;
    if (!batch.batched) return Collect(stream, reinterpret_cast<float*>(work) + shape.rotationOffset, params);
    params->RecordBatched();
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace Cheevj

extern "C" aclsolverStatus_t aclsolverDnCheevj_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                          aclsolverFillMode_t uplo, int n, const aclsolverFloatComplex*,
                                                          int lda, const float*, int* lwork,
                                                          aclsolverSyevjInfo_t params)
{
    return Cheevj::QueryWorkspace(handle, jobz, uplo, n, lda, lwork, params, {1, false});
}

extern "C" aclsolverStatus_t aclsolverDnCheevj(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                               aclsolverFillMode_t uplo, int n, aclsolverFloatComplex* A, int lda,
                                               float* W, aclsolverFloatComplex* work, int lwork, int* info,
                                               aclsolverSyevjInfo_t params)
{
    return Cheevj::Execute(handle, jobz, uplo, n, A, lda, W, work, lwork, info, params, {1, false});
}
