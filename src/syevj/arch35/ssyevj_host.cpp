/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <limits>

#include "../../utils/host_common.h"
#include "../../utils/jacobi/syevj_info_internal.h"
#include "ssyevj_tiling_data.h"

namespace
{
constexpr const char* OP = "aclsolverDnSsyevj";

// Return the one-based argument number (excluding handle) on failure.
int Plan(aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, int n, int lda, Syevj::LaunchParams& shape, int& required)
{
    if (jobz != ACLSOLVER_EIG_MODE_NOVECTOR && jobz != ACLSOLVER_EIG_MODE_VECTOR) return 1;
    if (uplo != ACLSOLVER_FILL_MODE_LOWER && uplo != ACLSOLVER_FILL_MODE_UPPER) return 2;
    if (n < 0) return 3;
    if (lda < std::max(1, n)) return 5;

    const bool small = n <= Syevj::PANEL;
    const uint64_t multiple = small ? 2 : Syevj::PANEL;
    const uint64_t order = (static_cast<uint64_t>(n) + multiple - 1) / multiple * multiple;
    const bool vectors = jobz == ACLSOLVER_EIG_MODE_VECTOR;
    // One PANEL x PANEL rotation per pair. The small kernel needs only the result record in GM.
    const uint64_t scratch = small ? sizeof(Syevj::Result) / sizeof(float) : order * Syevj::PANEL;
    const uint64_t offset = small ? 0 : order * order * (vectors ? 2 : 1) + order;
    const uint64_t count = n == 0 ? 0 : offset + scratch;
    if (count > std::numeric_limits<int>::max()) return 3;
    shape.n = n;
    shape.lda = lda;
    shape.order = static_cast<int>(order);
    shape.upper = uplo == ACLSOLVER_FILL_MODE_UPPER;
    shape.vectors = vectors;
    shape.rotationOffset = static_cast<int>(offset);
    required = static_cast<int>(count);
    return 0;
}

bool ValidParams(aclsolverSyevjInfo_t params)
{
    return QRHostOutput(params) && std::isfinite(params->tolerance) && params->tolerance >= 0.0 &&
           params->maxSweeps > 0;
}

aclsolverStatus_t WriteInfo(aclrtStream stream, int* info, int value)
{
    // A preceding operation on the caller's stream may still be using info.
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS || WriteInfoSync(info, value) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    return value < 0 ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS;
}

int CheckBuffers(const Syevj::LaunchParams& shape, float* a, float* w, float* work, int lwork, int required, int* info)
{
    if (shape.n == 0) return lwork < 0 ? 8 : 0;
    const uint64_t matrixBytes = static_cast<uint64_t>(shape.lda) * shape.n * sizeof(float);
    const uint64_t valueBytes = shape.n * sizeof(float);
    const uint64_t workBytes = required * sizeof(float);
    if (ComplexSolver::Overlap(info, sizeof(int), a, matrixBytes) ||
        ComplexSolver::Overlap(info, sizeof(int), w, valueBytes) ||
        ComplexSolver::Overlap(info, sizeof(int), work, workBytes))
        return 9;
    if (ComplexSolver::DeviceSpan(a, matrixBytes, alignof(float), OP, 4) != ACLSOLVER_STATUS_SUCCESS) return 4;
    if (ComplexSolver::DeviceSpan(w, valueBytes, alignof(float), OP, 6) != ACLSOLVER_STATUS_SUCCESS ||
        ComplexSolver::Overlap(a, matrixBytes, w, valueBytes))
        return 6;
    if (!work) return 7;
    if (lwork < required) return 8;
    if (ComplexSolver::DeviceSpan(work, workBytes, alignof(float), OP, 7) != ACLSOLVER_STATUS_SUCCESS ||
        ComplexSolver::Overlap(a, matrixBytes, work, workBytes) ||
        ComplexSolver::Overlap(w, valueBytes, work, workBytes))
        return 7;
    return 0;
}

// Squaring the mantissa separately preserves the full range of the double tolerance.
Syevj::Scaled SquaredTolerance(double tolerance)
{
    if (tolerance == 0.0) tolerance = std::numeric_limits<float>::epsilon();
    int exponent = 0;
    const double fraction = std::frexp(tolerance, &exponent);
    return {static_cast<uint64_t>(std::ldexp(fraction * fraction, 64)), 2 * exponent};
}

aclsolverStatus_t Solve(Syevj::LaunchParams shape, float* a, float* w, float* work, int* info,
                        aclsolverSyevjInfo_t params, uint32_t cores, aclrtStream stream)
{
    shape.maxSweeps = params->maxSweeps;
    shape.toleranceSquared = SquaredTolerance(params->tolerance);
    const int pairs = shape.order / Syevj::PANEL;
    uint32_t blocks = 1;
    if (shape.n > Syevj::PANEL)
    {
        const auto cubes = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        // One thread per AIV merges the partial norms. Each mixed block has two AIVs.
        blocks = std::min<uint32_t>({cores / 2, cubes, Syevj::THREADS / 2, static_cast<uint32_t>(pairs * pairs)});
        if (!blocks) return ACLSOLVER_STATUS_ARCH_MISMATCH;
    }
    // In a mixed kernel blockIdx.x includes the AIV sub-block, but gridDim.x counts AIC blocks.
    shape.vectorCores = shape.n <= Syevj::PANEL ? 1 : 2 * blocks;
    Syevj::Launch(shape, a, w, work, info, blocks, stream);

    Syevj::Result result{};
    const auto* scratch = work + shape.rotationOffset;
    if (ComplexSolver::LaunchStatus(OP) != ACLSOLVER_STATUS_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
        aclrtMemcpy(&result, sizeof(result), scratch, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_EXECUTION_FAILED;

    const double residual = static_cast<double>(result.offScale) * std::sqrt(static_cast<double>(result.offSum));
    params->RecordResult(residual / result.scale, result.sweeps);
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace

extern "C" aclsolverStatus_t aclsolverDnSsyevj_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                          aclsolverFillMode_t uplo, int n, const float*, int lda,
                                                          const float*, int* lwork, aclsolverSyevjInfo_t params)
{
    if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    if (!QRHostOutput(handle) || !QRHostOutput(lwork) || !ValidParams(params)) return ACLSOLVER_STATUS_INVALID_VALUE;
    Syevj::LaunchParams shape{};
    int required = 0;
    if (Plan(jobz, uplo, n, lda, shape, required)) return ACLSOLVER_STATUS_INVALID_VALUE;
    *lwork = required;
    return ACLSOLVER_STATUS_SUCCESS;
}

extern "C" aclsolverStatus_t aclsolverDnSsyevj(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                               aclsolverFillMode_t uplo, int n, float* A, int lda, float* W,
                                               float* work, int lwork, int* info, aclsolverSyevjInfo_t params)
{
    if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    if (!QRHostOutput(handle)) return ACLSOLVER_STATUS_INVALID_VALUE;
    aclrtStream stream = nullptr;
    uint32_t cores = 0;
    auto status = ComplexSolver::Context(handle, stream, cores, OP);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    if (ComplexSolver::DeviceSpan(info, sizeof(int), alignof(int), OP, 9) != ACLSOLVER_STATUS_SUCCESS)
        return ACLSOLVER_STATUS_INVALID_VALUE;

    Syevj::LaunchParams shape{};
    int required = 0;
    int bad = Plan(jobz, uplo, n, lda, shape, required);
    if (!bad) bad = CheckBuffers(shape, A, W, work, lwork, required, info);
    if (bad == 9) return ACLSOLVER_STATUS_INVALID_VALUE;
    if (!bad && !ValidParams(params)) bad = 10;
    if (bad) return WriteInfo(stream, info, -bad);
    if (n == 0)
    {
        status = WriteInfo(stream, info, 0);
        if (status == ACLSOLVER_STATUS_SUCCESS) params->RecordResult(0.0, 0);
        return status;
    }
    return Solve(shape, A, W, work, info, params, cores, stream);
}
