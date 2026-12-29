/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#include "aclsolver_irs_infos_internal.h"
#include "cann_ops_solver.h"

namespace
{
aclsolverStatus_t ReportError(aclsolverStatus_t status, const char* message)
{
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "[ERROR] %s | Return value: %d\n", message, static_cast<int>(status));
        std::fflush(stderr);
    }
    return status;
}

void ClearResidualHistory(aclsolverDnIRSInfos_t infos)
{
    std::free(infos->residualHistory);
    infos->residualHistory = nullptr;
    infos->residualHistoryBytes = 0;
    infos->residualElementSize = 0;
}

void ResetSolveResult(aclsolverDnIRSInfos_t infos, int maxIters)
{
    ClearResidualHistory(infos);
    infos->niters = 0;
    infos->outerNiters = 0;
    infos->maxIters = maxIters;
    infos->state = aclsolverDnIRSInfos::State::Running;
    infos->resultStatus = ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t MarkSolveFailed(aclsolverDnIRSInfos_t infos, aclsolverStatus_t status, const char* message)
{
    infos->state = aclsolverDnIRSInfos::State::Failed;
    infos->resultStatus = status;
    return ReportError(status, message);
}

aclsolverStatus_t PrepareResidualHistory(aclsolverDnIRSInfos_t infos, int maxIters, aclsolverPrecType_t mainPrecision)
{
    const size_t elementSize = irs_infos::ResidualElementSize(mainPrecision);
    if (elementSize == 0)
    {
        return MarkSolveFailed(infos, ACLSOLVER_STATUS_IRS_PARAMS_INVALID,
                               "IRS residual history requires a real or complex 32F or 64F main precision");
    }
    if (maxIters < 0)
    {
        return MarkSolveFailed(infos, ACLSOLVER_STATUS_IRS_PARAMS_INVALID,
                               "IRS residual history requires a non-negative maxIters");
    }
    const size_t rows = static_cast<size_t>(maxIters) + 1U;
    const size_t columns = static_cast<size_t>(irs_infos::kResidualHistoryColumns);
    if (rows > std::numeric_limits<size_t>::max() / (elementSize * columns))
    {
        return MarkSolveFailed(infos, ACLSOLVER_STATUS_ALLOC_FAILED, "IRS residual history size overflow");
    }
    const size_t elements = rows * columns;
    void* history = std::calloc(elements, elementSize);
    if (history == nullptr)
    {
        return MarkSolveFailed(infos, ACLSOLVER_STATUS_ALLOC_FAILED, "IRS residual history allocation failed");
    }
    infos->residualHistory = history;
    infos->residualHistoryBytes = elements * elementSize;
    infos->residualElementSize = elementSize;
    return ACLSOLVER_STATUS_SUCCESS;
}

// Keep a failed lookup distinct from a successful query for ordinary, unregistered Host memory.
aclsolverStatus_t CheckHostOutput(const void* output)
{
    if (output == nullptr)
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    aclrtPtrAttributes attributes{};
    if (aclrtPointerGetAttributes(output, &attributes) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_INTERNAL_ERROR;
    }
    return attributes.location.type == ACL_MEM_LOCATION_TYPE_DEVICE ? ACLSOLVER_STATUS_INVALID_VALUE
                                                                    : ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t CheckEnvironment()
{
#ifdef OPS_SOLVER_IRS_ASCEND950
    aclrtContext context = nullptr;
    if (aclrtGetCurrentContext(&context) != ACL_SUCCESS || context == nullptr)
    {
        return ReportError(ACLSOLVER_STATUS_NOT_INITIALIZED, "IRS infos require a current ACL context");
    }
    const char* soc = aclrtGetSocName();
    if (soc != nullptr && std::strncmp(soc, "Ascend950", 9) == 0)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
#endif
    return ReportError(ACLSOLVER_STATUS_ARCH_MISMATCH, "IRS infos require Ascend 950");
}

aclsolverStatus_t CheckInfos(aclsolverDnIRSInfos_t infos)
{
    const auto status = CheckEnvironment();
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    if (infos == nullptr)
    {
        return ReportError(ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED, "IRS infos are null");
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t CheckIntOutput(aclsolverDnIRSInfos_t infos, const int* output, const char* message)
{
    const auto status = CheckInfos(infos);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    const auto outputStatus = CheckHostOutput(output);
    if (outputStatus != ACLSOLVER_STATUS_SUCCESS)
    {
        return ReportError(outputStatus, message);
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace

namespace irs_infos
{
size_t ResidualElementSize(aclsolverPrecType_t mainPrecision)
{
    switch (mainPrecision)
    {
        case ACLSOLVER_PREC_R_64F:
        case ACLSOLVER_PREC_C_64F:
            return sizeof(double);
        case ACLSOLVER_PREC_R_32F:
        case ACLSOLVER_PREC_C_32F:
            return sizeof(float);
        default:
            return 0;
    }
}

aclsolverStatus_t BeginSolve(aclsolverDnIRSInfos_t infos, int maxIters, aclsolverPrecType_t mainPrecision)
{
    if (infos == nullptr)
    {
        return ReportError(ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED, "IRS infos are null");
    }
    ResetSolveResult(infos, maxIters);
    if (!infos->residualRequested)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    return PrepareResidualHistory(infos, maxIters, mainPrecision);
}

void CompleteSolve(aclsolverDnIRSInfos_t infos, int niters, int outerNiters)
{
    if (infos == nullptr || infos->state != aclsolverDnIRSInfos::State::Running)
    {
        return;
    }
    infos->niters = niters;
    infos->outerNiters = outerNiters;
    infos->state = aclsolverDnIRSInfos::State::Ready;
    infos->resultStatus = ACLSOLVER_STATUS_SUCCESS;
}

void FailSolve(aclsolverDnIRSInfos_t infos, aclsolverStatus_t status)
{
    if (infos == nullptr || status == ACLSOLVER_STATUS_SUCCESS)
    {
        return;
    }
    ClearResidualHistory(infos);
    infos->niters = 0;
    infos->outerNiters = 0;
    infos->state = aclsolverDnIRSInfos::State::Failed;
    infos->resultStatus = status;
}

aclsolverStatus_t RecordResidual(aclsolverDnIRSInfos_t infos, int outerIndex, int totalIters, double residualNorm)
{
    if (infos == nullptr)
    {
        return ReportError(ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED, "IRS infos are null");
    }
    if (!infos->residualRequested)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    if (infos->state == aclsolverDnIRSInfos::State::Failed)
    {
        return ReportError(infos->resultStatus, "IRS solve failed before residual history was recorded");
    }
    if (infos->state != aclsolverDnIRSInfos::State::Running || infos->residualHistory == nullptr)
    {
        return ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "IRS residual history requires BeginSolve first");
    }
    if (outerIndex < 0 || outerIndex > infos->maxIters)
    {
        return ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "IRS residual history row index is out of range");
    }

    const size_t rows = static_cast<size_t>(infos->maxIters) + 1U;
    const size_t row = static_cast<size_t>(outerIndex);
    if (infos->residualElementSize == sizeof(double))
    {
        auto* history = static_cast<double*>(infos->residualHistory);
        history[row] = static_cast<double>(totalIters);
        history[row + rows] = residualNorm;
        return ACLSOLVER_STATUS_SUCCESS;
    }
    if (infos->residualElementSize == sizeof(float))
    {
        auto* history = static_cast<float*>(infos->residualHistory);
        history[row] = static_cast<float>(totalIters);
        history[row + rows] = static_cast<float>(residualNorm);
        return ACLSOLVER_STATUS_SUCCESS;
    }
    return ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "IRS residual history has an invalid element size");
}
}  // namespace irs_infos

extern "C"
{
    aclsolverStatus_t aclsolverDnIRSInfosCreate(aclsolverDnIRSInfos_t* infos)
    {
        const auto status = CheckEnvironment();
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        const auto outputStatus = CheckHostOutput(infos);
        if (outputStatus != ACLSOLVER_STATUS_SUCCESS)
        {
            return ReportError(outputStatus, "expected a writable Host output for IRS infos");
        }
        if (*infos != nullptr)
        {
            return ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "expected an empty IRS infos handle");
        }
        *infos = new (std::nothrow) aclsolverDnIRSInfos();
        if (*infos == nullptr)
        {
            return ReportError(ACLSOLVER_STATUS_ALLOC_FAILED, "IRS infos allocation failed");
        }
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnIRSInfosDestroy(aclsolverDnIRSInfos_t infos)
    {
#ifdef OPS_SOLVER_IRS_ASCEND950
        // The object owns only Host memory and can outlive its ACL context.
        if (infos == nullptr)
        {
            return ReportError(ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED, "IRS infos are null");
        }
        delete infos;
        return ACLSOLVER_STATUS_SUCCESS;
#else
        (void)infos;
        return CheckEnvironment();
#endif
    }

    aclsolverStatus_t aclsolverDnIRSInfosGetNiters(aclsolverDnIRSInfos_t infos, int* niters)
    {
        const auto status = CheckIntOutput(infos, niters, "expected a Host output for the IRS iteration count");
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        *niters = infos->niters;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnIRSInfosGetOuterNiters(aclsolverDnIRSInfos_t infos, int* outerNiters)
    {
        const auto status =
            CheckIntOutput(infos, outerNiters, "expected a Host output for the IRS outer iteration count");
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        *outerNiters = infos->outerNiters;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnIRSInfosGetMaxIters(aclsolverDnIRSInfos_t infos, int* maxIters)
    {
        const auto status = CheckIntOutput(infos, maxIters, "expected a Host output for the IRS iteration limit");
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        *maxIters = infos->maxIters;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnIRSInfosRequestResidual(aclsolverDnIRSInfos_t infos)
    {
        const auto status = CheckInfos(infos);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        infos->residualRequested = true;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnIRSInfosGetResidualHistory(aclsolverDnIRSInfos_t infos, void** residualHistory)
    {
        const auto status = CheckInfos(infos);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        const auto outputStatus = CheckHostOutput(residualHistory);
        if (outputStatus != ACLSOLVER_STATUS_SUCCESS)
        {
            return ReportError(outputStatus, "expected a Host output for the IRS residual history");
        }
        if (!infos->residualRequested)
        {
            return ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "IRS residual history requires RequestResidual first");
        }
        *residualHistory = infos->residualHistory;
        return ACLSOLVER_STATUS_SUCCESS;
    }
}  // extern "C"
