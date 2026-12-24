/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <new>

#include "../assert.h"
#include "cann_ops_solver.h"
#include "syevj_info_internal.h"

namespace
{
// Ordinary Host addresses may be unknown to the ACL runtime.
bool IsHostPointer(const void* pointer)
{
    aclrtPtrAttributes attributes{};
    return pointer != nullptr && (aclrtPointerGetAttributes(pointer, &attributes) != ACL_SUCCESS ||
                                  attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE);
}

aclsolverStatus_t CheckSyevjQuery(aclsolverHandle_t handle, aclsolverSyevjInfo_t info, const void* output)
{
    SOLVER_ECHECK(handle != nullptr, "solver handle is null", ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    SOLVER_ECHECK(IsHostPointer(handle) && IsHostPointer(info) && IsHostPointer(output), "invalid Syevj query argument",
                  ACLSOLVER_STATUS_INVALID_VALUE);
    return info->result.status;
}
}  // namespace

extern "C"
{
    aclsolverStatus_t aclsolverDnCreateSyevjInfo(aclsolverSyevjInfo_t* info)
    {
        SOLVER_ECHECK(IsHostPointer(info) && *info == nullptr, "invalid or occupied SyevjInfo output",
                      ACLSOLVER_STATUS_INVALID_VALUE);
        *info = new (std::nothrow) aclsolverSyevjInfo();
        SOLVER_ECHECK(*info != nullptr, "SyevjInfo allocation failed", ACLSOLVER_STATUS_ALLOC_FAILED);
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnDestroySyevjInfo(aclsolverSyevjInfo_t info)
    {
        SOLVER_ECHECK(IsHostPointer(info), "invalid SyevjInfo", ACLSOLVER_STATUS_INVALID_VALUE);
        delete info;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnXsyevjSetTolerance(aclsolverSyevjInfo_t info, double tolerance)
    {
        SOLVER_ECHECK(IsHostPointer(info), "invalid SyevjInfo", ACLSOLVER_STATUS_INVALID_VALUE);
        info->tolerance = tolerance;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnXsyevjSetMaxSweeps(aclsolverSyevjInfo_t info, int maxSweeps)
    {
        SOLVER_ECHECK(IsHostPointer(info) && maxSweeps > 0, "invalid SyevjInfo or maximum sweep count",
                      ACLSOLVER_STATUS_INVALID_VALUE);
        info->maxSweeps = maxSweeps;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnXsyevjSetSortEig(aclsolverSyevjInfo_t info, int sortEig)
    {
        SOLVER_ECHECK(IsHostPointer(info), "invalid SyevjInfo", ACLSOLVER_STATUS_INVALID_VALUE);
        info->sortEig = sortEig != 0;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnXsyevjGetResidual(aclsolverHandle_t handle, aclsolverSyevjInfo_t info,
                                                   double* residual)
    {
        const auto status = CheckSyevjQuery(handle, info, residual);
        if (status == ACLSOLVER_STATUS_SUCCESS)
        {
            *residual = info->result.residual;
        }
        return status;
    }

    aclsolverStatus_t aclsolverDnXsyevjGetSweeps(aclsolverHandle_t handle, aclsolverSyevjInfo_t info,
                                                 int* executedSweeps)
    {
        const auto status = CheckSyevjQuery(handle, info, executedSweeps);
        if (status == ACLSOLVER_STATUS_SUCCESS)
        {
            *executedSweeps = info->result.executedSweeps;
        }
        return status;
    }
}  // extern "C"
