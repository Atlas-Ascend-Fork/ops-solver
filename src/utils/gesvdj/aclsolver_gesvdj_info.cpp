/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclsolver_gesvdj_info.cpp
 * \brief Jacobi SVD configuration and result queries.
 */

#include <new>

#include "aclsolver_gesvdj_info_internal.h"
#include "../assert.h"
#include "cann_ops_solver.h"

namespace
{
inline bool IsHostPointer(const void* pointer)
{
    if (pointer == nullptr)
    {
        return false;
    }
    // Ordinary host addresses may be unknown to the runtime.
    aclrtPtrAttributes attributes{};
    return aclrtPointerGetAttributes(pointer, &attributes) != ACL_SUCCESS ||
           attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE;
}

template <class T>
aclsolverStatus_t Query(aclsolverHandle_t handle, aclsolverGesvdjInfo_t info, T* out,
                        T aclsolverGesvdjInfo::Result::*field)
{
    SOLVER_ECHECK(handle != nullptr, "solver handle is null", ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    SOLVER_ECHECK(IsHostPointer(handle), "solver handle points to device memory", ACLSOLVER_STATUS_INVALID_VALUE);
    SOLVER_ECHECK(IsHostPointer(info) && IsHostPointer(out), "invalid GesvdjInfo or query output",
                  ACLSOLVER_STATUS_INVALID_VALUE);
    SOLVER_ECHECK(info->result.state != aclsolverGesvdjInfo::State::Batched,
                  "batched Jacobi SVD results cannot be queried", ACLSOLVER_STATUS_NOT_SUPPORTED);
    *out = info->result.state == aclsolverGesvdjInfo::State::Empty ? T{} : info->result.*field;
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace

extern "C"
{
    aclsolverStatus_t aclsolverDnCreateGesvdjInfo(aclsolverGesvdjInfo_t* info)
    {
        SOLVER_ECHECK(IsHostPointer(info) && *info == nullptr, "invalid or non-empty GesvdjInfo output",
                      ACLSOLVER_STATUS_INVALID_VALUE);
        *info = new (std::nothrow) aclsolverGesvdjInfo{};
        SOLVER_ECHECK(*info != nullptr, "GesvdjInfo allocation failed", ACLSOLVER_STATUS_ALLOC_FAILED);
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnDestroyGesvdjInfo(aclsolverGesvdjInfo_t info)
    {
        if (info == nullptr)
        {
            return ACLSOLVER_STATUS_SUCCESS;
        }
        SOLVER_ECHECK(IsHostPointer(info), "invalid GesvdjInfo pointer", ACLSOLVER_STATUS_INVALID_VALUE);
        delete info;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnXgesvdjSetTolerance(aclsolverGesvdjInfo_t info, double tolerance)
    {
        SOLVER_ECHECK(IsHostPointer(info), "invalid GesvdjInfo pointer", ACLSOLVER_STATUS_INVALID_VALUE);
        info->tolerance = tolerance;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnXgesvdjSetMaxSweeps(aclsolverGesvdjInfo_t info, int maxSweeps)
    {
        SOLVER_ECHECK(IsHostPointer(info), "invalid GesvdjInfo pointer", ACLSOLVER_STATUS_INVALID_VALUE);
        info->maxSweeps = maxSweeps;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnXgesvdjSetSortEig(aclsolverGesvdjInfo_t info, int sortEig)
    {
        SOLVER_ECHECK(IsHostPointer(info), "invalid GesvdjInfo pointer", ACLSOLVER_STATUS_INVALID_VALUE);
        info->sortEig = sortEig;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnXgesvdjGetResidual(aclsolverHandle_t handle, aclsolverGesvdjInfo_t info,
                                                    double* residual)
    {
        return Query(handle, info, residual, &aclsolverGesvdjInfo::Result::residual);
    }

    aclsolverStatus_t aclsolverDnXgesvdjGetSweeps(aclsolverHandle_t handle, aclsolverGesvdjInfo_t info, int* sweeps)
    {
        return Query(handle, info, sweeps, &aclsolverGesvdjInfo::Result::sweeps);
    }

}  // extern "C"
