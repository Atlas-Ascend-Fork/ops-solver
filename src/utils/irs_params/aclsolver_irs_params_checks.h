/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdio>
#include <cstring>

#include "aclsolver_irs_params_internal.h"
#include "cann_ops_solver.h"

namespace irs_params
{
inline aclsolverStatus_t ReportError(aclsolverStatus_t status, const char* message)
{
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "[ERROR] %s | Return value: %d\n", message, static_cast<int>(status));
        std::fflush(stderr);
    }
    return status;
}

// Keep a failed lookup distinct from a successful query for ordinary, unregistered Host memory.
inline aclsolverStatus_t CheckHostOutput(const void* output)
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

inline aclsolverStatus_t CheckEnvironment()
{
#ifdef OPS_SOLVER_IRS_ASCEND950
    aclrtContext context = nullptr;
    if (aclrtGetCurrentContext(&context) != ACL_SUCCESS || context == nullptr)
    {
        return ReportError(ACLSOLVER_STATUS_NOT_INITIALIZED, "IRS requires a current ACL context");
    }
    const char* soc = aclrtGetSocName();
    if (soc != nullptr && std::strncmp(soc, "Ascend950", 9) == 0)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
#endif
    return ReportError(ACLSOLVER_STATUS_ARCH_MISMATCH, "IRS parameters require Ascend 950");
}

inline aclsolverStatus_t CheckParams(aclsolverDnIRSParams_t params)
{
    const auto status = CheckEnvironment();
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    if (params == nullptr)
    {
        return ReportError(ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED, "IRS parameters are null");
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

inline aclsolverStatus_t CheckToleranceParams(aclsolverDnIRSParams_t params)
{
    const auto status = CheckParams(params);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    switch (params->mainPrecision)
    {
        case ACLSOLVER_PREC_R_64F:
        case ACLSOLVER_PREC_R_32F:
        case ACLSOLVER_PREC_C_64F:
        case ACLSOLVER_PREC_C_32F:
            return ACLSOLVER_STATUS_SUCCESS;
        default:
            return ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "IRS tolerance requires a 32F or 64F main precision");
    }
}
}  // namespace irs_params
