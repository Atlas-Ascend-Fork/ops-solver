/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../utils/irs_params/aclsolver_irs_params_checks.h"

extern "C" aclsolverStatus_t aclsolverDnIRSParamsGetMaxIters(aclsolverDnIRSParams_t params, int* maxIters)
{
    const auto status = irs_params::CheckParams(params);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    const auto outputStatus = irs_params::CheckHostOutput(maxIters);
    if (outputStatus != ACLSOLVER_STATUS_SUCCESS)
    {
        return irs_params::ReportError(outputStatus, "expected a Host output for the IRS iteration limit");
    }
    *maxIters = params->maxIters;
    return ACLSOLVER_STATUS_SUCCESS;
}
