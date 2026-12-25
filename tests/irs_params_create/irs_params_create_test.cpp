/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "irs_params_test.h"

namespace irs_test
{
bool CheckApi(Params params, aclsolverStatus_t expected)
{
    if (expected != kSuccess)
    {
        Params slot = nullptr;
        REQUIRE(aclsolverDnIRSParamsCreate(&slot) == expected && slot == nullptr);
        // Check the output address before inspecting an already populated slot.
        slot = params;
        REQUIRE(aclsolverDnIRSParamsCreate(&slot) == expected && slot == params);
        return true;
    }
    REQUIRE(params->maxIters == 50 && params->maxItersInner == 50);
    REQUIRE(params->refinementSolver == ACLSOLVER_IRS_REFINE_NOT_SET);
    REQUIRE(params->mainPrecision == ACLSOLVER_PREC_NOT_SET && params->lowestPrecision == ACLSOLVER_PREC_NOT_SET);
    REQUIRE(!params->hasExplicitTol && params->tol == 0.0 && params->tolInner == 1e-4);
    REQUIRE(aclsolverDnIRSParamsCreate(nullptr) == ACLSOLVER_STATUS_INVALID_VALUE);
    Params original = params;
    REQUIRE(aclsolverDnIRSParamsCreate(&params) == ACLSOLVER_STATUS_INVALID_VALUE);
    REQUIRE(params == original);
    return true;
}
}  // namespace irs_test
