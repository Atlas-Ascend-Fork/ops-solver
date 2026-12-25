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
        REQUIRE(aclsolverDnIRSParamsSetTolInner(params, 1e-5) == expected);
        return true;
    }
    REQUIRE(aclsolverDnIRSParamsSetTolInner(nullptr, 0.0) == kMissing);
    const auto initial = *params;
    REQUIRE(aclsolverDnIRSParamsSetTolInner(params, 1e-5) == ACLSOLVER_STATUS_INVALID_VALUE);
    REQUIRE(Unchanged(*params, initial));
    REQUIRE(PreparePrecisions(params, ACLSOLVER_PREC_C_64F, ACLSOLVER_PREC_C_32F));
    for (double val : kTolerances)
    {
        REQUIRE(aclsolverDnIRSParamsSetTolInner(params, val) == kSuccess);
        REQUIRE(SameTolerance(params->tolInner, val));
        REQUIRE(!params->hasExplicitTol && params->tol == 0.0);
    }
    REQUIRE(PreparePrecisions(params, ACLSOLVER_PREC_C_16F, ACLSOLVER_PREC_C_16F));
    const auto previous = *params;
    REQUIRE(aclsolverDnIRSParamsSetTolInner(params, 0.0) == ACLSOLVER_STATUS_INVALID_VALUE);
    REQUIRE(Unchanged(*params, previous));
    REQUIRE(PreparePrecisions(params, ACLSOLVER_PREC_R_32F, ACLSOLVER_PREC_R_16F));
    REQUIRE(aclsolverDnIRSParamsSetTolInner(params, 1e-5) == kSuccess && params->tolInner == 1e-5);
    return true;
}
}  // namespace irs_test
