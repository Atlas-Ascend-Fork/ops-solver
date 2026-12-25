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
        const auto status = aclsolverDnIRSParamsSetSolverPrecisions(params, ACLSOLVER_PREC_R_64F, ACLSOLVER_PREC_R_32F);
        REQUIRE(status == expected);
        return true;
    }
    REQUIRE(aclsolverDnIRSParamsSetSolverPrecisions(nullptr, ACLSOLVER_PREC_R_64F, ACLSOLVER_PREC_R_32F) == kMissing);
    REQUIRE(params->mainPrecision == ACLSOLVER_PREC_NOT_SET && params->lowestPrecision == ACLSOLVER_PREC_NOT_SET);

    // Check parameter storage independently of the precision pairs a solve supports.
    constexpr aclsolverPrecType_t types[] = {
        ACLSOLVER_PREC_R_64F, ACLSOLVER_PREC_R_32F, ACLSOLVER_PREC_R_16F, ACLSOLVER_PREC_R_16BF, ACLSOLVER_PREC_R_TF32,
        ACLSOLVER_PREC_C_64F, ACLSOLVER_PREC_C_32F, ACLSOLVER_PREC_C_16F, ACLSOLVER_PREC_C_16BF, ACLSOLVER_PREC_C_TF32,
    };
    for (auto mainPrecision : types)
    {
        for (auto lowestPrecision : types)
        {
            REQUIRE(aclsolverDnIRSParamsSetSolverPrecisions(params, mainPrecision, lowestPrecision) == kSuccess);
            REQUIRE(params->mainPrecision == mainPrecision && params->lowestPrecision == lowestPrecision);
        }
    }
    return true;
}
}  // namespace irs_test
