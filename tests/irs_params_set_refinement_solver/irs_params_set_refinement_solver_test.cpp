/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <initializer_list>

#include "irs_params_test.h"

namespace irs_test
{
bool CheckApi(Params params, aclsolverStatus_t expected)
{
    if (expected != kSuccess)
    {
        REQUIRE(aclsolverDnIRSParamsSetRefinementSolver(params, ACLSOLVER_IRS_REFINE_GMRES) == expected);
        return true;
    }
    REQUIRE(aclsolverDnIRSParamsSetRefinementSolver(nullptr, ACLSOLVER_IRS_REFINE_NONE) == kMissing);
    for (auto solver : {ACLSOLVER_IRS_REFINE_NONE, ACLSOLVER_IRS_REFINE_CLASSICAL, ACLSOLVER_IRS_REFINE_CLASSICAL_GMRES,
                        ACLSOLVER_IRS_REFINE_GMRES, ACLSOLVER_IRS_REFINE_GMRES_GMRES,
                        ACLSOLVER_IRS_REFINE_GMRES_NOPCOND, ACLSOLVER_IRS_REFINE_NOT_SET})
    {
        REQUIRE(aclsolverDnIRSParamsSetRefinementSolver(params, solver) == kSuccess);
        REQUIRE(params->refinementSolver == solver);
    }
    REQUIRE(aclsolverDnIRSParamsSetRefinementSolver(params, ACLSOLVER_IRS_REFINE_CLASSICAL) == kSuccess);
    REQUIRE(aclsolverDnIRSParamsSetRefinementSolver(params, static_cast<aclsolverIRSRefinement_t>(0)) == kInvalid);
    REQUIRE(params->refinementSolver == ACLSOLVER_IRS_REFINE_CLASSICAL);
    return true;
}
}  // namespace irs_test
