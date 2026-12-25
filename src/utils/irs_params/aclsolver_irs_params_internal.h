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

#include "cann_ops_solver_common.h"

// Host-only state. The caller configures both precisions before setting tolerances.
struct aclsolverDnIRSParams
{
    aclsolverPrecType_t mainPrecision = ACLSOLVER_PREC_NOT_SET;
    aclsolverPrecType_t lowestPrecision = ACLSOLVER_PREC_NOT_SET;
    aclsolverIRSRefinement_t refinementSolver = ACLSOLVER_IRS_REFINE_NOT_SET;
    bool hasExplicitTol = false;  // An explicit zero differs from an automatic tolerance.
    double tol = 0.0;
    double tolInner = 1e-4;
    int maxIters = 50;
    int maxItersInner = 50;
};
