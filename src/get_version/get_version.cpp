/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <climits>
#include <cstdint>

#include "../utils/aclsolver_version_internal.h"
#include "cann_ops_solver.h"

extern "C" aclsolverStatus_t aclsolverGetVersion(int* version)
{
    if (version == nullptr)
    {
        return ReportVersionError(ACLSOLVER_STATUS_INVALID_VALUE, "version output is null");
    }

    // Match the cuSOLVER version encoding. Widen before multiplying to avoid signed overflow.
    constexpr int64_t encoded =
        1000LL * OPS_SOLVER_VERSION_MAJOR + 100LL * OPS_SOLVER_VERSION_MINOR + OPS_SOLVER_VERSION_PATCH;
    if (encoded > INT_MAX)
    {
        return ReportVersionError(ACLSOLVER_STATUS_INTERNAL_ERROR, "library version exceeds INT_MAX");
    }
    *version = static_cast<int>(encoded);
    return ACLSOLVER_STATUS_SUCCESS;
}
