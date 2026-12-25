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
        int sentinel = 123;
        REQUIRE(aclsolverDnIRSParamsGetMaxIters(params, &sentinel) == expected && sentinel == 123);
        return true;
    }
    int limit = 123;
    REQUIRE(aclsolverDnIRSParamsGetMaxIters(nullptr, &limit) == kMissing && limit == 123);
    REQUIRE(aclsolverDnIRSParamsGetMaxIters(nullptr, nullptr) == kMissing);
    REQUIRE(aclsolverDnIRSParamsGetMaxIters(params, nullptr) == ACLSOLVER_STATUS_INVALID_VALUE);
    REQUIRE(aclsolverDnIRSParamsGetMaxIters(params, &limit) == kSuccess && limit == 50);
    REQUIRE(PrepareMaxIters(params, 30));
    REQUIRE(PrepareMaxItersInner(params, 10));
    REQUIRE(aclsolverDnIRSParamsGetMaxIters(params, &limit) == kSuccess && limit == 30);
    REQUIRE(params->maxIters == 30 && params->maxItersInner == 10);
    return true;
}
}  // namespace irs_test
