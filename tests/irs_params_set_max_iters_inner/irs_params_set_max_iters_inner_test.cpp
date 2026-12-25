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
#include <initializer_list>

#include "irs_params_test.h"

namespace irs_test
{
bool CheckApi(Params params, aclsolverStatus_t expected)
{
    if (expected != kSuccess)
    {
        REQUIRE(aclsolverDnIRSParamsSetMaxItersInner(params, 10) == expected);
        return true;
    }
    REQUIRE(aclsolverDnIRSParamsSetMaxItersInner(nullptr, 0) == kMissing);
    REQUIRE(PrepareMaxIters(params, 30));
    for (int inner : {INT_MIN, -1, 0, 30, 1})
    {
        REQUIRE(aclsolverDnIRSParamsSetMaxItersInner(params, inner) == kSuccess);
        REQUIRE(params->maxItersInner == inner && params->maxIters == 30);
    }
    REQUIRE(aclsolverDnIRSParamsSetMaxItersInner(params, 31) == kInvalid);
    REQUIRE(params->maxItersInner == 1 && params->maxIters == 30);

    REQUIRE(PrepareMaxIters(params, -1));
    REQUIRE(aclsolverDnIRSParamsSetMaxItersInner(params, -1) == kSuccess);
    REQUIRE(aclsolverDnIRSParamsSetMaxItersInner(params, 0) == kInvalid);
    REQUIRE(params->maxItersInner == -1 && params->maxIters == -1);
    REQUIRE(PrepareMaxIters(params, INT_MAX));
    REQUIRE(aclsolverDnIRSParamsSetMaxItersInner(params, INT_MAX) == kSuccess);
    REQUIRE(params->maxItersInner == INT_MAX && params->maxIters == INT_MAX);
    return true;
}
}  // namespace irs_test
