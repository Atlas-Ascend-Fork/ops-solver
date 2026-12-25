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
#include <utility>

#include "irs_params_test.h"

namespace irs_test
{
bool CheckApi(Params params, aclsolverStatus_t expected)
{
    if (expected != kSuccess)
    {
        REQUIRE(aclsolverDnIRSParamsSetMaxIters(params, 25) == expected);
        return true;
    }
    REQUIRE(aclsolverDnIRSParamsSetMaxIters(nullptr, 0) == kMissing);
    REQUIRE(PrepareMaxItersInner(params, 20));

    // Raising the total limit never raises the previously clamped inner limit.
    constexpr std::pair<int, int> limits[] = {{25, 20}, {10, 10}, {30, 10},           {1, 1},
                                              {0, 0},   {-1, -1}, {INT_MIN, INT_MIN}, {INT_MAX, INT_MIN}};
    for (const auto& [total, expectedInner] : limits)
    {
        REQUIRE(aclsolverDnIRSParamsSetMaxIters(params, total) == kSuccess);
        REQUIRE(CheckMaxIters(params, total));
        REQUIRE(params->maxIters == total && params->maxItersInner == expectedInner);
    }
    return true;
}
}  // namespace irs_test
