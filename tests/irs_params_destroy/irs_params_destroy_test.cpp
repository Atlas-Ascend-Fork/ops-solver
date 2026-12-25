/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>

#include "irs_params_test.h"

namespace irs_test
{
bool CheckApi(Params params, aclsolverStatus_t expected)
{
    if (expected != kSuccess)
    {
#ifdef ACLSOLVER_IRS_MOCK_ACL
        // Create under a valid context, then restore the simulated runtime failure.
        const auto unavailable = mockAcl;
        mockAcl = {};
        Params created = nullptr;
        const auto createStatus = aclsolverDnIRSParamsCreate(&created);
        if (createStatus == kSuccess)
        {
            REQUIRE(created != nullptr);
            mockAcl = unavailable;
            int limit = -1;
            REQUIRE(aclsolverDnIRSParamsGetMaxIters(created, &limit) == expected);
            const auto calls = mockAcl.calls;
            REQUIRE(aclsolverDnIRSParamsDestroy(created) == kSuccess);
            REQUIRE(aclsolverDnIRSParamsDestroy(nullptr) == kMissing);
            REQUIRE(mockAcl.calls == calls);
            return true;
        }
        REQUIRE(createStatus == ACLSOLVER_STATUS_ARCH_MISMATCH && created == nullptr && mockAcl.calls == 0);
#endif
        // Unsupported builds must reject both empty and non-empty handles without freeing them.
        REQUIRE(expected == ACLSOLVER_STATUS_ARCH_MISMATCH);
        REQUIRE(aclsolverDnIRSParamsDestroy(nullptr) == expected);
        auto owner = std::make_unique<aclsolverDnIRSParams>();
        const auto status = aclsolverDnIRSParamsDestroy(owner.get());
        if (status == kSuccess)
        {
            owner.release();
        }
        REQUIRE(status == expected);
        REQUIRE(Unchanged(*owner, *params));
        return true;
    }
    REQUIRE(aclsolverDnIRSParamsDestroy(nullptr) == kMissing);
    // Releasing a second object must not change the first object's configuration.
    Params other = CreateFixture();
    REQUIRE(other && other != params);
    REQUIRE(PrepareMaxIters(other, 3));
    REQUIRE(aclsolverDnIRSParamsDestroy(other) == kSuccess);
    REQUIRE(CheckMaxIters(params, 50));
    return true;
}
}  // namespace irs_test
