/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string_view>

#include "irs_params_test.h"

namespace irs_test
{
#if defined(ACLSOLVER_IRS_MOCK_ACL) && defined(OPS_SOLVER_IRS_ASCEND950)
bool ConfigureMock(std::string_view scenario, aclsolverStatus_t& expected)
{
    if (scenario == "context_error" || scenario == "context_null")
    {
        mockAcl.contextStatus = scenario == "context_error" ? 1 : ACL_SUCCESS;
        mockAcl.context = scenario == "context_null" ? nullptr : &contextToken;
        expected = ACLSOLVER_STATUS_NOT_INITIALIZED;
    }
    else if (scenario == "soc_null" || scenario == "soc_empty" || scenario == "soc_unsupported")
    {
        mockAcl.soc = scenario == "soc_null" ? nullptr : (scenario == "soc_empty" ? "" : "Ascend910B");
        expected = ACLSOLVER_STATUS_ARCH_MISMATCH;
    }
    else if (scenario == "pointer_error")
    {
        mockAcl.pointerStatus = 1;
        expected = ACLSOLVER_STATUS_INTERNAL_ERROR;
    }
    else if (scenario == "pointer_device")
    {
        mockAcl.location = ACL_MEM_LOCATION_TYPE_DEVICE;
        expected = ACLSOLVER_STATUS_INVALID_VALUE;
    }
    else if (scenario == "pointer_unregistered")
    {
        mockAcl.soc = "Ascend950DT";
        mockAcl.location = ACL_MEM_LOCATION_TYPE_UNREGISTERED;
        expected = kSuccess;
    }
    else
    {
        return false;
    }
    return true;
}
#endif

bool RunTest(aclsolverStatus_t expected)
{
    if (expected != kSuccess)
    {
        // Failed context and architecture checks can prevent creation itself.
        aclsolverDnIRSParams params;
        const auto original = params;
        REQUIRE(CheckApi(&params, expected));
        REQUIRE(Unchanged(params, original));
        return true;
    }
    Params params = CreateFixture();
    REQUIRE(params != nullptr);
    const bool passed = CheckApi(params, expected);
#ifdef OPS_SOLVER_IRS_NO_DESTROY
    delete params;
#else
    REQUIRE(aclsolverDnIRSParamsDestroy(params) == kSuccess);
#endif
    return passed;
}
}  // namespace irs_test

#if defined(ACLSOLVER_IRS_MOCK_ACL) && defined(OPS_SOLVER_IRS_ASCEND950)
int main(int argc, char** argv)
{
    auto expected = irs_test::kSuccess;
    if (argc > 2 || (argc == 2 && !irs_test::ConfigureMock(argv[1], expected)))
    {
        return 1;
    }
    return irs_test::RunTest(expected) ? 0 : 1;
}
#else
int main()
{
#ifndef OPS_SOLVER_IRS_ASCEND950
    bool passed = irs_test::RunTest(ACLSOLVER_STATUS_ARCH_MISMATCH);
#ifdef ACLSOLVER_IRS_MOCK_ACL
    passed = passed && mockAcl.calls == 0;
#endif
    return passed ? 0 : 1;
#else
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS)
    {
        aclFinalize();
        return 1;
    }
    const bool passed = irs_test::RunTest(irs_test::kSuccess);
    const auto reset = aclrtResetDevice(0);
    const auto finalized = aclFinalize();
    return passed && reset == ACL_SUCCESS && finalized == ACL_SUCCESS ? 0 : 1;
#endif
}
#endif
