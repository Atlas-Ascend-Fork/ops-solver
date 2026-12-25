/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sgetrf_lapack_test.cpp
 * \brief Sgetrf 与 LAPACK xGETRF 的一致性测试：设备结果必须与 LAPACK 一致。
 *
 * 用例与 tests/cgetrf/cgetrf_lapack_test.cpp 共用，定义在 tests/utils/getrf_lapack_test.h。
 */

#include "getrf_lapack_test.h"

namespace
{
using SgetrfLapack = solver_test::GetrfLapackTest<float>;

TEST_P(SgetrfLapack, MatchesLapackReference) { solver_test::RunGetrfLapackCase<float>(GetParam()); }

INSTANTIATE_TEST_SUITE_P(Cases, SgetrfLapack, ::testing::ValuesIn(solver_test::kGetrfCases),
                         solver_test::GetrfCaseName);

// 工作区查询接口的参数检查。这些检查只涉及主机侧逻辑，结果与矩阵内容无关。
TEST(SgetrfLapackArguments, WorkspaceQueryRejectsInvalidArguments)
{
    solver_test::device::Session session(solver_test::device::DeviceIdFromEnvironment());
    float* nullMatrix = nullptr;
    int workspaceSize = -1;
    EXPECT_EQ(aclsolverSgetrf_bufferSize(nullptr, 4, 4, nullMatrix, 4, &workspaceSize),
              ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(aclsolverSgetrf_bufferSize(session.Handle(), -1, 4, nullMatrix, 4, &workspaceSize),
              ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsolverSgetrf_bufferSize(session.Handle(), 4, 4, nullMatrix, 3, &workspaceSize),
              ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsolverSgetrf_bufferSize(session.Handle(), 4, 4, nullMatrix, 4, nullptr),
              ACLSOLVER_STATUS_INVALID_VALUE);
}

// 空问题的查询：工作区大小为 0。
TEST(SgetrfLapackArguments, WorkspaceQueryOfEmptyProblemIsZero)
{
    solver_test::device::Session session(solver_test::device::DeviceIdFromEnvironment());
    int workspaceSize = -1;
    EXPECT_EQ(aclsolverSgetrf_bufferSize(session.Handle(), 0, 0, nullptr, 1, &workspaceSize), ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(workspaceSize, 0);
}

// 执行接口不得接受空句柄。
TEST(SgetrfLapackArguments, FactorizationRejectsNullHandle)
{
    EXPECT_NE(aclsolverSgetrf(nullptr, 4, 4, nullptr, 4, nullptr, nullptr, nullptr), ACLSOLVER_STATUS_SUCCESS);
}
}  // namespace
