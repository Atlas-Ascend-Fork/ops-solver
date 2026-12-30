/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
 * an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations under the License.
 */

/*!
 * \file sgesvdj_lapack_test.cpp
 * \brief aclsolverDnSgesvdj 与 LAPACK sgesvd 的一致性测试（Ascend 950 / arch35）。
 */

#include "gesvdj_extended_test.h"

namespace
{
using namespace solver_test::gesvdj_test;
using SgesvdjLapack = GesvdjSingleLapackTest<float>;

TEST_P(SgesvdjLapack, MatchesLapackReference) { RunSingleCase<float>(Session(), GetParam()); }

INSTANTIATE_TEST_SUITE_P(L1, SgesvdjLapack, ::testing::ValuesIn(CombinationCases<SingleCase>()));
TEST(SgesvdjLapackContract, InvalidArguments) { CheckInvalidArguments<float, false>(ContractSession()); }
TEST(SgesvdjLapackContract, EmptyMatrices) { CheckEmpty<float, false>(ContractSession()); }

TEST(SgesvdjLapackContract, ToleranceAndSweepLimit) { CheckTolerance<float, false>(ContractSession()); }

INSTANTIATE_TEST_SUITE_P(Cases, SgesvdjLapack, ::testing::ValuesIn(kSingleCases), SingleCaseName);

TEST(SgesvdjLapackContract, ResidualAndSweepsLifecycle) { RunSingleResidualSweepsTest<float>(ContractSession()); }

TEST(SgesvdjLapackContract, MaxSweepsZeroReportsNonConvergenceInfo)
{
    auto& session = ContractSession();
    RunSingleNonConvergenceTest<float>(session, 4, 4, 0, 0);
    RunSingleNonConvergenceTest<float>(session, 5, 3, 0, 0);
    RunSingleNonConvergenceTest<float>(session, 3, 5, 0, 0);
}

TEST(SgesvdjLapackContract, ValuesOnlyAllowsNullUV) { RunSingleValuesOnlyNullUVTest<float>(ContractSession()); }

TEST(SgesvdjLapackContract, WorkspaceQueryAllowsNullDataAndUnboundStream)
{
    RunWorkspaceQueryContractTest<float>(ContractSession());
}
}  // namespace
