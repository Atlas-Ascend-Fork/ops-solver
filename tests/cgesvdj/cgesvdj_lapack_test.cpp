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
 * \file cgesvdj_lapack_test.cpp
 * \brief aclsolverDnCgesvdj 与 LAPACK cgesvd 的一致性测试（Ascend 950 / arch35）。
 */

#include "gesvdj_extended_test.h"

namespace
{
using namespace solver_test::gesvdj_test;
using CgesvdjLapack = GesvdjSingleLapackTest<std::complex<float>>;

TEST_P(CgesvdjLapack, MatchesLapackReference) { RunSingleCase<std::complex<float>>(Session(), GetParam()); }

INSTANTIATE_TEST_SUITE_P(L1, CgesvdjLapack, ::testing::ValuesIn(CombinationCases<SingleCase>()));
TEST(CgesvdjLapackContract, InvalidArguments) { CheckInvalidArguments<std::complex<float>>(ContractSession(), false); }
TEST(CgesvdjLapackContract, EmptyMatrices) { CheckEmpty<std::complex<float>>(ContractSession(), false); }

TEST(CgesvdjLapackContract, SubnormalPhase) { CheckSubnormalPhase(ContractSession(), false); }

TEST(CgesvdjLapackContract, ToleranceAndSweepLimit) { CheckTolerance<std::complex<float>>(ContractSession(), false); }

INSTANTIATE_TEST_SUITE_P(Cases, CgesvdjLapack, ::testing::ValuesIn(kSingleCases), SingleCaseName);

TEST(CgesvdjLapackContract, ResidualAndSweepsLifecycle)
{
    RunSingleResidualSweepsTest<std::complex<float>>(ContractSession());
}

TEST(CgesvdjLapackContract, MaxSweepsZeroReportsNonConvergenceInfo)
{
    auto& session = ContractSession();
    RunSingleNonConvergenceTest<std::complex<float>>(session, 4, 4, 0, 0);
    RunSingleNonConvergenceTest<std::complex<float>>(session, 5, 3, 0, 0);
    RunSingleNonConvergenceTest<std::complex<float>>(session, 3, 5, 0, 0);
}

TEST(CgesvdjLapackContract, ValuesOnlyAllowsNullUV)
{
    RunSingleValuesOnlyNullUVTest<std::complex<float>>(ContractSession());
}

TEST(CgesvdjLapackContract, WorkspaceQueryAllowsNullDataAndUnboundStream)
{
    RunWorkspaceQueryContractTest<std::complex<float>>(ContractSession());
}
}  // namespace
