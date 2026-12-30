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
 * \file cgesvdj_batched_lapack_test.cpp
 * \brief aclsolverDnCgesvdjBatched 与 LAPACK cgesvd 的逐批一致性测试（Ascend 950 / arch35）。
 */

#include "gesvdj_extended_test.h"

namespace
{
using namespace solver_test::gesvdj_test;
using CgesvdjBatchedLapack = GesvdjBatchedLapackTest<std::complex<float>>;

TEST_P(CgesvdjBatchedLapack, MatchesLapackReference) { RunBatchedCase<std::complex<float>>(Session(), GetParam()); }

INSTANTIATE_TEST_SUITE_P(L1, CgesvdjBatchedLapack, ::testing::ValuesIn(CombinationCases<BatchedCase>()));
TEST(CgesvdjBatchedLapackContract, InvalidArguments)
{
    CheckInvalidArguments<std::complex<float>, true>(ContractSession());
}
TEST(CgesvdjBatchedLapackContract, EmptyMatrices) { CheckEmpty<std::complex<float>, true>(ContractSession()); }

TEST(CgesvdjBatchedLapackContract, SubnormalPhase) { CheckSubnormalPhase<true>(ContractSession()); }

TEST(CgesvdjBatchedLapackContract, ToleranceAndSweepLimit)
{
    CheckTolerance<std::complex<float>, true>(ContractSession());
}

INSTANTIATE_TEST_SUITE_P(Cases, CgesvdjBatchedLapack, ::testing::ValuesIn(kBatchedCases), BatchedCaseName);

TEST(CgesvdjBatchedLapackContract, ZeroBatchSizeSkipsBuffersAndDisablesResultQuery)
{
    RunBatchedZeroBatchTest<std::complex<float>>(ContractSession());
}

TEST(CgesvdjBatchedLapackContract, PerMatrixInfoOnPartialConvergence)
{
    RunBatchedPerMatrixInfoTest<std::complex<float>>(ContractSession());
}

TEST(CgesvdjBatchedLapackContract, WorkspaceScalesWithBatchSize)
{
    RunBatchedWorkspaceScalingTest<std::complex<float>>(ContractSession());
}
}  // namespace
