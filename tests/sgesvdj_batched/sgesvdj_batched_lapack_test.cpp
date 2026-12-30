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
 * \file sgesvdj_batched_lapack_test.cpp
 * \brief aclsolverDnSgesvdjBatched 与 LAPACK sgesvd 的逐批一致性测试（Ascend 950 / arch35）。
 */

#include "gesvdj_extended_test.h"

namespace
{
using namespace solver_test::gesvdj_test;
using SgesvdjBatchedLapack = GesvdjBatchedLapackTest<float>;

TEST_P(SgesvdjBatchedLapack, MatchesLapackReference) { RunBatchedCase<float>(Session(), GetParam()); }

INSTANTIATE_TEST_SUITE_P(L1, SgesvdjBatchedLapack, ::testing::ValuesIn(CombinationCases<BatchedCase>()));
TEST(SgesvdjBatchedLapackContract, InvalidArguments) { CheckInvalidArguments<float, true>(ContractSession()); }
TEST(SgesvdjBatchedLapackContract, EmptyMatrices) { CheckEmpty<float, true>(ContractSession()); }

TEST(SgesvdjBatchedLapackContract, ToleranceAndSweepLimit) { CheckTolerance<float, true>(ContractSession()); }

INSTANTIATE_TEST_SUITE_P(Cases, SgesvdjBatchedLapack, ::testing::ValuesIn(kBatchedCases), BatchedCaseName);

TEST(SgesvdjBatchedLapackContract, ZeroBatchSizeSkipsBuffersAndDisablesResultQuery)
{
    RunBatchedZeroBatchTest<float>(ContractSession());
}

TEST(SgesvdjBatchedLapackContract, PerMatrixInfoOnPartialConvergence)
{
    RunBatchedPerMatrixInfoTest<float>(ContractSession());
}

TEST(SgesvdjBatchedLapackContract, WorkspaceScalesWithBatchSize)
{
    RunBatchedWorkspaceScalingTest<float>(ContractSession());
}
}  // namespace
