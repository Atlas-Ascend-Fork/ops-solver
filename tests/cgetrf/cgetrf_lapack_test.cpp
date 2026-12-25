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
 * \file cgetrf_lapack_test.cpp
 * \brief Cgetrf 与 LAPACK xGETRF 的一致性测试：设备结果必须与 LAPACK 一致。
 *
 * 用例与 tests/sgetrf/sgetrf_lapack_test.cpp 共用，定义在 tests/utils/getrf_lapack_test.h。
 */

#include "getrf_lapack_test.h"

namespace
{
using CgetrfLapack = solver_test::GetrfLapackTest<std::complex<float>>;

TEST_P(CgetrfLapack, MatchesLapackReference) { solver_test::RunGetrfLapackCase<std::complex<float>>(GetParam()); }

INSTANTIATE_TEST_SUITE_P(Cases, CgetrfLapack, ::testing::ValuesIn(solver_test::kGetrfCases),
                         solver_test::GetrfCaseName);

// 执行接口不得接受空句柄。
TEST(CgetrfLapackArguments, FactorizationRejectsNullHandle)
{
    EXPECT_NE(aclsolverCgetrf(nullptr, 4, 4, nullptr, 4, nullptr, nullptr, nullptr), ACLSOLVER_STATUS_SUCCESS);
}
}  // namespace
