/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../common/bunch_kaufman/reference.h"
namespace
{
using namespace bk_test;

// LP64 LAPACK with the trailing CHARACTER length of the GNU Fortran ABI.
static_assert(sizeof(int) == 4);
extern "C"
{
    void ssytrf_(const char*, int*, float*, int*, int*, float*, int*, int*, size_t);
    void ssytrs_(const char*, int*, int*, const float*, int*, const int*, float*, int*, int*, size_t);
    void dsytrf_(const char*, int*, double*, int*, int*, double*, int*, int*, size_t);
    void dsytrs_(const char*, int*, int*, const double*, int*, const int*, double*, int*, int*, size_t);
    void csytrf_(const char*, int*, C*, int*, int*, C*, int*, int*, size_t);
    void csytrs_(const char*, int*, int*, const C*, int*, const int*, C*, int*, int*, size_t);
    void zsytrf_(const char*, int*, Z*, int*, int*, Z*, int*, int*, size_t);
    void zsytrs_(const char*, int*, int*, const Z*, int*, const int*, Z*, int*, int*, size_t);
}

void Execute(aclsolverHandle_t handle, const MatrixCase& m, aclsolverDataType_t type, const void* a, int lda,
             const int64_t* pivots, void* b, int ldb, size_t expected, int* info)
{
    size_t d = 44, h = 33;
    ASSERT_EQ(aclsolverDnXsytrs_bufferSize(handle, m.Uplo(), m.n, m.nrhs, type, a, lda, pivots, type, b, ldb, &d, &h),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(d, 0U);
    ASSERT_EQ(h, expected);
    std::vector<double> host(h / sizeof(double));
    ASSERT_EQ(aclsolverDnXsytrs(handle, m.Uplo(), m.n, m.nrhs, type, a, lda, pivots, type, b, ldb, nullptr, d,
                                host.data(), h, info),
              ACLSOLVER_STATUS_SUCCESS);
}

class SytrsLapack : public ::testing::TestWithParam<MatrixCase>
{
   public:
    static void SetUpTestSuite() { session = std::make_unique<Session>(DeviceIdFromEnvironment()); }
    static void TearDownTestSuite() { session.reset(); }

   protected:
    inline static std::unique_ptr<Session> session;
};

TEST_P(SytrsLapack, Solve)
{
    const auto& m = GetParam();
    switch (m.type)
    {
        case 'S':
            bk_test::Run<false, float>(*session, m, ssytrf_, ssytrs_, ACLSOLVER_R_32F, Execute);
            break;
        case 'D':
            bk_test::Run<false, double>(*session, m, dsytrf_, dsytrs_, ACLSOLVER_R_64F, Execute);
            break;
        case 'C':
            bk_test::Run<false, C>(*session, m, csytrf_, csytrs_, ACLSOLVER_C_32F, Execute);
            break;
        case 'Z':
            bk_test::Run<false, Z>(*session, m, zsytrf_, zsytrs_, ACLSOLVER_C_64F, Execute);
            break;
        default:
            FAIL();
    }
}

#include "st/xsytrs_cases.inc"
}  // namespace
