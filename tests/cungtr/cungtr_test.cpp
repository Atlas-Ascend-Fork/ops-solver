/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <complex>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"

namespace
{
using namespace solver_test::device;
using T = std::complex<float>;
using DeviceT = aclsolverFloatComplex;

TEST(CungtrBufferSize, QueryDoesNotReadDeviceData)
{
    Session session(DeviceIdFromEnvironment());
    int lwork = -1;
    for (int n : {0, 1, 2, 128})
    {
        ASSERT_EQ(aclsolverDnCungtr_bufferSize(session.Handle(), ACLSOLVER_FILL_MODE_UPPER, n, nullptr, n + 1, nullptr,
                                               &lwork),
                  ACLSOLVER_STATUS_SUCCESS);
        EXPECT_EQ(lwork, n > 0 ? n - 1 : 0);
    }
    EXPECT_EQ(aclsolverDnCungtr_bufferSize(session.Handle(), ACLSOLVER_FILL_MODE_LOWER, 5, nullptr, 4, nullptr, &lwork),
              ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(lwork, 127);
}

TEST(Cungtr, ExplicitReflectorAndZeroCoefficient)
{
    Session session(DeviceIdFromEnvironment());
    constexpr int n = 4;
    constexpr int ld = 5;
    Buffer a(ld * n * sizeof(T)), tau((n - 1) * sizeof(T)), work((n - 1) * sizeof(T)), info(sizeof(int));
    for (auto uplo : {ACLSOLVER_FILL_MODE_LOWER, ACLSOLVER_FILL_MODE_UPPER})
    {
        // Only one reflector is active. Every stored tail of the other reflectors is deliberately NaN.
        const bool upper = uplo == ACLSOLVER_FILL_MODE_UPPER;
        const int k = upper ? 0 : n - 2;
        std::vector<T> matrix(ld * n, T{std::numeric_limits<float>::quiet_NaN()});
        std::vector<T> factors(n - 1);
        factors[k] = T{1, -1};
        UploadVector(a, matrix);
        UploadVector(tau, factors);
        UploadVector(info, std::vector<int>{77});
        ASSERT_EQ(aclsolverDnCungtr(session.Handle(), uplo, n, a.As<DeviceT>(), ld, tau.As<DeviceT>(),
                                    work.As<DeviceT>(), n - 1, info.As<int>()),
                  ACLSOLVER_STATUS_SUCCESS);
        session.Synchronize();
        EXPECT_EQ(DownloadVector<int>(info, 1).front(), 0);
        EXPECT_EQ(DownloadVector<T>(tau, n - 1), factors);
        const auto q = DownloadVector<T>(a, ld * n);
        const int pivot = upper ? 0 : n - 1;
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < n; ++i)
            {
                const T expected = i != j ? T{} : (i == pivot ? T{0, 1} : T{1});
                EXPECT_EQ(q[i + j * ld], expected);
            }
            EXPECT_TRUE(std::isnan(std::real(q[n + j * ld])));
        }
    }
}
}  // namespace
