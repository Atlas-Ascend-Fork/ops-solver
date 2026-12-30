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
#include <vector>
#include <gtest/gtest.h>
#include "solver_test/device.h"

namespace
{
using namespace solver_test::device;

TEST(XhetrsBufferSize, Outputs)
{
    Session session(DeviceIdFromEnvironment());
    auto query = [&](size_t* d, size_t* h)
    {
        return aclsolverDnXhetrs_bufferSize(session.Handle(), nullptr, ACLSOLVER_FILL_MODE_UPPER, 3, 2, ACLSOLVER_C_64F,
                                            nullptr, 4, nullptr, ACLSOLVER_C_64F, nullptr, 3, d, h);
    };
    size_t d = 45, h = 44;
    EXPECT_EQ(query(&d, &d), ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(query(nullptr, &h), ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(query(&d, nullptr), ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(d, 45U);
    EXPECT_EQ(h, 44U);
    EXPECT_EQ(query(&d, &h), ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(d, 0U);
    EXPECT_EQ(h, 192U);
}

// A single 2x2 pivot with a purely imaginary off-diagonal distinguishes
// ordinary transpose from conjugate transpose in both orientations.
TEST(Xhetrs, ImaginaryPivot)
{
    using T = std::complex<float>;
    Session session(DeviceIdFromEnvironment());
    constexpr auto type = ACLSOLVER_C_32F;
    const T z(0, 2);
    const T other = std::conj(z);
    const T x(1, 2), y(3, -4), pad(-99);
    for (auto uplo : {ACLSOLVER_FILL_MODE_UPPER, ACLSOLVER_FILL_MODE_LOWER})
    {
        const bool upper = uplo == ACLSOLVER_FILL_MODE_UPPER;
        const std::vector<T> a{T{}, upper ? pad : z, upper ? other : pad, T{}};
        const std::vector<int64_t> pivots(2, upper ? -1 : -2);
        const std::vector<T> b{other * y, z * x, pad, other * x, z * y, pad};
        Buffer fa(sizeof(T) * 4), ip(16), rhs(sizeof(T) * 6), info(sizeof(int));
        UploadVector(fa, a);
        UploadVector(ip, pivots);
        UploadVector(rhs, b);
        UploadVector(info, std::vector<int>{-99});
        ASSERT_EQ(aclsolverDnXhetrs(session.Handle(), nullptr, uplo, 2, 2, type, fa.Get(), 2, ip.As<int64_t>(), type,
                                    rhs.Get(), 3, nullptr, 0, nullptr, 0, info.As<int>()),
                  ACLSOLVER_STATUS_SUCCESS);
        session.Synchronize();
        EXPECT_EQ(DownloadVector<int>(info, 1)[0], 0);
        EXPECT_EQ(DownloadVector<T>(rhs, 6), (std::vector<T>{x, y, pad, y, x, pad}));
        EXPECT_EQ(DownloadVector<T>(fa, 4), a);
        EXPECT_EQ(DownloadVector<int64_t>(ip, 2), pivots);
    }
}
}  // namespace
