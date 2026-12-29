/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <climits>
#include <complex>
#include <memory>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"

namespace
{
using namespace solver_test::device;
using T = std::complex<float>;
using DeviceT = aclsolverFloatComplex;
constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;

class CungtrBoundary : public ::testing::Test
{
   public:
    static void SetUpTestSuite() { session_ = std::make_unique<Session>(DeviceIdFromEnvironment()); }
    static void TearDownTestSuite() { session_.reset(); }

   protected:
    void SetUp() override
    {
        UploadVector(matrix_, original_);
        UploadVector(factors_, coefficients_);
        UploadVector(info_, std::vector<int>{pending});
    }

    void CheckQuery(aclsolverStatus_t expected)
    {
        int size = pending;
        EXPECT_EQ(aclsolverDnCungtr_bufferSize(handle_, uplo_, n_, a_, lda_, tau_, &size), expected);
        EXPECT_EQ(size, expected == ACLSOLVER_STATUS_SUCCESS ? (n_ > 0 ? n_ - 1 : 0) : pending);
    }

    void CheckCall(aclsolverStatus_t expected, int result)
    {
        EXPECT_EQ(aclsolverDnCungtr(handle_, uplo_, n_, a_, lda_, tau_, scratch_, lwork_, out_), expected);
        session_->Synchronize();
        EXPECT_EQ(DownloadVector<int>(info_, 1).front(), result);
        EXPECT_EQ(DownloadVector<T>(matrix_, original_.size()), original_);
        EXPECT_EQ(DownloadVector<T>(factors_, coefficients_.size()), coefficients_);
    }

    static void CheckPermutation(const std::vector<T>& data, int n, int first, int last, int shared, T phase)
    {
        // The two noncommuting reflectors map shared -> first -> last -> shared.
        std::vector<int> rows(n);
        std::iota(rows.begin(), rows.end(), 0);
        rows[shared] = first;
        rows[first] = last;
        rows[last] = shared;
        std::vector<T> weights(n, T{1});
        weights[shared] = -std::conj(phase);
        weights[last] = -phase;
        const int ld = n + 1;
        std::vector<T> expected(ld);
        expected[n] = T{-77};
        for (int col = 0; col < n; ++col)
        {
            expected[rows[col]] = weights[col];
            const bool matches = std::equal(expected.begin(), expected.end(), data.begin() + col * ld);
            ASSERT_TRUE(matches) << "column " << col;
            expected[rows[col]] = T{};
        }
    }

    void CheckCacheBoundary(int n, aclsolverFillMode_t uplo)
    {
        constexpr int cached = 4096;
        const bool upper = uplo == ACLSOLVER_FILL_MODE_UPPER;
        const int ld = n + 1;
        const int first = upper ? cached - 1 : n - cached;
        const int last = upper ? n - 2 : 1;
        const int shared = upper ? 0 : n - 1;
        const T phase{0, 1};
        std::vector<T> data(ld * n), tau(n - 1);
        for (int col = 0; col < n; ++col)
        {
            data[col * ld + n] = T{-77};
        }
        // The last cached panel and the first uncached panel each exchange a pivot with the same row.
        for (int pivot : {first, last})
        {
            tau[upper ? pivot : pivot - 1] = T{1};
            data[(upper ? pivot + 1 : pivot - 1) * ld + shared] = phase;
        }
        Buffer matrix(data.size() * sizeof(T)), factors(tau.size() * sizeof(T)), work(tau.size() * sizeof(T));
        UploadVector(matrix, data);
        UploadVector(factors, tau);
        const auto result = aclsolverDnCungtr(handle_, uplo, n, matrix.As<DeviceT>(), ld, factors.As<DeviceT>(),
                                              work.As<DeviceT>(), n - 1, out_);
        ASSERT_EQ(result, ACLSOLVER_STATUS_SUCCESS);
        session_->Synchronize();
        const auto info = DownloadVector<int>(info_, 1);
        const auto actualTau = DownloadVector<T>(factors, tau.size());
        EXPECT_EQ(info.front(), 0);
        EXPECT_EQ(actualTau, tau);
        matrix.Download(data.data(), matrix.Bytes());
        CheckPermutation(data, n, first, last, shared, phase);
    }

    static constexpr int pending = 91;
    inline static std::unique_ptr<Session> session_;
    const std::vector<T> original_ = std::vector<T>(9, T{3});
    const std::vector<T> coefficients_ = std::vector<T>(2, T{1});
    Buffer matrix_{9 * sizeof(T)}, factors_{2 * sizeof(T)}, work_{2 * sizeof(T)}, info_{sizeof(int)};
    aclsolverHandle_t handle_ = session_->Handle();
    aclsolverFillMode_t uplo_ = ACLSOLVER_FILL_MODE_LOWER;
    int n_ = 3;
    int lda_ = 3;
    int lwork_ = 2;
    DeviceT* a_ = matrix_.As<DeviceT>();
    const DeviceT* tau_ = factors_.As<DeviceT>();
    DeviceT* scratch_ = work_.As<DeviceT>();
    int* out_ = info_.As<int>();
};

TEST_F(CungtrBoundary, Parallel_CacheLower) { CheckCacheBoundary(4098, ACLSOLVER_FILL_MODE_LOWER); }

TEST_F(CungtrBoundary, Parallel_CacheUpper) { CheckCacheBoundary(4099, ACLSOLVER_FILL_MODE_UPPER); }

TEST_F(CungtrBoundary, L0_Empty)
{
    n_ = 0;
    lda_ = 1;
    lwork_ = 0;
    a_ = nullptr;
    tau_ = nullptr;
    scratch_ = nullptr;
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    CheckCall(ACLSOLVER_STATUS_SUCCESS, 0);
}

TEST_F(CungtrBoundary, L1_EmptyPadded)
{
    uplo_ = ACLSOLVER_FILL_MODE_UPPER;
    n_ = 0;
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    CheckCall(ACLSOLVER_STATUS_SUCCESS, 0);
}

TEST_F(CungtrBoundary, L2_NullHandle)
{
    handle_ = nullptr;
    CheckQuery(ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    CheckCall(ACLSOLVER_STATUS_HANDLE_IS_NULLPTR, pending);
}

TEST_F(CungtrBoundary, L2_NegativeOrder)
{
    n_ = -1;
    CheckQuery(INVALID);
    CheckCall(INVALID, -2);
}

TEST_F(CungtrBoundary, L2_EmptyWithZeroStride)
{
    n_ = 0;
    lda_ = 0;
    CheckQuery(INVALID);
    CheckCall(INVALID, -4);
}

TEST_F(CungtrBoundary, L2_ColumnSpanOverflow)
{
    n_ = INT_MAX;
    lda_ = INT_MAX;
    CheckQuery(INVALID);
    CheckCall(INVALID, -4);
}

TEST_F(CungtrBoundary, L2_MissingMatrix)
{
    a_ = nullptr;
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    CheckCall(INVALID, -3);
}

TEST_F(CungtrBoundary, L2_MissingTau)
{
    tau_ = nullptr;
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    CheckCall(INVALID, -5);
}

TEST_F(CungtrBoundary, L2_MissingWorkspace)
{
    scratch_ = nullptr;
    CheckCall(INVALID, -6);
}

TEST_F(CungtrBoundary, L2_ShortWorkspace)
{
    lwork_ = 1;
    CheckCall(INVALID, -7);
}

TEST_F(CungtrBoundary, L2_TauInMatrix)
{
    tau_ = a_;
    CheckCall(INVALID, -5);
}

TEST_F(CungtrBoundary, L2_WorkInMatrix)
{
    scratch_ = a_;
    CheckCall(INVALID, -6);
}

TEST_F(CungtrBoundary, L2_WorkInTau)
{
    scratch_ = factors_.As<DeviceT>();
    CheckCall(INVALID, -6);
}

TEST_F(CungtrBoundary, L2_InfoInMatrix)
{
    out_ = matrix_.As<int>();
    CheckCall(INVALID, pending);
}

TEST_F(CungtrBoundary, L2_InfoInTau)
{
    out_ = factors_.As<int>();
    CheckCall(INVALID, pending);
}

TEST_F(CungtrBoundary, L2_HostInfo)
{
    int hostInfo = pending;
    out_ = &hostInfo;
    CheckCall(INVALID, pending);
    EXPECT_EQ(hostInfo, pending);
}

TEST_F(CungtrBoundary, L2_ShortStride)
{
    lda_ = n_ - 1;
    CheckQuery(INVALID);
    CheckCall(INVALID, -4);
}

TEST_F(CungtrBoundary, L2_NegativeWorkspace)
{
    lwork_ = -1;
    CheckCall(INVALID, -7);
}

TEST_F(CungtrBoundary, L2_TauInPadding)
{
    n_ = 2;
    lda_ = 4;
    tau_ = a_ + n_;
    CheckCall(INVALID, -5);
}

TEST_F(CungtrBoundary, L2_MissingInfo)
{
    out_ = nullptr;
    CheckCall(INVALID, pending);
}

TEST_F(CungtrBoundary, L2_InfoInWorkspace)
{
    UploadVector(work_, coefficients_);
    out_ = work_.As<int>();
    CheckCall(INVALID, pending);
    EXPECT_EQ(DownloadVector<T>(work_, coefficients_.size()), coefficients_);
}

TEST_F(CungtrBoundary, L2_DeviceSizeOutput)
{
    EXPECT_EQ(aclsolverDnCungtr_bufferSize(handle_, uplo_, n_, a_, lda_, tau_, out_), INVALID);
    EXPECT_EQ(DownloadVector<int>(info_, 1).front(), pending);
}
}  // namespace
