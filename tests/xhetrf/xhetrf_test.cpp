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
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"

namespace
{
using namespace solver_test::device;
constexpr auto kSuccess = ACLSOLVER_STATUS_SUCCESS;
constexpr auto kLower = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto kUpper = ACLSOLVER_FILL_MODE_UPPER;

template <class T>
constexpr aclsolverDataType_t MatrixType()
{
    return std::is_same_v<T, std::complex<float>> ? ACLSOLVER_C_32F : ACLSOLVER_C_64F;
}

template <class T>
T Entry(double real, double imag)
{
    using Real = typename T::value_type;
    return T(static_cast<Real>(real), static_cast<Real>(imag));
}

struct Params
{
    aclsolverParams_t value = nullptr;
    Params() { Require(aclsolverDnCreateParams(&value), "aclsolverDnCreateParams"); }
    ~Params() { (void)aclsolverDnDestroyParams(value); }
    Params(const Params&) = delete;
    Params& operator=(const Params&) = delete;
};

// Add L * D * L^H for one Hermitian pivot block.
template <class T, class At>
void AddPivotBlock(std::vector<T>& a, int n, int k, int end, const At& at)
{
    const auto l = [&](int i, int j) { return i > end ? at(i, j) : T(i == j); };
    for (int j = k; j < n; ++j)
    {
        for (int i = k; i < n; ++i)
        {
            for (int col = k; col <= end; ++col)
            {
                for (int row = k; row <= end; ++row)
                {
                    const T d = row >= col ? at(row, col) : std::conj(at(col, row));
                    a[i + j * n] += l(i, row) * d * std::conj(l(j, col));
                }
            }
        }
    }
}

// Reverse one elimination step at a time. In upper mode reversing the indices
// turns the stored U into a lower triangular factor.
template <class T>
void CheckFactors(const std::vector<T>& original, const std::vector<T>& factor, const std::vector<int64_t>& pivots,
                  int n, int lda, bool upper)
{
    const auto index = [=](int i) { return upper ? n - 1 - i : i; };
    const auto at = [&](int i, int j) { return factor[index(i) + index(j) * lda]; };
    std::vector<T> a(n * n);
    for (int end = n - 1; end >= 0;)
    {
        const int64_t pivot = pivots.empty() ? index(end) + 1 : pivots[index(end)];
        ASSERT_NE(pivot, 0);
        ASSERT_GE(pivot, -n);
        ASSERT_LE(pivot, n);
        const int k = pivot < 0 ? end - 1 : end;
        ASSERT_GE(k, 0);
        if (k != end)
        {
            ASSERT_EQ(pivots[index(k)], pivot);
        }
        const int swap = index(static_cast<int>(std::abs(pivot)) - 1);
        ASSERT_GE(swap, end);
        AddPivotBlock(a, n, k, end, at);
        for (int j = k; j < n; ++j)
        {
            std::swap(a[end + j * n], a[swap + j * n]);
        }
        for (int i = k; i < n; ++i)
        {
            std::swap(a[i + end * n], a[i + swap * n]);
        }
        end = k - 1;
    }
    using Real = decltype(std::abs(T{}));
    const auto tol = 64 * n * std::numeric_limits<Real>::epsilon();
    for (int j = 0; j < n; ++j)
    {
        for (int i = j; i < n; ++i)
        {
            const T input = original[index(i) + index(j) * lda];
            const T expected = i == j ? T(input.real()) : input;
            ASSERT_LE(std::abs(a[i + j * n] - expected), tol * std::max(Real{1}, std::abs(expected))) << i << ", " << j;
        }
        for (int i = n; i < lda; ++i)
        {
            ASSERT_EQ(factor[i + j * lda], original[i + j * lda]);
        }
    }
}

enum class Case
{
    NoPivot,
    Swap,
    TwoByTwo,
    Singular,
    Dense
};

template <class T, class Index>
std::vector<T> MakeInput(int n, int lda, Case which, const Index& index)
{
    std::vector<T> input(lda * n, T{91});
    auto entry = [&](int i, int j) -> T& { return input[index(i) + index(j) * lda]; };
    for (int j = 0; j < n; ++j)
    {
        for (int i = j; i < n; ++i)
        {
            entry(i, j) =
                (i == j) ? Entry<T>((i % 2 == 0 ? 4 : -5), 0.25) : Entry<T>(((3 * i + j) % 7 - 3) / 32.0, -1.0 / 64);
        }
    }
    if (which == Case::TwoByTwo || which == Case::Swap)
    {
        entry(0, 0) = T{};
        entry(3, 0) = T{2};
        if (which == Case::TwoByTwo)
        {
            entry(3, 3) = T{};
        }
    }
    if (which == Case::Singular)
    {
        for (int i = 0; i < n; ++i)
        {
            entry(std::max(1, i), std::min(1, i)) = T{};
        }
    }
    return input;
}

template <class T>
class Xhetrf : public ::testing::Test
{
   protected:
    Session session{DeviceIdFromEnvironment()};
    Params params;

    void Factor(aclsolverFillMode_t uplo, Case which)
    {
        const bool upper = uplo == kUpper;
        const bool pivoting = which != Case::NoPivot;
        const int n = which == Case::Dense ? 33 : 5;
        const int lda = n + 2;
        const auto index = [=](int i) { return upper ? n - 1 - i : i; };
        const auto input = MakeInput<T>(n, lda, which, index);
        Buffer a(input.size() * sizeof(T));
        Buffer info(sizeof(int));
        Buffer ipiv(pivoting ? n * sizeof(int64_t) : 0);
        UploadVector(a, input);
        constexpr auto type = MatrixType<T>();
        size_t devBytes = 0;
        size_t hostBytes = 0;
        ASSERT_EQ(aclsolverDnXhetrf_bufferSize(session.Handle(), params.value, uplo, n, type, a.Get(), lda,
                                               ipiv.As<int64_t>(), type, &devBytes, &hostBytes),
                  kSuccess);
        Buffer work(devBytes);
        std::vector<double> host((hostBytes + 7) / 8);
        ASSERT_EQ(aclsolverDnXhetrf(session.Handle(), params.value, uplo, n, type, a.Get(), lda, ipiv.As<int64_t>(),
                                    type, work.Get(), devBytes, host.data(), hostBytes, info.As<int>()),
                  kSuccess);
        session.Synchronize();
        ASSERT_EQ(DownloadVector<int>(info, 1).front(), which == Case::Singular ? index(1) + 1 : 0);
        const auto pivots = DownloadVector<int64_t>(ipiv, pivoting ? n : 0);
        if (which == Case::TwoByTwo)
        {
            ASSERT_EQ(pivots[index(0)], -(index(3) + 1));
            ASSERT_EQ(pivots[index(1)], pivots[index(0)]);
        }
        if (which == Case::Swap)
        {
            ASSERT_EQ(pivots[index(0)], index(3) + 1);
        }
        CheckFactors(input, DownloadVector<T>(a, input.size()), pivots, n, lda, upper);
    }
};

using Types = ::testing::Types<std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(Xhetrf, Types);

TYPED_TEST(Xhetrf, ReconstructsBothTriangles)
{
    for (auto uplo : {kLower, kUpper})
    {
        for (auto which : {Case::NoPivot, Case::Swap, Case::TwoByTwo, Case::Singular, Case::Dense})
        {
            SCOPED_TRACE(::testing::Message() << "uplo=" << uplo << " case=" << static_cast<int>(which));
            this->Factor(uplo, which);
        }
    }
}

template <class Real>
void CheckLargeComplexPivot(Session& session, aclsolverParams_t params)
{
    // A Hermitian diagonal ignores the imaginary component, even when it is large.
    using T = std::complex<Real>;
    const Real large = std::numeric_limits<Real>::max() * Real{0.625};
    const T pivot(large, large);
    const std::vector<T> input{pivot, pivot / Real{2}, T{}, T{}};
    Buffer matrix(input.size() * sizeof(T));
    UploadVector(matrix, input);
    Buffer ipiv(2 * sizeof(int64_t));
    Buffer info(sizeof(int));
    constexpr auto type = MatrixType<T>();
    size_t d = 0;
    size_t h = 0;
    ASSERT_EQ(aclsolverDnXhetrf_bufferSize(session.Handle(), params, kLower, 2, type, matrix.Get(), 2,
                                           ipiv.As<int64_t>(), type, &d, &h),
              kSuccess);
    Buffer work(d);
    std::vector<double> host((h + 7) / 8);
    ASSERT_EQ(aclsolverDnXhetrf(session.Handle(), params, kLower, 2, type, matrix.Get(), 2, ipiv.As<int64_t>(), type,
                                work.Get(), d, host.data(), h, info.As<int>()),
              kSuccess);
    session.Synchronize();
    ASSERT_EQ(DownloadVector<int>(info, 1).front(), 0);
    const auto result = DownloadVector<T>(matrix, 4);
    EXPECT_LE(std::abs(result[1] - T{0.5, 0.5}), 4 * std::numeric_limits<Real>::epsilon());
    EXPECT_LE(std::abs(result[3] / large + T{0.5}), 4 * std::numeric_limits<Real>::epsilon());
}

TEST(XhetrfComplex, AvoidsOverflowInFiniteDivision)
{
    Session session(DeviceIdFromEnvironment());
    Params params;
    CheckLargeComplexPivot<float>(session, params.value);
    CheckLargeComplexPivot<double>(session, params.value);
}

TEST(XhetrfBufferSize, ValidatesDimensionsTypesAndOutputs)
{
    Session session(DeviceIdFromEnvironment());
    Params params;
    size_t device = 99;
    size_t host = 99;
    constexpr auto type = ACLSOLVER_C_32F;
    auto query = [&](int64_t n, int64_t lda, aclsolverDataType_t compute, size_t* d, size_t* h)
    {
        return aclsolverDnXhetrf_bufferSize(session.Handle(), params.value, kLower, n, type, nullptr, lda, nullptr,
                                            compute, d, h);
    };
    EXPECT_NE(query(-1, 1, type, &device, &host), kSuccess);
    EXPECT_NE(query(3, 2, type, &device, &host), kSuccess);
    EXPECT_NE(query(2, 2, ACLSOLVER_R_32F, &device, &host), kSuccess);
    EXPECT_NE(query(INT64_MAX, INT64_MAX, type, &device, &host), kSuccess);
    EXPECT_NE(query(1, 1, type, &device, nullptr), kSuccess);
    EXPECT_NE(query(1, 1, type, nullptr, &host), kSuccess);
    ASSERT_EQ(query(0, 1, type, &device, &host), kSuccess);
    EXPECT_EQ(device, 0U);
    EXPECT_EQ(host, 0U);
}

TEST(XhetrfArguments, EmptyProblemAndShortWorkspace)
{
    Session session(DeviceIdFromEnvironment());
    Params params;
    constexpr auto type = ACLSOLVER_C_64F;
    Buffer info(sizeof(int));
    const int pending = 77;
    info.Upload(&pending, sizeof(pending));
    ASSERT_EQ(aclsolverDnXhetrf(session.Handle(), params.value, kUpper, 0, type, nullptr, 1, nullptr, type, nullptr, 0,
                                nullptr, 0, info.As<int>()),
              kSuccess);
    session.Synchronize();
    EXPECT_EQ(DownloadVector<int>(info, 1).front(), 0);
    Buffer a(8 * sizeof(double));
    size_t d = 0;
    size_t h = 0;
    ASSERT_EQ(aclsolverDnXhetrf_bufferSize(session.Handle(), params.value, kUpper, 2, type, a.Get(), 2, nullptr, type,
                                           &d, &h),
              kSuccess);
    ASSERT_GT(h, 0U);
    std::vector<double> host((h + 7) / 8);
    EXPECT_NE(aclsolverDnXhetrf(session.Handle(), params.value, kUpper, 2, type, a.Get(), 2, nullptr, type, nullptr, 0,
                                host.data(), h - 1, info.As<int>()),
              kSuccess);
    session.Synchronize();
    EXPECT_EQ(DownloadVector<int>(info, 1).front(), -12);
}
}  // namespace
