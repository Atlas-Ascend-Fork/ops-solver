/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cheevj_test_common.h"

namespace
{
using namespace cheevj_test;

class CheevjTest : public CheevjFixture
{
   protected:
    void CheckAccuracy(const Matrix& input, int n, aclsolverFillMode_t uplo) const;
};

TEST(CheevjCases, ValidatesTableBeforeRegistration)
{
    const std::string header = "case_name,matrix_type,uplo,n,scale_exponent\r\n";
    const std::string row = "phase,INDEFINITE,LOWER,2,0\r\n";
    std::istringstream valid(header + row);
    const auto cases = ReadCases(valid, false);
    ASSERT_EQ(cases.size(), 1U);
    EXPECT_EQ(cases.front().name, "phase");
    EXPECT_EQ(cases.front().uplo, kLower);
    std::istringstream duplicate(header + row + row), empty(header), wrongHeader(header + row);
    EXPECT_THROW(ReadCases(duplicate, false), std::invalid_argument);
    EXPECT_THROW(ReadCases(empty, false), std::invalid_argument);
    EXPECT_THROW(ReadCases(wrongHeader, true), std::invalid_argument);
    EXPECT_THROW(ParseCase("zero,ZERO,LOWER,2,0,1", false), std::invalid_argument);
    EXPECT_THROW(ParseCase("scale,DENSE,UPPER,3,-150", false), std::invalid_argument);
    EXPECT_THROW(ParseCase("batch,DENSE,LOWER,3,0,0,1", true), std::invalid_argument);
    EXPECT_THROW(ParseCase("batch,DENSE,LOWER,3,5,0,2", true), std::invalid_argument);
    EXPECT_THROW(ParseCase("batch,DENSE,LOWER,3,2147483647,0,1", true), std::invalid_argument);
}

TEST(CheevjReference, KnownHermitianSpectrumAndBasis)
{
    const Matrix a{6, {0, -12}, {0, 12}, -1};
    const Matrix q{0.6f, {0, 0.8f}, -0.8f, {0, 0.6f}};
    const auto w = ReferenceSpectrum(a, 2);
    EXPECT_NEAR(w[0], -10.0, 1e-12);
    EXPECT_NEAR(w[1], 15.0, 1e-12);
    CheckUnitaryDecomposition(a, q, {-10, 15});
}

void CheckConvergence(const Result& result, double norm)
{
    SCOPED_TRACE(result.q.empty() ? "NOVECTOR" : "VECTOR");
    EXPECT_EQ(result.info, 0);
    EXPECT_GE(result.sweeps, 0);
    EXPECT_LE(result.sweeps, 100);
    EXPECT_GE(result.residual, 0.0);
    EXPECT_LE(result.residual, norm * kEps * 1.0001);
    EXPECT_TRUE(solver_test::AllFinite(result.w));
    EXPECT_TRUE(solver_test::AllFinite(result.q));
    EXPECT_TRUE(std::is_sorted(result.w.begin(), result.w.end()));
}

void CheevjTest::CheckAccuracy(const Matrix& input, int n, aclsolverFillMode_t uplo) const
{
    const auto reference = ReferenceSpectrum(input, n);
    const auto v = Solve(input, n, uplo, kVector);
    const auto d = Solve(input, n, uplo, kNoVector);
    // At the largest exponents a finite Hermitian input can have eigenvalues outside FP32.
    const double largest = std::max(std::abs(reference.front()), std::abs(reference.back()));
    if (largest > std::numeric_limits<float>::max())
    {
        EXPECT_EQ(v.info, n + 1);
        EXPECT_EQ(d.info, n + 1);
        return;
    }
    double normSq = 0;
    for (auto x : input) normSq += std::norm(Double(x));
    CheckConvergence(v, std::sqrt(normSq));
    CheckConvergence(d, std::sqrt(normSq));
    CheckUnitaryDecomposition(input, v.q, v.w);
    const double tolerance = kThreshold * std::max<double>(std::numeric_limits<float>::min(), largest * kEps);
    for (int i = 0; i < n; ++i)
    {
        EXPECT_LT(std::abs(static_cast<double>(v.w[i]) - d.w[i]), tolerance) << i;
        EXPECT_LT(std::abs(static_cast<double>(v.w[i]) - reference[i]), tolerance) << i;
    }
}

class CheevjLapack : public CheevjTest, public ::testing::WithParamInterface<CheevjCase>
{
};

TEST_P(CheevjLapack, MatchesLapackReference)
{
    const auto& p = GetParam();
    // The single-matrix API always sorts, even when batched sorting is disabled.
    if (p.type == MatrixType::kIndefinite || p.type == MatrixType::kRepeated || p.type == MatrixType::kZero)
    {
        ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, 0), kSuccess);
    }
    CheckAccuracy(GenerateMatrix(p), p.n, p.uplo);
}

INSTANTIATE_TEST_SUITE_P(Cases, CheevjLapack, ::testing::ValuesIn(LoadCases(CHEEVJ_TEST_CSV, false)), CaseName);

TEST_F(CheevjTest, SmallTridiagonalSpectra)
{
    // The exact spectrum is {-sqrt(2) x, 0, sqrt(2) x}, including the zero-matrix control.
    for (float x : {5.0e-13f, 5.0e-10f, 0.0f})
    {
        SCOPED_TRACE(x);
        CheckAccuracy({0, x, 0, x, 0, x, 0, x, 0}, 3, kUpper);
    }
}

TEST_F(CheevjTest, SweepLimitToleranceAndEmptyMatrix)
{
    ASSERT_EQ(aclsolverDnXsyevjSetMaxSweeps(params_, 1), kSuccess);
    for (int n : {5, 65})
    {
        const auto limited = Solve(Dense(n), n, kUpper, kVector);
        EXPECT_EQ(limited.info, n + 1);
        EXPECT_EQ(limited.sweeps, 1);
        EXPECT_GT(limited.residual, 0);
        EXPECT_TRUE(std::isfinite(limited.residual));
    }
    for (int n : {2, 65})
    {
        for (float x : {0x1p-149f, 0x1.8p127f})
        {
            Matrix a(n * n);
            a[n - 1] = {0, x};
            a[(n - 1) * n] = {0, -x};
            ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, 1.0), kSuccess);
            const auto initial = Solve(a, n, kLower, kNoVector);
            EXPECT_EQ(initial.info, 0);
            EXPECT_EQ(initial.sweeps, 0);
            EXPECT_NEAR(initial.residual / x, std::sqrt(2.0), 1e-6);
            ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, std::nextafter(1.0, 0.0)), kSuccess);
            const auto last = Solve(a, n, kUpper, kVector);
            EXPECT_EQ(last.info, 0);
            EXPECT_EQ(last.sweeps, 1);
            EXPECT_EQ(last.residual, 0);
            EXPECT_EQ(last.w.front(), -x);
            EXPECT_EQ(last.w.back(), x);
        }
    }
    const auto empty = Solve({}, 0, kLower, kVector);
    EXPECT_EQ(empty.info, 0);
    EXPECT_EQ(empty.sweeps, 0);
    EXPECT_EQ(empty.residual, 0);
}

TEST_F(CheevjTest, InvalidQueryPreservesSizeAndOnlyQueryAllowsUnboundStream)
{
    device::Buffer info(sizeof(int));
    aclsolverHandle_t unbound = nullptr;
    ASSERT_EQ(aclsolverCreate(&unbound), kSuccess);
    int size = -1;
    EXPECT_EQ(aclsolverDnCheevj_bufferSize(unbound, kVector, kUpper, 4, nullptr, 4, nullptr, &size, params_), kSuccess);
    EXPECT_GT(size, 0);
    EXPECT_EQ(aclsolverDnCheevj(unbound, kVector, kUpper, 0, nullptr, 1, nullptr, nullptr, 0, info.As<int>(), params_),
              kInvalid);
    EXPECT_EQ(aclsolverDestroy(unbound), kSuccess);

    size = -1;
    EXPECT_EQ(aclsolverDnCheevj_bufferSize(nullptr, kVector, kUpper, 4, nullptr, 4, nullptr, &size, params_),
              ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(aclsolverDnCheevj_bufferSize(handle_, kVector, kUpper, 4, nullptr, 3, nullptr, &size, params_), kInvalid);
    EXPECT_EQ(aclsolverDnCheevj_bufferSize(handle_, kVector, kUpper, 4, nullptr, 4, nullptr, nullptr, params_),
              kInvalid);
    EXPECT_EQ(aclsolverDnCheevj_bufferSize(handle_, kVector, kUpper, 4, nullptr, 4, nullptr, &size, nullptr), kInvalid);
    EXPECT_EQ(aclsolverDnCheevj_bufferSize(handle_, kVector, kUpper, 4, nullptr, 4, nullptr, info.As<int>(), params_),
              kInvalid);
    EXPECT_EQ(aclsolverDnCheevj_bufferSize(handle_, kVector, kUpper, 32768, nullptr, 32768, nullptr, &size, params_),
              kInvalid);
    EXPECT_EQ(size, -1);
}

TEST_F(CheevjTest, InvalidArgumentsWriteNegativeInfoAndPreserveResults)
{
    const auto previous = Solve({2, {1, 1}, {1, -1}, 2}, 2, kLower, kVector);
    int size = -1;
    ASSERT_EQ(aclsolverDnCheevj_bufferSize(handle_, kVector, kLower, 3, nullptr, 3, nullptr, &size, params_), kSuccess);
    ASSERT_GT(size, 0);
    device::Buffer matrix(9 * sizeof(ApiComplex)), values(3 * sizeof(float)), scratch(size * sizeof(ApiComplex));
    device::Buffer info(sizeof(int));
    auto* a = matrix.As<ApiComplex>();
    auto* w = values.As<float>();
    auto* work = scratch.As<ApiComplex>();
    auto reject = [&](int index, aclsolverEigMode_t mode, aclsolverFillMode_t fill, int n, ApiComplex* input, int lda,
                      float* output, ApiComplex* buffer, int count, aclsolverSyevjInfo_t params)
    {
        SCOPED_TRACE(index);
        ASSERT_EQ(aclsolverDnCheevj(handle_, mode, fill, n, input, lda, output, buffer, count, info.As<int>(), params),
                  kInvalid);
        int result = 0;
        info.Download(&result, sizeof(result));
        EXPECT_EQ(result, -index);
    };
    reject(1, static_cast<aclsolverEigMode_t>(2), kLower, 3, a, 3, w, work, size, params_);
    reject(2, kVector, static_cast<aclsolverFillMode_t>(2), 3, a, 3, w, work, size, params_);
    reject(3, kVector, kLower, -1, a, 3, w, work, size, params_);
    reject(4, kVector, kLower, 3, nullptr, 3, w, work, size, params_);
    ApiComplex host[9]{};
    reject(4, kVector, kLower, 3, host, 3, w, work, size, params_);
    reject(5, kVector, kLower, 3, a, 2, w, work, size, params_);
    reject(6, kVector, kLower, 3, a, 3, nullptr, work, size, params_);
    reject(6, kVector, kLower, 3, a, 3, matrix.As<float>() + 15, work, size, params_);
    reject(7, kVector, kLower, 3, a, 3, w, nullptr, size, params_);
    reject(7, kVector, kLower, 3, a, 3, w, a + 7, size, params_);
    reject(8, kVector, kLower, 3, a, 3, w, work, size - 1, params_);
    reject(10, kVector, kLower, 3, a, 3, w, work, size, nullptr);
    EXPECT_EQ(aclsolverDnCheevj(handle_, kVector, kLower, 3, a, 3, w, work, size, nullptr, params_), kInvalid);
    EXPECT_EQ(aclsolverDnCheevj(handle_, kVector, kLower, 3, a, 3, w, work, size, matrix.As<int>(), params_), kInvalid);
    ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, -1.0), kSuccess);
    reject(10, kVector, kLower, 3, a, 3, w, work, size, params_);
    int sweeps = -1;
    double residual = -1;
    ASSERT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), kSuccess);
    ASSERT_EQ(aclsolverDnXsyevjGetResidual(handle_, params_, &residual), kSuccess);
    EXPECT_EQ(sweeps, previous.sweeps);
    EXPECT_EQ(residual, previous.residual);
}

TEST_F(CheevjTest, NonfiniteAndOverflow)
{
    const auto overflow = Solve(Matrix(4, std::numeric_limits<float>::max()), 2, kLower, kVector);
    EXPECT_EQ(overflow.info, 3);
    auto bad = Dense(33);
    bad[1].imag(std::numeric_limits<float>::quiet_NaN());
    const auto invalid = Solve(bad, 33, kLower, kNoVector);
    EXPECT_EQ(invalid.info, 34);
    EXPECT_EQ(invalid.sweeps, 0);
}

TEST_F(CheevjTest, MorePanelsThanVectorCores)
{
    // Compare every eigenvalue but sample three eigenpairs to limit host verification to O(n^2).
    constexpr int n = 2049;
    const auto a = Dense(n);
    const auto v = Solve(a, n, kUpper, kVector);
    const auto d = Solve(a, n, kLower, kNoVector);
    double normSq = 0;
    for (auto x : a) normSq += std::norm(Double(x));
    CheckConvergence(v, std::sqrt(normSq));
    CheckConvergence(d, std::sqrt(normSq));
    const double largest = std::max(std::abs(v.w.front()), std::abs(v.w.back()));
    const double tolerance = kThreshold * kEps;
    for (int i = 0; i < n; ++i) ASSERT_NEAR(v.w[i], d.w[i], tolerance * largest) << i;
    for (int col : {0, n / 2, n - 1})
    {
        SCOPED_TRACE(col);
        const auto* q = v.q.data() + n * col;
        double error = 0;
        double length = 0;
        for (int row = 0; row < n; ++row)
        {
            Double aq{};
            for (int k = 0; k < n; ++k) aq += Double(a[n * k + row]) * Double(q[k]);
            error += std::norm(aq - static_cast<double>(v.w[col]) * Double(q[row]));
            length += std::norm(Double(q[row]));
        }
        EXPECT_NEAR(std::sqrt(length), 1.0, tolerance);
        EXPECT_LT(std::sqrt(error), tolerance * largest);
    }
}
}  // namespace
