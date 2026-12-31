/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <utility>

#include "../cheevj/arch35/cheevj_test_common.h"

namespace
{
using namespace cheevj_test;
constexpr Complex kGuard{-12345.0f, 23456.0f};
constexpr int kSentinel = -99;

class CheevjBatched : public CheevjFixture
{
   protected:
    int Workspace(int n, int lda, int count, aclsolverEigMode_t mode = kVector, aclsolverFillMode_t fill = kLower) const
    {
        int size = -1;
        device::Require(
            aclsolverDnCheevjBatched_bufferSize(handle_, mode, fill, n, nullptr, lda, nullptr, &size, params_, count),
            "aclsolverDnCheevjBatched_bufferSize");
        if (n <= 1 || count == 0 ? size != 0 : size <= 0) throw std::runtime_error("invalid batch workspace");
        return size;
    }

    std::vector<Result> RunBatch(const std::vector<Matrix>& batch, int n, aclsolverFillMode_t fill,
                                 aclsolverEigMode_t mode) const;
};

Matrix PackBatch(const std::vector<Matrix>& batch, int n, int lda, aclsolverFillMode_t fill)
{
    Matrix packed;
    packed.reserve(batch.size() * lda * n + 1);
    for (const auto& matrix : batch)
    {
        auto triangle = PackTriangle(matrix, n, lda, fill, kGuard);
        packed.insert(packed.end(), triangle.begin(), triangle.end());
    }
    // Guard the exact queried bounds even when the device allocator rounds up.
    packed.push_back(kGuard);
    return packed;
}

std::vector<Result> CheevjBatched::RunBatch(const std::vector<Matrix>& batch, int n, aclsolverFillMode_t fill,
                                            aclsolverEigMode_t mode) const
{
    const int count = static_cast<int>(batch.size());
    const int lda = n + 3;
    const int size = Workspace(n, lda, count, mode, fill);
    auto packed = PackBatch(batch, n, lda, fill);
    std::vector<float> values(batch.size() * n + 1, kGuard.real());
    std::vector<int> status(batch.size() + 1, kSentinel);
    device::Buffer a(packed.size() * sizeof(ApiComplex)), w(values.size() * sizeof(float));
    device::Buffer info(status.size() * sizeof(int)), work(size ? (size + 1ULL) * sizeof(ApiComplex) : 0);
    device::UploadVector(a, packed);
    device::UploadVector(w, values);
    device::UploadVector(info, status);
    auto* scratch = work.As<ApiComplex>();
    if (size)
        device::Require(aclrtMemcpy(scratch + size, sizeof(kGuard), &kGuard, sizeof(kGuard), ACL_MEMCPY_HOST_TO_DEVICE),
                        "upload workspace guard");
    device::Require(aclsolverDnCheevjBatched(handle_, mode, fill, n, a.As<ApiComplex>(), lda, w.As<float>(), scratch,
                                             size, info.As<int>(), params_, count),
                    "aclsolverDnCheevjBatched");
    session_->Synchronize();
    if (size)
    {
        Complex tail;
        device::Require(aclrtMemcpy(&tail, sizeof(tail), scratch + size, sizeof(tail), ACL_MEMCPY_DEVICE_TO_HOST),
                        "download workspace guard");
        EXPECT_EQ(tail, kGuard);
    }
    a.Download(packed.data(), a.Bytes());
    w.Download(values.data(), w.Bytes());
    info.Download(status.data(), info.Bytes());
    EXPECT_EQ(packed.back(), kGuard);
    EXPECT_EQ(values.back(), kGuard.real());
    EXPECT_EQ(status.back(), kSentinel);

    std::vector<Result> results(count);
    for (int k = 0; k < count; ++k)
    {
        auto& out = results[k];
        out.info = status[k];
        out.w.assign(values.begin() + k * n, values.begin() + (k + 1) * n);
        for (int col = 0; col < n; ++col)
        {
            const auto start = packed.begin() + (k * n + col) * lda;
            for (int row = n; row < lda; ++row) EXPECT_EQ(start[row], kGuard) << "matrix " << k << ", column " << col;
            if (mode == kVector) out.q.insert(out.q.end(), start, start + n);
        }
    }
    return results;
}

void CheckSpectrum(const Result& result, const Matrix& matrix, const std::vector<double>& reference, bool sorted)
{
    SCOPED_TRACE(result.q.empty() ? "NOVECTOR" : "VECTOR");
    const int n = static_cast<int>(reference.size());
    const double largest = std::max(std::abs(reference.front()), std::abs(reference.back()));
    if (largest > std::numeric_limits<float>::max())
    {
        EXPECT_EQ(result.info, n + 1);
        return;
    }
    ASSERT_EQ(result.info, 0);
    ASSERT_EQ(result.w.size(), reference.size());
    ASSERT_TRUE(solver_test::AllFinite(result.w));
    if (!result.q.empty()) CheckUnitaryDecomposition(matrix, result.q, result.w);
    auto values = result.w;
    if (sorted)
        EXPECT_TRUE(std::is_sorted(values.begin(), values.end()));
    else
        std::sort(values.begin(), values.end());
    const double tol = kThreshold * std::max<double>(std::numeric_limits<float>::min(), largest * kEps);
    for (int j = 0; j < n; ++j) ASSERT_NEAR(values[j], reference[j], tol) << j;
}

void CheckSpectrum(const Result& result, const Matrix& matrix, int n, bool sorted)
{
    CheckSpectrum(result, matrix, ReferenceSpectrum(matrix, n), sorted);
}

class CheevjBatchedLapack : public CheevjBatched, public ::testing::WithParamInterface<CheevjCase>
{
};

TEST_P(CheevjBatchedLapack, MatchesEachMatrix)
{
    const auto& p = GetParam();
    ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, p.sortEig), kSuccess);
    std::vector<Matrix> batch;
    batch.reserve(p.batchSize);
    for (int k = 0; k < p.batchSize; ++k) batch.push_back(GenerateMatrix(p, k));
    const auto vectors = RunBatch(batch, p.n, p.uplo, kVector);
    const auto values = RunBatch(batch, p.n, p.uplo, kNoVector);
    for (int k = 0; k < p.batchSize; ++k)
    {
        SCOPED_TRACE(k);
        const auto reference = ReferenceSpectrum(batch[k], p.n);
        CheckSpectrum(vectors[k], batch[k], reference, p.sortEig != 0);
        CheckSpectrum(values[k], batch[k], reference, p.sortEig != 0);
    }
}

INSTANTIATE_TEST_SUITE_P(Cases, CheevjBatchedLapack, ::testing::ValuesIn(LoadCases(CHEEVJ_BATCHED_TEST_CSV, true)),
                         CaseName);

TEST_F(CheevjBatched, BatchOfOneHonorsSortAndReplacesSingleResult)
{
    ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, 0), kSuccess);
    for (int n : {3, 33})
    {
        Matrix a(n * n);
        a[0] = 3;
        a[n + 1] = -1;
        a[2 * (n + 1)] = 3;
        const auto single = Solve(a, n, kLower, kVector);
        ASSERT_EQ(single.w.front(), -1);
        EXPECT_GT(Workspace(n, n, 1), 0);
        int sweeps = -1;
        double residual = -1;
        ASSERT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), kSuccess);
        const auto result = RunBatch({a}, n, kLower, kVector).front();
        EXPECT_EQ(result.w[0], 3);
        EXPECT_EQ(result.w[1], -1);
        CheckSpectrum(result, a, n, false);
        sweeps = -1;
        EXPECT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), ACLSOLVER_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(aclsolverDnXsyevjGetResidual(handle_, params_, &residual), ACLSOLVER_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(sweeps, -1);
        EXPECT_EQ(residual, -1);
    }
}

TEST_F(CheevjBatched, EigenpairsAgreeWithIndividualSolves)
{
    for (int n : {2, 32, 33, 65, 320})
    {
        SCOPED_TRACE(n);
        const std::vector<Matrix> batch{Dense(n), Dense(n, 2.0f, 705)};
        ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, 0), kSuccess);
        auto results = RunBatch(batch, n, kLower, kVector);
        for (size_t k = 0; k < batch.size(); ++k)
        {
            const auto single = Solve(batch[k], n, kUpper, kVector);
            ASSERT_EQ(results[k].info, single.info);
            CheckSpectrum(results[k], batch[k], n, false);
            std::sort(results[k].w.begin(), results[k].w.end());
            const double scale = std::max(std::abs(single.w.front()), std::abs(single.w.back()));
            for (int j = 0; j < n; ++j) ASSERT_NEAR(results[k].w[j], single.w[j], kThreshold * kEps * scale);
        }
    }
}

TEST_F(CheevjBatched, LargeMatricesKeepTheirSpectraAcrossWaves)
{
    // A single complex pair in opposite corners has eigenvalues +/-5*k.
    // Repeated zero eigenvalues also exercise stable placement of sorted columns.
    for (const int n : {512, 1024})
    {
        std::vector<Matrix> batch;
        for (int k = 1; k <= 5; ++k)
        {
            Matrix a(n * n);
            a[n - 1] = Complex(3 * k, 4 * k);
            a[(n - 1) * n] = std::conj(a[n - 1]);
            batch.push_back(std::move(a));
        }
        const auto results = RunBatch(batch, n, kUpper, kVector);
        for (size_t i = 0; i < results.size(); ++i)
        {
            SCOPED_TRACE(i);
            const auto& out = results[i];
            ASSERT_EQ(out.info, 0);
            const float lambda = 5.0f * (i + 1);
            const double tolerance = lambda * kThreshold * kEps;
            EXPECT_NEAR(out.w.front(), -lambda, tolerance);
            EXPECT_NEAR(out.w.back(), lambda, tolerance);
            for (int j = 1; j < n - 1; ++j) ASSERT_NEAR(out.w[j], 0.0f, tolerance);
            for (int col : {0, n - 1})
            {
                const auto* q = out.q.data() + col * n;
                EXPECT_NEAR(std::norm(q[0]) + std::norm(q[n - 1]), 1.0f, kThreshold * kEps);
                EXPECT_LT(std::abs(batch[i][n - 1] * q[0] - out.w[col] * q[n - 1]), tolerance);
            }
        }
    }
}

TEST_F(CheevjBatched, IndependentConvergenceAndNonfiniteInput)
{
    ASSERT_EQ(aclsolverDnXsyevjSetMaxSweeps(params_, 1), kSuccess);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int n : {5, 65})
    {
        Matrix diagonal(n * n), pair(n * n), invalid(n * n);
        diagonal[0] = 3;
        pair[1] = {3, 4};
        pair[n] = {3, -4};
        invalid[1] = {0, nan};
        const auto results = RunBatch({diagonal, Dense(n), pair, invalid, diagonal}, n, kLower, kVector);
        CheckSpectrum(results[0], diagonal, n, true);
        EXPECT_EQ(results[1].info, n + 1);
        CheckSpectrum(results[2], pair, n, true);
        EXPECT_EQ(results[3].info, n + 1);
        CheckSpectrum(results[4], diagonal, n, true);
    }
    const auto scalars = RunBatch({{3}, {nan}, {-1}}, 1, kLower, kVector);
    EXPECT_EQ(scalars[0].w[0], 3);
    EXPECT_EQ(scalars[1].info, 2);
    EXPECT_EQ(scalars[2].w[0], -1);
}

TEST_F(CheevjBatched, EmptyBatchAndEmptyMatrices)
{
    EXPECT_EQ(Workspace(33, 33, 0), 0);
    EXPECT_EQ(
        aclsolverDnCheevjBatched(handle_, kVector, kUpper, 33, nullptr, 33, nullptr, nullptr, 0, nullptr, params_, 0),
        kSuccess);
    int sweeps = -1;
    EXPECT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), ACLSOLVER_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(Workspace(0, 1, 3), 0);
    device::Buffer info(4 * sizeof(int));
    device::UploadVector(info, std::vector<int>(4, kSentinel));
    EXPECT_EQ(aclsolverDnCheevjBatched(handle_, kVector, kLower, 0, nullptr, 1, nullptr, nullptr, 0, info.As<int>(),
                                       params_, 3),
              kSuccess);
    session_->Synchronize();
    EXPECT_EQ(device::DownloadVector<int>(info, 4), (std::vector<int>{0, 0, 0, kSentinel}));
}

TEST_F(CheevjBatched, WorkspaceAndOverflowWithoutBoundStream)
{
    constexpr int limit = std::numeric_limits<int>::max();
    constexpr int n = 65;
    EXPECT_EQ(Workspace(2, 2, 257), 2 * 257);
    const int stride = Workspace(n, n, 1);
    const int maxFull = limit / stride;
    EXPECT_EQ(Workspace(n, n + 7, maxFull), stride * maxFull);
    const int bounded = Workspace(n, n, maxFull + 1);
    EXPECT_EQ(bounded % stride, 0);
    EXPECT_LT(bounded, stride * maxFull);
    EXPECT_EQ(Workspace(n, n, limit), bounded);

    aclsolverHandle_t unbound = nullptr;
    ASSERT_EQ(aclsolverCreate(&unbound), kSuccess);
    int size = -1;
    auto query = [&](int order, int lda, int count)
    {
        return aclsolverDnCheevjBatched_bufferSize(unbound, kVector, kLower, order, nullptr, lda, nullptr, &size,
                                                   params_, count);
    };
    EXPECT_EQ(query(n, n, 5), kSuccess);
    EXPECT_EQ(size, 5 * stride);
    EXPECT_EQ(query(n, n - 1, 2), kInvalid);
    EXPECT_EQ(query(n, n, -1), kInvalid);
    EXPECT_EQ(query(2, 2, limit), kInvalid);
    EXPECT_EQ(query(n, limit, limit), kInvalid);
    EXPECT_EQ(query(32768, 32768, 1), kInvalid);
    EXPECT_EQ(size, 5 * stride);
    EXPECT_EQ(
        aclsolverDnCheevjBatched(unbound, kVector, kLower, 0, nullptr, 1, nullptr, nullptr, 0, nullptr, params_, 0),
        kInvalid);
    EXPECT_EQ(aclsolverDestroy(unbound), kSuccess);
}

TEST_F(CheevjBatched, InvalidArgumentsPreserveLastResultAndOtherStatusSlots)
{
    const auto last = Solve(Dense(3), 3, kLower, kNoVector);
    const int size = Workspace(3, 3, 2);
    device::Buffer matrices(18 * sizeof(ApiComplex)), values(6 * sizeof(float)), scratch(size * sizeof(ApiComplex));
    device::Buffer status(2 * sizeof(int));
    auto* a = matrices.As<ApiComplex>();
    auto* w = values.As<float>();
    auto* work = scratch.As<ApiComplex>();
    auto* info = status.As<int>();
    auto solve = [&](ApiComplex* input, float* output, ApiComplex* buffer, int length, int* slots,
                     aclsolverSyevjInfo_t params, int count)
    {
        device::UploadVector(status, std::vector<int>(2, kSentinel));
        EXPECT_EQ(aclsolverDnCheevjBatched(handle_, kVector, kLower, 3, input, 3, output, buffer, length, slots, params,
                                           count),
                  kInvalid);
        const auto result = device::DownloadVector<int>(status, 2);
        EXPECT_EQ(result[1], kSentinel);
        return result[0];
    };
    EXPECT_EQ(solve(nullptr, w, work, size, info, params_, 2), -4);
    EXPECT_EQ(solve(a, nullptr, work, size, info, params_, 2), -6);
    EXPECT_EQ(solve(a, matrices.As<float>() + 20, work, size, info, params_, 2), -6);
    EXPECT_EQ(solve(a, w, a + 12, size, info, params_, 2), -7);
    EXPECT_EQ(solve(a, w, nullptr, size, info, params_, 2), -7);
    EXPECT_EQ(solve(a, w, work, size - 1, info, params_, 2), -8);
    EXPECT_EQ(solve(a, w, work, size, nullptr, params_, 2), kSentinel);
    EXPECT_EQ(solve(a, w, work, size, info, nullptr, 2), -10);
    EXPECT_EQ(solve(a, w, work, size, info, params_, -1), -11);
    EXPECT_EQ(solve(a, w, work, -1, info, params_, 0), kSentinel);
    // Do not report a negative argument through an alias in the second matrix.
    device::UploadVector(matrices, std::vector<int>(36, kSentinel));
    EXPECT_EQ(solve(a, w, work, size, matrices.As<int>() + 20, params_, 2), kSentinel);
    EXPECT_EQ(device::DownloadVector<int>(matrices, 36), std::vector<int>(36, kSentinel));
    int sweeps = -1;
    double residual = -1;
    EXPECT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), kSuccess);
    EXPECT_EQ(aclsolverDnXsyevjGetResidual(handle_, params_, &residual), kSuccess);
    EXPECT_EQ(sweeps, last.sweeps);
    EXPECT_EQ(residual, last.residual);
}
}  // namespace
