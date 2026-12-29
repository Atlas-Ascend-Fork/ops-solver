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
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"
#include "cann_ops_solver.h"
#include "solver_test/device.h"
#include "solver_test/eigen_checks.h"
#include "solver_test/lapack_reference.h"

namespace
{
namespace device = solver_test::device;
using Matrix = std::vector<float>;
constexpr auto kLower = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto kUpper = ACLSOLVER_FILL_MODE_UPPER;
constexpr auto kVector = ACLSOLVER_EIG_MODE_VECTOR;
constexpr auto kValues = ACLSOLVER_EIG_MODE_NOVECTOR;
constexpr auto kInvalid = ACLSOLVER_STATUS_INVALID_VALUE;
constexpr float kGuard = -12345.0f;

struct Result
{
    int info;
    std::vector<float> w;
    Matrix q;
};

class SsyevjBatched : public ::testing::Test
{
   protected:
    static void SetUpTestSuite()
    {
        session_ = std::make_unique<device::Session>(device::DeviceIdFromEnvironment("DEVICE_ID"));
    }
    static void TearDownTestSuite() { session_.reset(); }

    void SetUp() override
    {
        handle_ = session_->Handle();
        ASSERT_EQ(aclsolverDnCreateSyevjInfo(&params_), ACLSOLVER_STATUS_SUCCESS);
    }
    void TearDown() override
    {
        if (params_) EXPECT_EQ(aclsolverDnDestroySyevjInfo(params_), ACLSOLVER_STATUS_SUCCESS);
    }

    std::vector<Result> Solve(const std::vector<Matrix>& batch, int n, int lda, aclsolverFillMode_t uplo,
                              aclsolverEigMode_t jobz) const;

    inline static std::unique_ptr<device::Session> session_;
    aclsolverHandle_t handle_ = nullptr;
    aclsolverSyevjInfo_t params_ = nullptr;
};

// Use NaNs in the ignored triangle and a distinct finite guard in each column's padding.
Matrix Pack(const std::vector<Matrix>& batch, int n, int lda, aclsolverFillMode_t uplo)
{
    Matrix data(batch.size() * lda * n, kGuard);
    for (size_t k = 0; k < batch.size(); ++k)
    {
        for (int col = 0; col < n; ++col)
        {
            for (int row = 0; row < n; ++row)
            {
                const bool stored = uplo == kLower ? row >= col : row <= col;
                data[(k * n + col) * lda + row] =
                    stored ? batch[k][col * n + row] : std::numeric_limits<float>::quiet_NaN();
            }
        }
    }
    return data;
}

std::vector<Result> SsyevjBatched::Solve(const std::vector<Matrix>& batch, int n, int lda, aclsolverFillMode_t uplo,
                                         aclsolverEigMode_t jobz) const
{
    const int count = static_cast<int>(batch.size());
    int size = -1;
    device::Require(
        aclsolverDnSsyevjBatched_bufferSize(handle_, jobz, uplo, n, nullptr, lda, nullptr, &size, params_, count),
        "aclsolverDnSsyevjBatched_bufferSize");
    const bool empty = n == 0 || count == 0;
    if (empty ? size != 0 : size <= 0) throw std::runtime_error("unexpected lwork");
    auto packed = Pack(batch, n, lda, uplo);
    device::Buffer a(packed.size() * sizeof(float)), w(batch.size() * n * sizeof(float));
    device::Buffer work(size * sizeof(float)), info(batch.size() * sizeof(int));
    device::UploadVector(a, packed);
    device::UploadVector(info, std::vector<int>(count, -99));
    device::Require(aclsolverDnSsyevjBatched(handle_, jobz, uplo, n, a.As<float>(), lda, w.As<float>(),
                                             work.As<float>(), size, info.As<int>(), params_, count),
                    "aclsolverDnSsyevjBatched");
    session_->Synchronize();
    const auto status = device::DownloadVector<int>(info, count);
    const auto values = device::DownloadVector<float>(w, batch.size() * n);
    if (!packed.empty()) a.Download(packed.data(), a.Bytes());
    std::vector<Result> results(count);
    for (int k = 0; k < count; ++k)
    {
        auto& out = results[k];
        out.info = status[k];
        out.w.assign(values.begin() + k * n, values.begin() + (k + 1) * n);
        for (int col = 0; col < n; ++col)
        {
            const auto start = packed.begin() + (k * n + col) * lda;
            for (int row = n; row < lda; ++row)
            {
                EXPECT_EQ(start[row], kGuard) << "matrix " << k << ", column " << col;
            }
            if (jobz == kVector) out.q.insert(out.q.end(), start, start + n);
        }
    }
    return results;
}

// Each batch contains matrices with different spectra, scales and sweep counts.
Matrix MakeMatrix(int n, int k)
{
    if (k == 1) return Matrix(n * n, 0.0f);
    if (k == 2) return Matrix(n * n, 1.0f);
    const float scale = k == 3 ? 0x1p-126f : (k == 4 ? 0x1p115f : 1.0f);
    solver_test::Rng rng(294 + k);
    Matrix matrix(n * n);
    for (int col = 0; col < n; ++col)
    {
        for (int row = col; row < n; ++row)
        {
            matrix[col * n + row] = matrix[row * n + col] = scale * rng.Next<float>();
        }
    }
    return matrix;
}

// DSYEV returns ascending values. Apply the same permutation to the matching vector columns.
void SortForReference(Result& result)
{
    const int n = static_cast<int>(result.w.size());
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return result.w[i] < result.w[j]; });
    const auto original = result;
    for (int j = 0; j < n; ++j)
    {
        result.w[j] = original.w[order[j]];
        if (!result.q.empty()) std::copy_n(original.q.begin() + order[j] * n, n, result.q.begin() + j * n);
    }
}

using Case = std::tuple<int, aclsolverFillMode_t, bool>;
class SsyevjBatchedLapack : public SsyevjBatched, public ::testing::WithParamInterface<Case>
{
};

TEST_P(SsyevjBatchedLapack, MatchesEachMatrix)
{
    const auto [n, uplo, sorted] = GetParam();
    // Exercise UB reuse and several mixed waves with a partial final wave.
    int count = 7;
    if (n == 3 || n == 31) count = 257;
    if (n == 64) count = 65;
    if (n == 65) count = 31;
    if (n == 96) count = 28;
    if (n == 129) count = 11;
    if (n == 320) count = 12;
    std::vector<Matrix> batch;
    for (int k = 0; k < count; ++k) batch.push_back(MakeMatrix(n, k));
    if (!sorted) ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, 0), ACLSOLVER_STATUS_SUCCESS);
    auto vectors = Solve(batch, n, n + 3, uplo, kVector);
    auto values = Solve(batch, n, n, uplo, kValues);
    for (int k = 0; k < count; ++k)
    {
        SCOPED_TRACE(k);
        auto& v = vectors[k];
        auto& d = values[k];
        ASSERT_EQ(v.info, 0);
        ASSERT_EQ(d.info, 0);
        ASSERT_TRUE(solver_test::AllFinite(v.w));
        ASSERT_TRUE(solver_test::AllFinite(d.w));
        if (sorted)
        {
            EXPECT_TRUE(std::is_sorted(v.w.begin(), v.w.end()));
            EXPECT_TRUE(std::is_sorted(d.w.begin(), d.w.end()));
        }
        else
        {
            SortForReference(v);
            SortForReference(d);
        }
        const auto reference = solver_test::reference::SyevEigenvalues(batch[k], n);
        const auto errors = solver_test::checks::SymmetricEigenResiduals(batch[k], v.w, v.q, d.w, reference);
        constexpr auto limit = solver_test::checks::kEigenResidualThreshold;
        EXPECT_LT(errors.reconstruction, limit);
        EXPECT_LT(errors.orthogonality, limit);
        EXPECT_LT(errors.modeDifference, limit);
        EXPECT_LT(errors.referenceDifference, limit);
    }
}

std::string CaseName(const ::testing::TestParamInfo<Case>& p)
{
    const auto [n, uplo, sorted] = p.param;
    return "N" + std::to_string(n) + (uplo == kLower ? "Lower" : "Upper") + (sorted ? "Sorted" : "Unsorted");
}

INSTANTIATE_TEST_SUITE_P(Cases, SsyevjBatchedLapack,
                         ::testing::Combine(::testing::Values(1, 2, 3, 5, 8, 15, 16, 17, 23, 31, 32, 33, 46, 47, 54, 55,
                                                              63, 64, 65, 97, 129),
                                            ::testing::Values(kLower, kUpper), ::testing::Bool()),
                         CaseName);

// With 28 mixed blocks, order 96 needs two panel passes per stage and order 320 has three equal waves.
INSTANTIATE_TEST_SUITE_P(MixedWaves, SsyevjBatchedLapack,
                         ::testing::Values(Case{96, kUpper, false}, Case{320, kLower, true}), CaseName);

TEST_F(SsyevjBatched, BatchOfOneRespectsSortAndReplacesSingleResult)
{
    device::Buffer info(sizeof(int));
    ASSERT_EQ(aclsolverDnSsyevj(handle_, kValues, kLower, 0, nullptr, 1, nullptr, nullptr, 0, info.As<int>(), params_),
              ACLSOLVER_STATUS_SUCCESS);
    int size = -1;
    ASSERT_EQ(aclsolverDnSsyevjBatched_bufferSize(handle_, kVector, kUpper, 3, nullptr, 5, nullptr, &size, params_, 1),
              ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(aclsolverDnSsyevjBatched(handle_, kVector, kUpper, 3, nullptr, 5, nullptr, nullptr, size, info.As<int>(),
                                       params_, 1),
              kInvalid);
    int sweeps = -1;
    ASSERT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(sweeps, 0);

    const Matrix diagonal{3, 0, 0, 0, -1, 0, 0, 0, 3};
    ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, 0), ACLSOLVER_STATUS_SUCCESS);
    const auto result = Solve({diagonal}, 3, 5, kUpper, kVector);
    EXPECT_EQ(result[0].info, 0);
    EXPECT_EQ(result[0].w, (Matrix{3, -1, 3}));
    EXPECT_EQ(result[0].q, (Matrix{1, 0, 0, 0, 1, 0, 0, 0, 1}));
    double residual = -3.0;
    sweeps = -4;
    EXPECT_EQ(aclsolverDnXsyevjGetResidual(handle_, params_, &residual), ACLSOLVER_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), ACLSOLVER_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(residual, -3.0);
    EXPECT_EQ(sweeps, -4);

    ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, 2), ACLSOLVER_STATUS_SUCCESS);
    const auto sorted = Solve({diagonal}, 3, 3, kLower, kValues);
    EXPECT_EQ(sorted[0].w, (Matrix{-1, 3, 3}));
}

TEST_F(SsyevjBatched, UnsortedSpectraStayInTheirDiagonalBlocks)
{
    ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, 0), ACLSOLVER_STATUS_SUCCESS);
    for (int n : {4, 33})
    {
        SCOPED_TRACE(n);
        Matrix a(n * n, 0.0f);
        // Two diagonal blocks with spectra {5,7} and {-7,-5}, separated by zeros for n > 4.
        a[0] = a[n + 1] = 6.0f;
        a[1] = a[n] = 1.0f;
        a[(n - 2) * (n + 1)] = a.back() = -6.0f;
        a[n * n - 2] = a[n * n - n - 1] = 1.0f;
        for (const auto mode : {kValues, kVector})
        {
            const auto batch = Solve({Matrix(n * n, 0.0f), a}, n, n + 1, kLower, mode);
            ASSERT_EQ(batch[1].info, 0);
            auto w = batch[1].w;
            ASSERT_TRUE(solver_test::AllFinite(w));
            std::sort(w.begin(), w.begin() + 2);
            std::sort(w.end() - 2, w.end());
            EXPECT_FLOAT_EQ(w[0], 5.0f);
            EXPECT_FLOAT_EQ(w[1], 7.0f);
            EXPECT_FLOAT_EQ(w[n - 2], -7.0f);
            EXPECT_FLOAT_EQ(w[n - 1], -5.0f);
        }
    }
}

TEST_F(SsyevjBatched, IndependentConvergenceAndSweepLimit)
{
    ASSERT_EQ(aclsolverDnXsyevjSetMaxSweeps(params_, 1), ACLSOLVER_STATUS_SUCCESS);
    for (int n : {3, 33, 64, 65, 129})
    {
        SCOPED_TRACE(n);
        Matrix oneRotation(n * n, 0.0f);
        oneRotation[n - 1] = oneRotation[(n - 1) * n] = 2.0f;
        const std::vector<Matrix> batch{Matrix(n * n, 0.0f), MakeMatrix(n, 0), oneRotation};
        ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, 0.0), ACLSOLVER_STATUS_SUCCESS);
        const auto limited = Solve(batch, n, n + 1, kLower, kVector);
        EXPECT_EQ(limited[0].info, 0);
        EXPECT_EQ(limited[1].info, n + 1);
        EXPECT_EQ(limited[2].info, 0);
        EXPECT_EQ(limited[2].w.front(), -2.0f);
        EXPECT_EQ(limited[2].w.back(), 2.0f);

        ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, 1.0), ACLSOLVER_STATUS_SUCCESS);
        const auto loose = Solve(batch, n, n, kUpper, kValues);
        for (const auto& result : loose) EXPECT_EQ(result.info, 0);
        EXPECT_EQ(loose[2].w, Matrix(n, 0.0f));
    }
}

TEST_F(SsyevjBatched, MixedGroupsFinishIndependently)
{
    // All but the last matrix stop on the first check. The last needs scaling and several sweeps.
    constexpr int n = 65;
    std::vector<Matrix> batch(57, Matrix(n * n, 0.0f));
    batch[1][0] = std::numeric_limits<float>::infinity();
    batch.back() = MakeMatrix(n, 4);
    const auto results = Solve(batch, n, n + 2, kUpper, kVector);
    for (size_t i = 0; i + 1 < results.size(); ++i) EXPECT_EQ(results[i].info, i == 1 ? n + 1 : 0);
    const auto& last = results.back();
    ASSERT_EQ(last.info, 0);
    const auto ref = solver_test::reference::SyevEigenvalues(batch.back(), n);
    const auto errors = solver_test::checks::SymmetricEigenResiduals(batch.back(), last.w, last.q, last.w, ref);
    EXPECT_LT(errors.reconstruction, solver_test::checks::kEigenResidualThreshold);
    EXPECT_LT(errors.orthogonality, solver_test::checks::kEigenResidualThreshold);
    EXPECT_LT(errors.referenceDifference, solver_test::checks::kEigenResidualThreshold);
}

TEST_F(SsyevjBatched, MixedWorkspaceUsesDisjointSlotsWithinLworkLimit)
{
    constexpr int n = 65;
    auto query = [&](int count)
    {
        int size = -1;
        EXPECT_EQ(aclsolverDnSsyevjBatched_bufferSize(handle_, kVector, kLower, n, nullptr, n, nullptr, &size, params_,
                                                      count),
                  ACLSOLVER_STATUS_SUCCESS);
        return size;
    };
    const int single = query(1);
    ASSERT_GT(single, 0);
    const int two = query(2);
    EXPECT_EQ(two, 2 * single);
    EXPECT_EQ(query(257), 257 * single);
    // A larger batch can still use one wave of workspace when the full size overflows int.
    const int lastFull = std::numeric_limits<int>::max() / single;
    EXPECT_EQ(query(lastFull), lastFull * single);
    const int bounded = query(lastFull + 1);
    EXPECT_GE(bounded, single);
    EXPECT_EQ(bounded % single, 0);
    EXPECT_LT(bounded, lastFull * single);
    EXPECT_EQ(query(std::numeric_limits<int>::max()), bounded);

    device::Buffer a(2 * n * n * sizeof(float)), values(2 * n * sizeof(float)), work(two * sizeof(float));
    device::Buffer info(2 * sizeof(int));
    device::UploadVector(info, std::vector<int>{-99, -88});
    EXPECT_EQ(aclsolverDnSsyevjBatched(handle_, kVector, kLower, n, a.As<float>(), n, values.As<float>(),
                                       work.As<float>(), two - 1, info.As<int>(), params_, 2),
              kInvalid);
    EXPECT_EQ(device::DownloadVector<int>(info, 2), (std::vector<int>{-8, -88}));
}

TEST_F(SsyevjBatched, MixedWavesRespectBufferBounds)
{
    constexpr int n = 65;
    constexpr int count = 31;
    constexpr int pad = 64;
    int size = -1;
    ASSERT_EQ(
        aclsolverDnSsyevjBatched_bufferSize(handle_, kVector, kLower, n, nullptr, n, nullptr, &size, params_, count),
        ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(size, 0);
    Matrix matrices(count * n * n + 2 * pad, kGuard);
    Matrix values(count * n + 2 * pad, kGuard);
    Matrix scratch(size + 2 * pad, kGuard);
    std::vector<int> status(count + 2 * pad, static_cast<int>(kGuard));
    std::fill(matrices.begin() + pad, matrices.end() - pad, 0.0f);
    // Distinct spectra expose a stale input or output offset when a new wave starts.
    for (int k = 0; k < count; ++k) matrices[pad + k * n * n + n - 1] = static_cast<float>(k + 1);
    device::Buffer a(matrices.size() * sizeof(float)), w(values.size() * sizeof(float));
    device::Buffer work(scratch.size() * sizeof(float)), info(status.size() * sizeof(int));
    device::UploadVector(a, matrices);
    device::UploadVector(w, values);
    device::UploadVector(work, scratch);
    device::UploadVector(info, status);
    ASSERT_EQ(aclsolverDnSsyevjBatched(handle_, kVector, kLower, n, a.As<float>() + pad, n, w.As<float>() + pad,
                                       work.As<float>() + pad, size, info.As<int>() + pad, params_, count),
              ACLSOLVER_STATUS_SUCCESS);
    session_->Synchronize();
    auto check = [](const device::Buffer& buffer, auto& data)
    {
        buffer.Download(data.data(), buffer.Bytes());
        for (int i = 0; i < pad; ++i)
        {
            EXPECT_EQ(data[i], kGuard);
            EXPECT_EQ(data[data.size() - 1 - i], kGuard);
        }
    };
    check(a, matrices);
    check(w, values);
    check(work, scratch);
    check(info, status);
    for (int k = 0; k < count; ++k)
    {
        SCOPED_TRACE(k);
        EXPECT_EQ(status[pad + k], 0);
        EXPECT_FLOAT_EQ(values[pad + k * n], -static_cast<float>(k + 1));
        EXPECT_FLOAT_EQ(values[pad + (k + 1) * n - 1], static_cast<float>(k + 1));
    }
}

TEST_F(SsyevjBatched, EmptyBatchAndEmptyMatrices)
{
    EXPECT_TRUE(Solve({}, 33, 35, kUpper, kVector).empty());
    int sweeps = -1;
    EXPECT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), ACLSOLVER_STATUS_NOT_SUPPORTED);
    const auto empty = Solve(std::vector<Matrix>(9), 0, 1, kLower, kValues);
    for (const auto& result : empty) EXPECT_EQ(result.info, 0);
    EXPECT_EQ(
        aclsolverDnSsyevjBatched(handle_, kVector, kLower, 0, nullptr, 1, nullptr, nullptr, 0, nullptr, params_, 1),
        kInvalid);
    EXPECT_EQ(
        aclsolverDnSsyevjBatched(handle_, kValues, kUpper, 3, nullptr, 3, nullptr, nullptr, -1, nullptr, params_, 0),
        kInvalid);
    // Invalid scalar arguments still have no writable info slot in an empty batch.
    device::Buffer info(sizeof(int));
    device::UploadVector(info, std::vector<int>{-99});
    EXPECT_EQ(aclsolverDnSsyevjBatched(handle_, kVector, kLower, 3, nullptr, 2, nullptr, nullptr, 0, info.As<int>(),
                                       params_, 0),
              kInvalid);
    EXPECT_EQ(device::DownloadVector<int>(info, 1).front(), -99);
}

TEST_F(SsyevjBatched, WorkspaceChecksShapeAndOverflowWithoutAStream)
{
    aclsolverHandle_t unbound = nullptr;
    ASSERT_EQ(aclsolverCreate(&unbound), ACLSOLVER_STATUS_SUCCESS);
    int size = -1;
    auto query = [&](int n, int lda, int count)
    {
        return aclsolverDnSsyevjBatched_bufferSize(unbound, kVector, kUpper, n, nullptr, lda, nullptr, &size, params_,
                                                   count);
    };
    constexpr int max = std::numeric_limits<int>::max();
    EXPECT_EQ(query(-1, 1, 2), kInvalid);
    EXPECT_EQ(query(3, 2, 2), kInvalid);
    EXPECT_EQ(query(0, 0, 0), kInvalid);
    EXPECT_EQ(query(3, 3, -1), kInvalid);
    EXPECT_EQ(query(1, 1, max), kInvalid);
    EXPECT_EQ(query(33, max, max), kInvalid);
    EXPECT_EQ(query(max, max, 1), kInvalid);
    device::Buffer output(sizeof(int));
    EXPECT_EQ(aclsolverDnSsyevjBatched_bufferSize(handle_, kVector, kUpper, 3, nullptr, 3, nullptr, output.As<int>(),
                                                  params_, 2),
              kInvalid);
    EXPECT_EQ(aclsolverDnSsyevjBatched_bufferSize(handle_, kValues, kLower, 3, nullptr, 3, nullptr, &size, nullptr, 2),
              kInvalid);
    EXPECT_EQ(aclsolverDnSsyevjBatched_bufferSize(nullptr, kValues, kLower, 3, nullptr, 3, nullptr, &size, params_, 2),
              ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(size, -1);
    EXPECT_EQ(query(32, 35, 7), ACLSOLVER_STATUS_SUCCESS);
    EXPECT_GT(size, 0);
    EXPECT_EQ(aclsolverDnSsyevjBatched(unbound, kVector, kUpper, 0, nullptr, 1, nullptr, nullptr, 0, output.As<int>(),
                                       params_, 1),
              kInvalid);
    EXPECT_EQ(aclsolverDestroy(unbound), ACLSOLVER_STATUS_SUCCESS);
}

TEST_F(SsyevjBatched, InvalidArgumentsWriteOnlyFirstInfo)
{
    int size = -1;
    ASSERT_EQ(aclsolverDnSsyevjBatched_bufferSize(handle_, kVector, kLower, 3, nullptr, 4, nullptr, &size, params_, 2),
              ACLSOLVER_STATUS_SUCCESS);
    device::Buffer matrices(24 * sizeof(float)), values(6 * sizeof(float)), workspace(size * sizeof(float));
    device::Buffer info(2 * sizeof(int));
    auto* a = matrices.As<float>();
    auto* w = values.As<float>();
    auto* work = workspace.As<float>();
    auto reject = [&](int index, aclsolverEigMode_t mode, aclsolverFillMode_t uplo, int n, float* matrix, int lda,
                      float* eigenvalues, float* scratch, int lwork, aclsolverSyevjInfo_t params, int count)
    {
        SCOPED_TRACE(index);
        device::UploadVector(info, std::vector<int>{-99, -88});
        EXPECT_EQ(aclsolverDnSsyevjBatched(handle_, mode, uplo, n, matrix, lda, eigenvalues, scratch, lwork,
                                           info.As<int>(), params, count),
                  kInvalid);
        EXPECT_EQ(device::DownloadVector<int>(info, 2), (std::vector<int>{-index, -88}));
    };
    reject(1, static_cast<aclsolverEigMode_t>(2), kLower, 3, a, 4, w, work, size, params_, 2);
    reject(2, kVector, static_cast<aclsolverFillMode_t>(2), 3, a, 4, w, work, size, params_, 2);
    reject(3, kVector, kLower, -1, a, 4, w, work, size, params_, 2);
    reject(4, kVector, kLower, 3, nullptr, 4, w, work, size, params_, 2);
    reject(5, kVector, kLower, 3, a, 2, w, work, size, params_, 2);
    // Only the second matrix overlaps these buffers.
    reject(6, kVector, kLower, 3, a, 4, a + 12, work, size, params_, 2);
    reject(7, kVector, kLower, 3, a, 4, w, a + 12, size, params_, 2);
    reject(7, kVector, kLower, 3, a, 4, w, nullptr, size, params_, 2);
    reject(8, kVector, kLower, 3, a, 4, w, work, size - 1, params_, 2);
    reject(10, kVector, kLower, 3, a, 4, w, work, size, nullptr, 2);
    reject(11, kVector, kLower, 3, a, 4, w, work, size, params_, -1);
    // Overflow is reported before validating buffers for the entire batch.
    constexpr int max = std::numeric_limits<int>::max();
    reject(3, kVector, kLower, max, a, max, w, work, size, params_, 1);
    reject(11, kVector, kLower, 1, a, 1, w, work, size, params_, max);
    reject(11, kVector, kLower, 33, a, max, w, work, size, params_, max);
    EXPECT_EQ(aclsolverDnSsyevjBatched(handle_, kVector, kLower, 3, a, 4, w, work, size, nullptr, params_, 2),
              kInvalid);
    EXPECT_EQ(
        aclsolverDnSsyevjBatched(handle_, kVector, kLower, 3, a, 4, w, work, size, matrices.As<int>() + 12, params_, 2),
        kInvalid);
    ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, std::numeric_limits<double>::infinity()),
              ACLSOLVER_STATUS_SUCCESS);
    reject(10, kVector, kLower, 3, a, 4, w, work, size, params_, 2);
    EXPECT_EQ(aclsolverDnSsyevjBatched_bufferSize(handle_, kVector, kLower, 3, nullptr, 4, nullptr, &size, params_, 2),
              kInvalid);
}
}  // namespace
