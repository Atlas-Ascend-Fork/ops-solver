/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "solver_test/device.h"
#include "solver_test/framework.h"
#include "solver_test/lapack_reference.h"

namespace bk_test
{
using namespace solver_test;
using namespace solver_test::device;
using C = std::complex<float>;
using Z = std::complex<double>;

struct MatrixCase
{
    char type;
    char uplo;
    int n;
    int nrhs;
    std::string variant;
    int pad;

    int Index(int i) const { return uplo == 'L' ? i : n - 1 - i; }
    auto Uplo() const { return uplo == 'L' ? ACLSOLVER_FILL_MODE_LOWER : ACLSOLVER_FILL_MODE_UPPER; }
    int Seed() const { return 62523 + 11 * n + 151 * type + uplo + 31 * nrhs + pad; }
};

inline std::string Name(const ::testing::TestParamInfo<MatrixCase>& p)
{
    const auto& m = p.param;
    return std::string(1, m.type) + "_" + m.uplo + "_" + m.variant + "_N" + std::to_string(m.n) + "_R" +
           std::to_string(m.nrhs) + "_P" + std::to_string(m.pad);
}

template <bool Hermitian, class T>
T Mirror(T x)
{
    if constexpr (Hermitian)
    {
        return std::conj(x);
    }
    return x;
}

template <bool Hermitian, class T>
std::vector<T> Matrix(const MatrixCase& m, int ld, Rng& rng)
{
    std::vector<T> a(ld * m.n, T(-91));
    auto entry = [&](int i, int j) -> T& { return a[m.Index(i) + m.Index(j) * ld]; };
    for (int j = 0; j < m.n; ++j)
    {
        for (int i = j; i < m.n; ++i)
        {
            T x = rng.Next<T>();
            if (m.variant != "Random")
            {
                x /= T(m.n + 1);
                if (i == j)
                {
                    x += T(i % 2 ? -4 : 5);
                }
            }
            entry(i, j) = Hermitian && i == j ? T(std::real(x)) : x;
        }
    }
    if (m.variant == "Swap" || m.variant == "Block2")
    {
        entry(0, 0) = T{};
        entry(m.n - 1, 0) = T(2);
        if constexpr (TypeTraits<T>::kComplex)
        {
            entry(m.n - 1, 0) += T(0, 1);
        }
        if (m.variant == "Block2")
        {
            entry(m.n - 1, m.n - 1) = T{};
        }
    }
    return a;
}

template <bool Hermitian, class T>
void Compare(const MatrixCase& m, const std::vector<T>& a, int lda, const std::vector<T>& b, int ldb,
             const std::vector<T>& x, const std::vector<T>& ref)
{
    ASSERT_TRUE(AllFinite(x));
    ASSERT_TRUE(AllFinite(ref));
    using P = PromotedT<T>;
    const double eps = std::numeric_limits<typename TypeTraits<T>::Real>::epsilon();
    double error = 0, scale = 0, residual = 0;
    for (int j = 0; j < m.nrhs; ++j)
    {
        for (int i = 0; i < m.n; ++i)
        {
            const int p = i + j * ldb;
            error = std::max(error, std::abs(P(x[p]) - P(ref[p])));
            scale = std::max(scale, std::abs(P(ref[p])));
            P r = -P(b[p]);
            double denominator = std::abs(r);
            for (int k = 0; k < m.n; ++k)
            {
                const P coeff =
                    (m.uplo == 'L' ? i >= k : i <= k) ? P(a[i + k * lda]) : Mirror<Hermitian>(P(a[k + i * lda]));
                const P term = coeff * P(x[k + j * ldb]);
                r += term;
                denominator += std::abs(term);
            }
            residual = std::max(residual, std::abs(r) / std::max(denominator, std::numeric_limits<double>::min()));
        }
        for (int i = m.n; i < ldb; ++i)
        {
            ASSERT_EQ(x[i + j * ldb], b[i + j * ldb]);
        }
    }
    const double units = error / std::max(1.0, scale) / (m.n * eps);
    ::testing::Test::RecordProperty("difference_in_n_eps", std::to_string(units));
    ::testing::Test::RecordProperty("backward_error_in_n_eps", std::to_string(residual / (m.n * eps)));
    EXPECT_LE(units, 64);
    EXPECT_LE(residual, 64 * m.n * eps);
}

inline void CheckPivots(const MatrixCase& m, const std::vector<int>& piv)
{
    if (m.variant == "NoPivot")
    {
        for (int i = 0; i < m.n; ++i)
        {
            ASSERT_EQ(piv[i], i + 1);
        }
    }
    if (m.variant == "Swap" || m.variant == "Block2")
    {
        const int target = m.Index(m.n - 1) + 1;
        ASSERT_EQ(piv[m.Index(0)], m.variant == "Swap" ? target : -target);
    }
}

template <class T>
std::vector<T> RightHandSides(const MatrixCase& m, int ldb, Rng& rng)
{
    std::vector<T> b(ldb * m.nrhs, T(37));
    for (int j = 0; j < m.nrhs; ++j)
    {
        for (int i = 0; i < m.n; ++i)
        {
            b[i + j * ldb] = rng.Next<T>();
        }
    }
    return b;
}

template <bool Hermitian, class T, class Factor, class Solve, class Api>
void Run(Session& session, const MatrixCase& m, Factor factor, Solve solve, aclsolverDataType_t type, Api api)
{
    int n = m.n, nrhs = m.nrhs;
    int lda = n + m.pad, ldb = n + 2 * m.pad;
    Rng rng(m.Seed());
    const auto a = Matrix<Hermitian, T>(m, lda, rng);
    auto packed = a;
    std::vector<int> piv(n);
    int lwork = n * 128, status = -1;
    std::vector<T> work(lwork);
    factor(&m.uplo, &n, packed.data(), &lda, piv.data(), work.data(), &lwork, &status, 1);
    ASSERT_EQ(status, 0);
    ASSERT_NO_FATAL_FAILURE(CheckPivots(m, piv));
    const auto b = RightHandSides<T>(m, ldb, rng);
    auto ref = b;
    solve(&m.uplo, &n, &nrhs, packed.data(), &lda, piv.data(), ref.data(), &ldb, &status, 1);
    ASSERT_EQ(status, 0);

    const bool noPivot = m.variant == "NoPivot";
    const std::vector<int64_t> indices(piv.begin(), piv.end());
    Buffer matrix(packed.size() * sizeof(T)), rhs(b.size() * sizeof(T)), info(sizeof(int));
    Buffer ipiv(noPivot ? 0 : n * sizeof(int64_t));
    UploadVector(matrix, packed);
    UploadVector(rhs, b);
    UploadVector(info, std::vector<int>{-999});
    if (!noPivot)
    {
        UploadVector(ipiv, indices);
    }
    ::testing::Test::RecordProperty("lapack", reference::GetLapackVersion().ToString());
    ::testing::Test::RecordProperty("seed", m.Seed());
    constexpr bool fp64 = sizeof(typename TypeTraits<T>::Real) == sizeof(double);
    const size_t expected = fp64 ? sizeof(T) * n * (n + 1) + ipiv.Bytes() : 0;
    ASSERT_NO_FATAL_FAILURE(api(session.Handle(), m, type, matrix.Get(), lda, ipiv.As<int64_t>(), rhs.Get(), ldb,
                                expected, info.As<int>()));
    session.Synchronize();
    ASSERT_EQ(DownloadVector<int>(info, 1).front(), 0);
    EXPECT_EQ(DownloadVector<T>(matrix, packed.size()), packed);
    if (!noPivot)
    {
        EXPECT_EQ(DownloadVector<int64_t>(ipiv, n), indices);
    }
    Compare<Hermitian>(m, a, lda, b, ldb, DownloadVector<T>(rhs, b.size()), ref);
}
}  // namespace bk_test
