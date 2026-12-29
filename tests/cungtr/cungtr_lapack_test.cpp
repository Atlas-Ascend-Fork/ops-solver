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
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"
#include "solver_test/lapack_reference.h"

namespace
{
using namespace solver_test::device;
using T = std::complex<float>;
using Wide = std::complex<double>;
using DeviceT = aclsolverFloatComplex;

// LP64 LAPACK with a trailing CHARACTER length for the GNU Fortran ABI.
extern "C"
{
    void chetrd_(const char*, int*, T*, int*, float*, float*, T*, T*, int*, int*, size_t);
    void cungtr_(const char*, int*, T*, int*, T*, T*, int*, int*, size_t);
}

struct Case
{
    char uplo;
    int n;
    int pad;
    std::string variant;
    int seed;
};

std::string Name(const ::testing::TestParamInfo<Case>& p)
{
    const auto& m = p.param;
    return std::string(1, m.uplo) + "_" + m.variant + "_N" + std::to_string(m.n) + "_Pad" + std::to_string(m.pad);
}

Wide Adjoint(Wide value) { return std::conj(value); }

std::vector<T> Matrix(const Case& m)
{
    const int ld = m.n + m.pad;
    std::vector<T> a(m.n * ld, T{-77});
    std::mt19937 engine(m.seed);
    std::uniform_real_distribution<float> sample(-1, 1);
    const float scale = m.variant == "Small" ? 1e-12f : (m.variant == "Large" ? 1e12f : 1.0f);
    for (int j = 0; j < m.n; ++j)
    {
        a[j * ld + j] = T{scale * sample(engine)};
        for (int i = j + 1; i < m.n; ++i)
        {
            T x = scale * T{sample(engine), sample(engine)};
            if (m.variant == "Diagonal" || (m.variant == "Tridiagonal" && i > j + 1))
            {
                x = T{};
            }
            a[i + j * ld] = x;
            a[j + i * ld] = static_cast<T>(Adjoint(x));
        }
    }
    return a;
}

// Neither the tridiagonal nor the opposite triangle encodes Q.
void PoisonUnusedEntries(std::vector<T>& packed, int n, int ld, bool upper)
{
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            if (upper ? i >= j - 1 : i <= j + 1)
            {
                packed[i + j * ld] = T{std::numeric_limits<float>::quiet_NaN()};
            }
        }
    }
}

// Skip the last and first reflectors of adjacent panels. Only the device sees the inactive vectors as NaNs.
void DisablePanelEdges(const Case& m, std::vector<T>& packed, std::vector<T>& tau)
{
    constexpr int panel = 16;
    const int ld = m.n + m.pad;
    for (int width = panel; width < m.n; ++width)
    {
        if (width % panel > 1)
        {
            continue;
        }
        const int source = m.uplo == 'U' ? width : m.n - width - 1;
        tau[m.uplo == 'U' ? source - 1 : source] = T{};
        for (int i = 0; i < m.n; ++i)
        {
            packed[source * ld + i] = T{std::numeric_limits<float>::quiet_NaN()};
        }
    }
}

void CheckQ(const Case& m, const std::vector<T>& actual, const std::vector<T>& expected)
{
    const int ld = m.n + m.pad;
    const double scale = m.n * std::numeric_limits<float>::epsilon();
    double maxDiff = 0;
    double gramNorm = 0;
    for (int j = 0; j < m.n; ++j)
    {
        double columnSum = 0;
        for (int i = 0; i < m.n; ++i)
        {
            const int pos = i + j * ld;
            const double diff = std::abs(Wide(actual[pos]) - Wide(expected[pos]));
            ASSERT_TRUE(std::isfinite(diff)) << i << "," << j;
            maxDiff = std::max(maxDiff, diff);
            Wide dot{};
            for (int k = 0; k < m.n; ++k)
            {
                dot += Adjoint(actual[k + i * ld]) * Wide(actual[k + j * ld]);
            }
            columnSum += std::abs(dot - (i == j ? 1.0 : 0.0));
        }
        gramNorm = std::max(gramNorm, columnSum);
        for (int i = m.n; i < ld; ++i)
        {
            ASSERT_EQ(actual[i + j * ld], T{-77});
        }
    }
    ::testing::Test::RecordProperty("max_diff", std::to_string(maxDiff));
    ::testing::Test::RecordProperty("gram_residual", std::to_string(gramNorm / scale));
    EXPECT_LE(maxDiff, 8 * scale);
    EXPECT_LT(gramNorm / scale, 30);
}

class CungtrLapack : public ::testing::TestWithParam<Case>
{
   public:
    static void SetUpTestSuite() { session_ = std::make_unique<Session>(DeviceIdFromEnvironment()); }
    static void TearDownTestSuite() { session_.reset(); }

   protected:
    inline static std::unique_ptr<Session> session_;
};

TEST_P(CungtrLapack, Compare)
{
    const auto& m = GetParam();
    RecordProperty("lapack", solver_test::reference::GetLapackVersion().ToString());
    RecordProperty("seed", m.seed);
    int n = m.n;
    int ld = n + m.pad;
    const bool upper = m.uplo == 'U';
    const auto uplo = upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    auto ref = Matrix(m);
    std::vector<float> d(n), e(n);
    std::vector<T> tau(n);
    int refInfo = -99;
    int refLwork = 64 * n;
    std::vector<T> refWork(refLwork);
    chetrd_(&m.uplo, &n, ref.data(), &ld, d.data(), e.data(), tau.data(), refWork.data(), &refLwork, &refInfo, 1);
    ASSERT_EQ(refInfo, 0);
    auto packed = ref;
    if (m.variant == "Mixed")
    {
        DisablePanelEdges(m, packed, tau);
    }
    cungtr_(&m.uplo, &n, ref.data(), &ld, tau.data(), refWork.data(), &refLwork, &refInfo, 1);
    ASSERT_EQ(refInfo, 0);
    tau.resize(n - 1);
    PoisonUnusedEntries(packed, n, ld, upper);
    Buffer matrix(packed.size() * sizeof(T)), factors(tau.size() * sizeof(T)), info(sizeof(int));
    UploadVector(matrix, packed);
    UploadVector(factors, tau);
    UploadVector(info, std::vector<int>{-99});
    int lwork = -1;
    ASSERT_EQ(aclsolverDnCungtr_bufferSize(session_->Handle(), uplo, n, matrix.As<DeviceT>(), ld, factors.As<DeviceT>(),
                                           &lwork),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(lwork, n - 1);
    Buffer work(lwork * sizeof(T));
    ASSERT_EQ(aclsolverDnCungtr(session_->Handle(), uplo, n, matrix.As<DeviceT>(), ld, factors.As<DeviceT>(),
                                work.As<DeviceT>(), lwork, info.As<int>()),
              ACLSOLVER_STATUS_SUCCESS);
    session_->Synchronize();
    ASSERT_EQ(DownloadVector<int>(info, 1).front(), 0);
    EXPECT_EQ(DownloadVector<T>(factors, tau.size()), tau);
    CheckQ(m, DownloadVector<T>(matrix, packed.size()), ref);
}

#include "st/cungtr_cases.inc"
}  // namespace
