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
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"
#include "solver_test/framework.h"
#include "solver_test/lapack_reference.h"
#include "solver_test/lu_checks.h"

namespace
{
using namespace solver_test;
using namespace solver_test::device;
using ::testing::Test;
using C = std::complex<float>;
using Z = std::complex<double>;

// LP64 LAPACK with the trailing CHARACTER length of the GNU Fortran ABI.
static_assert(sizeof(int) == 4);
extern "C"
{
    void chetrf_(const char*, int*, C*, int*, int*, C*, int*, int*, size_t);
    void zhetrf_(const char*, int*, Z*, int*, int*, Z*, int*, int*, size_t);
}

template <class T, class Routine>
int RunLapack(Routine hetrf, char uplo, int n, std::vector<T>& matrix, int lda, std::vector<int>& pivots)
{
    int info = 0;
    int lwork = -1;
    T query{};
    hetrf(&uplo, &n, matrix.data(), &lda, pivots.data(), &query, &lwork, &info, 1);
    const double count = std::real(query);
    if (info != 0 || !(count >= 1 && count <= std::numeric_limits<int>::max()))
    {
        throw std::runtime_error("LAPACK HETRF workspace query failed");
    }
    lwork = static_cast<int>(count);
    std::vector<T> work(lwork);
    hetrf(&uplo, &n, matrix.data(), &lda, pivots.data(), work.data(), &lwork, &info, 1);
    return info;
}

template <class T>
constexpr double Eps()
{
    return std::numeric_limits<typename TypeTraits<T>::Real>::epsilon();
}

struct MatrixCase
{
    char type;
    char uplo;
    int n;
    std::string variant;
    int sample;
    bool Upper() const { return uplo == 'U'; }
    int Index(int i) const { return Upper() ? n - 1 - i : i; }
    int Ld() const { return n + (sample % 2 == 0 ? 5 : 0); }
    int Seed() const { return 202612 + 11 * n + 151 * type + uplo + sample * 797; }
    auto Uplo() const { return Upper() ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER; }
    bool Used(int i, int j) const { return i < n && (Upper() ? i <= j : i >= j); }
    int TiedRows() const
    {
        // The 2x2 pivot ends just before the 64-row tail or consumes its first row.
        if (variant == "TailBefore")
        {
            return 66;
        }
        if (variant == "TailCross")
        {
            return 65;
        }
        // With 130 active rows, the block crosses the 32nd or 128th step.
        return variant == "TiedBlock2" ? 130 : 0;
    }

    std::string Name() const
    {
        return std::string(1, type) + "_" + uplo + "_" + variant + "_N" + std::to_string(n) + "_S" +
               std::to_string(sample);
    }
};

std::string Name(const ::testing::TestParamInfo<MatrixCase>& p) { return p.param.Name(); }

void PrintTo(const MatrixCase& m, std::ostream* os) { *os << m.Name(); }

void RecordMetric(const std::string& k, double v)
{
    std::ostringstream s;
    s << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
    Test::RecordProperty(k, s.str());
}

void Metadata(const MatrixCase& m)
{
    Test::RecordProperty("lapack", reference::GetLapackVersion().ToString());
    Test::RecordProperty("routine", m.Name());
    Test::RecordProperty("seed", m.Seed());
    Test::RecordProperty("lda", m.Ld());
}

template <class T>
void CheckOutput(const MatrixCase& m, const std::vector<T>& a, const std::vector<T>& out, const std::vector<T>& ref,
                 bool compare)
{
    ASSERT_TRUE(AllFinite(out));
    ASSERT_TRUE(AllFinite(ref));
    double diff = 0, scale = 0;
    for (int j = 0; j < m.n; ++j)
    {
        for (int i = 0; i < m.Ld(); ++i)
        {
            int p = i + j * m.Ld();
            if (i == j)
            {
                ASSERT_EQ(out[p].imag(), 0);
            }
            if (!m.Used(i, j))
            {
                ASSERT_EQ(out[p], a[p]) << i << "," << j;
            }
            else if (compare)
            {
                diff = std::max(diff, std::abs(PromotedT<T>(out[p]) - PromotedT<T>(ref[p])));
                scale = std::max(scale, std::abs(PromotedT<T>(ref[p])));
            }
        }
    }
    if (compare)
    {
        double rel = diff / std::max(1.0, scale);
        RecordMetric("max_scaled_difference", rel);
        RecordMetric("difference_in_n_eps", rel / (m.n * Eps<T>()));
        EXPECT_LE(rel, 64 * m.n * Eps<T>());
    }
}

template <class T>
void Residual(const std::string& key, const std::vector<PromotedT<T>>& err, int n, double scale)
{
    ASSERT_TRUE(AllFinite(err));
    double norm = OneNorm(err, n, n, n);
    if (scale == 0)
    {
        ASSERT_EQ(norm, 0);
    }
    const double value = scale == 0 ? 0 : norm / (n * Eps<T>() * scale);
    RecordMetric(key, value);
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_LT(value, checks::kLuResidualThreshold) << key;
}

template <class T>
void CheckInfo(int info, int ref, const MatrixCase& m, size_t dev, size_t host)
{
    Test::RecordProperty("dtype", TypeTraits<T>::kName);
    Test::RecordProperty("acl_info", info);
    Test::RecordProperty("lapack_info", ref);
    Test::RecordProperty("workspace_device_bytes", std::to_string(dev));
    Test::RecordProperty("workspace_host_bytes", std::to_string(host));
    const int singular = m.variant == "Singular" ? (m.n / 2 + 1) : 0;
    const int expected = m.variant == "DoubleSingular" ? m.Index(0) + 1 : singular;
    ASSERT_EQ(ref, expected);
    ASSERT_EQ(info, ref);
}

struct Params
{
    aclsolverParams_t value = nullptr;
    Params() { Require(aclsolverDnCreateParams(&value), "create params"); }
    ~Params() { (void)aclsolverDnDestroyParams(value); }
    Params(const Params&) = delete;
    Params& operator=(const Params&) = delete;
};

// Add L[:, k:end] D[k:end, k:end] L[:, k:end]^H for one 1x1 or 2x2 block.
// Only one triangle of each Hermitian pivot block is stored.
template <class T>
void AccumulateBlock(const MatrixCase& m, const std::vector<T>& factor, int k, int end,
                     std::vector<PromotedT<T>>& result)
{
    using P = PromotedT<T>;
    const int n = m.n;
    auto at = [&](int i, int j) { return P(factor[m.Index(i) + m.Index(j) * m.Ld()]); };
    auto l = [&](int i, int j) { return i > end ? at(i, j) : P(i == j); };
    for (int col = k; col <= end; ++col)
    {
        for (int row = k; row <= end; ++row)
        {
            const P d = row >= col ? at(row, col) : std::conj(at(col, row));
            for (int j = k; j < n; ++j)
            {
                const P dl = d * std::conj(l(j, col));
                for (int i = k; i < n; ++i)
                {
                    result[i + j * n] += l(i, row) * dl;
                }
            }
        }
    }
}

// Reverse each elimination step, including both symmetric interchanges.
// UPPER is LOWER with both axes reversed.
template <class T, class Index>
void Reconstruct(const std::string& key, const MatrixCase& m, const std::vector<T>& a, const std::vector<T>& factor,
                 const std::vector<Index>& piv)
{
    using P = PromotedT<T>;
    int n = m.n, ld = m.Ld();
    std::vector<P> result(n * n), original(n * n);
    for (int end = n - 1; end >= 0;)
    {
        int64_t p = piv[m.Index(end)];
        ASSERT_NE(p, 0);
        ASSERT_GE(p, -n);
        ASSERT_LE(p, n);
        int k = p < 0 ? end - 1 : end;
        ASSERT_GE(k, 0);
        if (k != end)
        {
            ASSERT_EQ(piv[m.Index(k)], p);
        }
        int sw = m.Index(static_cast<int>(std::abs(p)) - 1);
        ASSERT_GE(sw, end);
        AccumulateBlock(m, factor, k, end, result);
        for (int j = k; j < n; ++j)
        {
            std::swap(result[end + j * n], result[sw + j * n]);
        }
        for (int i = k; i < n; ++i)
        {
            std::swap(result[i + end * n], result[i + sw * n]);
        }
        end = k - 1;
    }
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            original[i + j * n] = P(a[m.Index(std::max(i, j)) + m.Index(std::min(i, j)) * ld]);
            if (i < j)
            {
                original[i + j * n] = std::conj(original[i + j * n]);
            }
            result[i + j * n] -= original[i + j * n];
        }
    }
    Residual<T>(key, result, n, OneNorm(original, n, n, n));
}

constexpr int kNearOffset = 30;
constexpr int kFarOffset = 64;

template <class T>
void SetParallelPivots(const MatrixCase& m, std::vector<T>& a)
{
    auto elem = [&](int i, int j) -> T& { return a[m.Index(i) + m.Index(j) * m.Ld()]; };
    if (m.variant == "DoubleSingular")
    {
        // A second zero pivot in the tail must not replace the first singular index.
        for (int i = 0; i < m.n; ++i)
        {
            elem(i, 0) = T{};
            elem(m.n - 1, i) = T{};
        }
        return;
    }
    const int k = m.n - m.TiedRows();
    if (k < 0 || m.TiedRows() <= kFarOffset)
    {
        throw std::invalid_argument("matrix too small for tied block");
    }
    // Isolate the leading pivots so the two candidates have exactly equal 1-norms at step k.
    for (int j = 0; j < k; ++j)
    {
        for (int i = j + 1; i < m.n; ++i)
        {
            elem(i, j) = T{};
        }
    }
    elem(k, k) = T{};
    elem(k + kNearOffset, k) = T(1, -2);
    elem(k + kFarOffset, k) = T(-2, 1);
    const int selected = k + (m.Upper() ? kFarOffset : kNearOffset);
    elem(selected, selected) = T{};
}

template <class T>
std::vector<T> MakeMatrix(const MatrixCase& m)
{
    const int n = m.n;
    Rng rng(m.Seed());
    std::vector<T> a(m.Ld() * n, T(-91));
    auto elem = [&](int i, int j) -> T& { return a[m.Index(i) + m.Index(j) * m.Ld()]; };
    for (int j = 0; j < n; ++j)
    {
        for (int i = j; i < n; ++i)
        {
            T value = rng.Next<T>();
            if (m.variant != "Random")
            {
                value /= T(n + 1);
                if (i == j)
                {
                    value += T(i % 2 ? -4 : 5);
                }
            }
            elem(i, j) = i == j ? T(value.real()) : value;
        }
    }
    if (m.TiedRows() != 0 || m.variant == "DoubleSingular")
    {
        SetParallelPivots(m, a);
    }
    if (m.variant == "Swap" || m.variant == "Block2")
    {
        elem(0, 0) = T{};
        elem(n - 1, 0) = T(1, -2);
        if (m.variant == "Block2")
        {
            elem(n - 1, n - 1) = T{};
        }
    }
    if (m.variant == "Singular")
    {
        const int zero = m.Index(n / 2);
        for (int i = 0; i < n; ++i)
        {
            elem(std::max(zero, i), std::min(zero, i)) = T{};
        }
    }
    return a;
}

void CheckReferencePivots(const MatrixCase& m, const std::vector<int>& pivRef)
{
    const int n = m.n;
    // LAPACK does not provide a no-pivot switch: use only matrices whose
    // reference pivot sequence is the identity for this comparison.
    if (m.variant == "NoPivot")
    {
        for (int i = 0; i < n; ++i)
        {
            ASSERT_EQ(pivRef[i], i + 1);
        }
    }
    if (m.variant == "Block2")
    {
        ASSERT_EQ(pivRef[m.Index(0)], -(m.Index(n - 1) + 1));
    }
    if (m.variant == "Swap")
    {
        ASSERT_EQ(pivRef[m.Index(0)], m.Index(n - 1) + 1);
    }
    if (m.TiedRows() != 0)
    {
        const int k = n - m.TiedRows();
        // LAPACK selects the first physical row even when logical indices run backwards.
        const int row = std::min(m.Index(k + kNearOffset), m.Index(k + kFarOffset));
        ASSERT_EQ(pivRef[m.Index(k)], -(row + 1));
        ASSERT_EQ(pivRef[m.Index(k + 1)], -(row + 1));
    }
}

std::vector<int64_t> ReadPivots(const Buffer& ipiv, int n)
{
    if (ipiv.Bytes() != 0)
    {
        return DownloadVector<int64_t>(ipiv, n);
    }
    std::vector<int64_t> identity(n);
    std::iota(identity.begin(), identity.end(), 1);
    return identity;
}

template <class T, class Routine>
void Factor(Session& session, const MatrixCase& m, Routine hetrf, aclsolverDataType_t type)
{
    const int n = m.n;
    const int ld = m.Ld();
    const bool noPivot = m.variant == "NoPivot";
    const auto a = MakeMatrix<T>(m);
    auto ref = a;
    std::vector<int> pivRef(n);
    int expected = RunLapack(hetrf, m.uplo, n, ref, ld, pivRef);
    ASSERT_NO_FATAL_FAILURE(CheckReferencePivots(m, pivRef));

    Params params;
    Buffer matrix(a.size() * sizeof(T)), info(sizeof(int)), ipiv(noPivot ? 0 : n * sizeof(int64_t));
    UploadVector(matrix, a);
    UploadVector(info, std::vector<int>{-9999});
    size_t d = 0, h = 0;
    ASSERT_EQ(aclsolverDnXhetrf_bufferSize(session.Handle(), params.value, m.Uplo(), n, type, matrix.Get(), ld,
                                           ipiv.As<int64_t>(), type, &d, &h),
              ACLSOLVER_STATUS_SUCCESS);
    const size_t pivotBytes = noPivot ? 0U : sizeof(int64_t) * n;
    constexpr bool onHost = sizeof(typename TypeTraits<T>::Real) == sizeof(double);
    ASSERT_EQ(d, 0U);
    ASSERT_EQ(h, onHost ? sizeof(T) * n * n + pivotBytes : 0U);
    Buffer work(d);
    std::vector<double> host((h + sizeof(double) - 1) / sizeof(double));
    ASSERT_EQ(aclsolverDnXhetrf(session.Handle(), params.value, m.Uplo(), n, type, matrix.Get(), ld, ipiv.As<int64_t>(),
                                type, work.Get(), d, host.data(), h, info.As<int>()),
              ACLSOLVER_STATUS_SUCCESS);
    session.Synchronize();
    int result = DownloadVector<int>(info, 1).front();
    ASSERT_NO_FATAL_FAILURE(CheckInfo<T>(result, expected, m, d, h));
    auto out = DownloadVector<T>(matrix, a.size());
    const auto piv = ReadPivots(ipiv, n);
    // Random matrices may admit different valid pivots. Compare factors only
    // for matching sequences and always check the two reconstruction residuals.
    const bool same = std::equal(piv.begin(), piv.end(), pivRef.begin());
    Test::RecordProperty("pivot_match", noPivot ? "implicit" : (same ? "yes" : "no"));
    if (m.variant != "Random")
    {
        EXPECT_TRUE(same);
    }
    ASSERT_NO_FATAL_FAILURE(CheckOutput(m, a, out, ref, same));
    Reconstruct("acl_residual", m, a, out, piv);
    Reconstruct("lapack_residual", m, a, ref, pivRef);
}

class HetrfLapack : public ::testing::TestWithParam<MatrixCase>
{
   public:
    static void SetUpTestSuite() { session_ = std::make_unique<Session>(DeviceIdFromEnvironment()); }
    static void TearDownTestSuite() { session_.reset(); }

   protected:
    inline static std::unique_ptr<Session> session_;
};

TEST_P(HetrfLapack, Compare)
{
    const auto& m = GetParam();
    Metadata(m);
    switch (m.type)
    {
        case 'C':
            Factor<C>(*session_, m, chetrf_, ACLSOLVER_C_32F);
            break;
        case 'Z':
            Factor<Z>(*session_, m, zhetrf_, ACLSOLVER_C_64F);
            break;
        default:
            FAIL();
    }
}

std::vector<MatrixCase> Cases()
{
    std::vector<MatrixCase> cases;
    for (char type : {'C', 'Z'})
    {
        for (char uplo : {'L', 'U'})
        {
            for (int n : {1, 2, 5, 17, 33, 65, 129, 257})
            {
                for (auto variant : {"Dominant", "Random", "Singular", "NoPivot"})
                {
                    cases.push_back({type, uplo, n, variant, 0});
                }
                cases.push_back({type, uplo, n, "Random", 1});
                if (n > 1)
                {
                    cases.push_back({type, uplo, n, "Block2", 0});
                    cases.push_back({type, uplo, n, "Swap", 0});
                }
            }
        }
    }
    return cases;
}

#include "st/xhetrf_cases.inc"

INSTANTIATE_TEST_SUITE_P(Reference, HetrfLapack, ::testing::ValuesIn(Cases()), Name);
}  // namespace
