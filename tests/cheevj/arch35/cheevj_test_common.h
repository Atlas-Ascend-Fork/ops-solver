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
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "cann_ops_solver.h"
#include "solver_test/device.h"
#include "solver_test/framework.h"

namespace cheevj_test
{
namespace device = solver_test::device;
using Complex = std::complex<float>;
using Double = std::complex<double>;
using Matrix = std::vector<Complex>;
using ApiComplex = aclsolverFloatComplex;
constexpr auto kVector = ACLSOLVER_EIG_MODE_VECTOR;
constexpr auto kNoVector = ACLSOLVER_EIG_MODE_NOVECTOR;
constexpr auto kLower = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto kUpper = ACLSOLVER_FILL_MODE_UPPER;
constexpr auto kInvalid = ACLSOLVER_STATUS_INVALID_VALUE;
constexpr auto kSuccess = ACLSOLVER_STATUS_SUCCESS;
constexpr double kEps = std::numeric_limits<float>::epsilon();
constexpr double kThreshold = 60.0;  // LAPACK Hermitian eigenproblem test threshold.

enum class MatrixType
{
    kZero,
    kIndefinite,
    kRepeated,
    kRankOne,
    kTridiagonal,
    kDense,
    kClustered,
    kMixedScale
};

struct CheevjCase
{
    std::string name;
    MatrixType type;
    aclsolverFillMode_t uplo;
    int n;
    int batchSize = 1;
    int scaleExponent;
    int sortEig = 1;
};

inline std::string CaseName(const ::testing::TestParamInfo<CheevjCase>& info) { return info.param.name; }

inline void PrintTo(const CheevjCase& p, std::ostream* out)
{
    *out << p.name << " n=" << p.n << " uplo=" << (p.uplo == kLower ? "LOWER" : "UPPER") << " scale=2^"
         << p.scaleExponent;
    if (p.batchSize > 1) *out << " batchSize=" << p.batchSize << " sortEig=" << p.sortEig;
}

inline void ValidateCase(const CheevjCase& p, bool batched)
{
    // Packed VECTOR matrices have lda=n+3. RunBatch uses int offsets for the entire batch.
    constexpr int limit = std::numeric_limits<int>::max();
    if (p.n <= 0 || p.n > limit / p.n - 3) throw std::invalid_argument("invalid matrix order n");
    if (p.batchSize <= 0 || p.batchSize > limit / p.n / (p.n + 3)) throw std::invalid_argument("invalid batch_size");
    if (p.sortEig != 0 && p.sortEig != 1) throw std::invalid_argument("sort_eig must be 0 or 1");
    if (p.type == MatrixType::kIndefinite && p.n != 2) throw std::invalid_argument("INDEFINITE requires n=2");
    if (p.type == MatrixType::kRepeated && p.n != 3) throw std::invalid_argument("REPEATED requires n=3");
    if (p.type == MatrixType::kMixedScale && (!batched || p.batchSize < 2))
        throw std::invalid_argument("MIXED_SCALE requires a batch of at least two matrices");
    if (p.scaleExponent < -149 || p.scaleExponent > 127)
        throw std::invalid_argument("scale_exponent out of FP32 range");
    if (p.scaleExponent != 0 && p.type != MatrixType::kDense && p.type != MatrixType::kClustered)
        throw std::invalid_argument("only DENSE and CLUSTERED support a nonzero scale_exponent");
}

inline CheevjCase ParseCase(const std::string& line, bool batched)
{
    static const std::map<std::string, MatrixType> types = {{"ZERO", MatrixType::kZero},
                                                            {"INDEFINITE", MatrixType::kIndefinite},
                                                            {"REPEATED", MatrixType::kRepeated},
                                                            {"RANK_ONE", MatrixType::kRankOne},
                                                            {"TRIDIAGONAL", MatrixType::kTridiagonal},
                                                            {"DENSE", MatrixType::kDense},
                                                            {"CLUSTERED", MatrixType::kClustered},
                                                            {"MIXED_SCALE", MatrixType::kMixedScale}};
    CheevjCase p{};
    std::istringstream row(line);
    std::string type, uplo;
    if (!std::getline(row, p.name, ',') || !std::getline(row, type, ',') || !std::getline(row, uplo, ','))
        throw std::invalid_argument("expected case_name,matrix_type,uplo");
    const auto readInt = [&](const char* field, bool last = false)
    {
        int value;
        if (!(row >> std::noskipws >> value) || (last ? !row.eof() : row.get() != ','))
            throw std::invalid_argument(std::string("invalid or missing integer column ") + field);
        return value;
    };
    p.n = readInt("n");
    if (batched) p.batchSize = readInt("batch_size");
    p.scaleExponent = readInt("scale_exponent", !batched);
    if (batched) p.sortEig = readInt("sort_eig", true);

    if (p.name.empty() ||
        !std::all_of(p.name.begin(), p.name.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; }))
        throw std::invalid_argument("case_name must contain only letters, digits and underscores");
    if (uplo != "LOWER" && uplo != "UPPER") throw std::invalid_argument("uplo must be LOWER or UPPER");
    p.uplo = uplo == "LOWER" ? kLower : kUpper;
    const auto kind = types.find(type);
    if (kind == types.end()) throw std::invalid_argument("unknown matrix_type");
    p.type = kind->second;
    ValidateCase(p, batched);
    return p;
}

inline std::vector<CheevjCase> ReadCases(std::istream& input, bool batched)
{
    const char* header = batched ? "case_name,matrix_type,uplo,n,batch_size,scale_exponent,sort_eig"
                                 : "case_name,matrix_type,uplo,n,scale_exponent";
    std::set<std::string> names;
    std::vector<CheevjCase> cases;
    std::string line;
    size_t lineNumber = 1;
    try
    {
        if (!input) throw std::invalid_argument("cannot open Cheevj case file");
        std::getline(input, line);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line != header) throw std::invalid_argument("invalid Cheevj CSV header");
        while (std::getline(input, line))
        {
            ++lineNumber;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            cases.push_back(ParseCase(line, batched));
            if (!names.insert(cases.back().name).second) throw std::invalid_argument("duplicate case_name");
        }
        if (input.bad()) throw std::invalid_argument("failed to read Cheevj case file");
        if (cases.empty()) throw std::invalid_argument("Cheevj case file contains no cases");
    }
    catch (const std::invalid_argument& error)
    {
        throw std::invalid_argument(std::to_string(lineNumber) + ": " + error.what());
    }
    return cases;
}

// Load at GoogleTest registration so a malformed table also fails --gtest_list_tests.
inline std::vector<CheevjCase> LoadCases(const char* path, bool batched)
{
    std::ifstream input(path);
    try
    {
        return ReadCases(input, batched);
    }
    catch (const std::invalid_argument& error)
    {
        std::cerr << path << ':' << error.what() << '\n';
        std::exit(EXIT_FAILURE);
    }
}

extern "C" void zheev_(const char* jobz, const char* uplo, const int* n, Double* a, const int* lda, double* w,
                       Double* work, const int* lwork, double* rwork, int* info);

inline std::vector<double> ReferenceSpectrum(const Matrix& input, int n)
{
    if (n <= 0 || input.size() != static_cast<size_t>(n) * n)
        throw std::invalid_argument("ZHEEV requires a nonempty square matrix");
    std::vector<Double> a(input.begin(), input.end());
    const int lwork = 2 * n - 1;
    std::vector<Double> work(lwork);
    std::vector<double> w(n), rwork(3 * n - 2);
    int info = 0;
    zheev_("N", "L", &n, a.data(), &n, w.data(), work.data(), &lwork, rwork.data(), &info);
    if (info != 0) throw std::runtime_error("ZHEEV failed with info=" + std::to_string(info));
    return w;
}

// Check the 1-norm bound on every column of A - Q diag(w) Q^H and I - Q Q^H.
inline void CheckUnitaryDecomposition(const Matrix& a, const Matrix& q, const std::vector<float>& w)
{
    const size_t n = w.size();
    ASSERT_EQ(a.size(), n * n);
    ASSERT_EQ(q.size(), n * n);
    const double norm = std::max<double>(std::numeric_limits<float>::min(), solver_test::OneNorm(a, n, n, n));
    for (size_t col = 0; col < n; ++col)
    {
        double reconstruction = 0;
        double unitarity = 0;
        for (size_t row = 0; row < n; ++row)
        {
            Double projected{};
            Double product{};
            for (size_t k = 0; k < n; ++k)
            {
                const Double term = Double(q[k * n + row]) * std::conj(Double(q[k * n + col]));
                projected += term * static_cast<double>(w[k]);
                product += term;
            }
            reconstruction += std::abs(Double(a[col * n + row]) - projected);
            unitarity += std::abs(product - (col == row ? 1.0 : 0.0));
        }
        EXPECT_LT(reconstruction, kThreshold * n * kEps * norm) << col;
        EXPECT_LT(unitarity, kThreshold * n * kEps) << col;
    }
}

inline Matrix Dense(int n, float scale = 1.0f, int seed = 304)
{
    solver_test::Rng rng(seed + n);
    Matrix a(n * n);
    for (int col = 0; col < n; ++col)
    {
        a[col * (n + 1)] = rng.Next<float>() * scale;
        for (int row = col + 1; row < n; ++row)
        {
            const auto value = rng.Next<Complex>() * scale;
            a[col * n + row] = value;
            a[row * n + col] = std::conj(value);
        }
    }
    return a;
}

inline Matrix RankOne(int n)
{
    Matrix a(n * n);
    const auto phase = [](int i) { return i % 2 ? Complex{0, 1} : Complex{1, 0}; };
    for (int col = 0; col < n; ++col)
    {
        for (int row = 0; row < n; ++row) a[col * n + row] = phase(row) * std::conj(phase(col));
    }
    return a;
}

inline Matrix Tridiagonal(int n)
{
    Matrix a(n * n);
    for (int i = 0; i < n; ++i)
    {
        a[i * (n + 1)] = 2;
        if (i == 0) continue;
        a[(i - 1) * n + i] = {0, 1};
        a[i * n + i - 1] = {0, -1};
    }
    return a;
}

inline Matrix GenerateMatrix(const CheevjCase& p, int index = 0)
{
    const int n = p.n;
    const int seed = p.batchSize == 1 ? 304 : 317 + index;
    switch (p.type)
    {
        case MatrixType::kZero:
            return Matrix(n * n);
        case MatrixType::kIndefinite:
            return {2, {3, 4}, {3, -4}, 2};
        case MatrixType::kRepeated:
            return {3, 0, 0, 0, -2, 0, 0, 0, 3};
        case MatrixType::kRankOne:
            return RankOne(n);
        case MatrixType::kTridiagonal:
            return Tridiagonal(n);
        case MatrixType::kDense:
        case MatrixType::kClustered:
        {
            auto a = Dense(n, std::ldexp(1.0f, p.scaleExponent), seed);
            if (p.type == MatrixType::kClustered)
            {
                for (int i = 0; i < n; ++i) a[i * (n + 1)] += 1.0f;
            }
            return a;
        }
        case MatrixType::kMixedScale:
            // Keep different scales in one launch to catch cross-matrix state leakage.
            if (index == 1) return Matrix(n * n);
            if (index == 2) return Dense(n, 0x1p-100f, seed);
            if (index == 3) return Dense(n, 0x1p105f, seed);
            return Dense(n, 1.0f, seed);
    }
    throw std::invalid_argument("unknown Cheevj matrix type");
}

struct Result
{
    std::vector<float> w;
    Matrix q;
    int info = -1;
    int sweeps = -1;
    double residual = -1;
};

class CheevjFixture : public ::testing::Test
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
        ASSERT_EQ(aclsolverDnCreateSyevjInfo(&params_), kSuccess);
    }
    void TearDown() override
    {
        if (params_)
        {
            EXPECT_EQ(aclsolverDnDestroySyevjInfo(params_), kSuccess);
        }
    }

    Result Solve(const Matrix& input, int n, aclsolverFillMode_t uplo, aclsolverEigMode_t mode) const;

    aclsolverHandle_t handle_ = nullptr;
    aclsolverSyevjInfo_t params_ = nullptr;
    inline static std::unique_ptr<device::Session> session_;
};

inline Matrix PackTriangle(const Matrix& input, int n, int lda, aclsolverFillMode_t uplo, Complex guard)
{
    // Poison every unused component, including the imaginary diagonal.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Matrix packed(lda * n, guard);
    for (int col = 0; col < n; ++col)
    {
        for (int row = 0; row < n; ++row)
        {
            const bool stored = uplo == kLower ? row >= col : row <= col;
            packed[col * lda + row] = stored ? input[col * n + row] : Complex{nan, nan};
        }
        packed[col * (lda + 1)].imag(nan);
    }
    return packed;
}

inline Result CheevjFixture::Solve(const Matrix& input, int n, aclsolverFillMode_t uplo, aclsolverEigMode_t mode) const
{
    const int lda = std::max(1, n + (mode == kVector ? 3 : 0));
    int size = -1;
    device::Require(aclsolverDnCheevj_bufferSize(handle_, mode, uplo, n, nullptr, lda, nullptr, &size, params_),
                    "aclsolverDnCheevj_bufferSize");
    if (n == 0 ? size != 0 : size <= 0) throw std::runtime_error("invalid Cheevj workspace size");

    const Complex guard{-12345.0f, 23456.0f};
    auto packed = PackTriangle(input, n, lda, uplo, guard);
    device::Buffer a(packed.size() * sizeof(ApiComplex)), w(n * sizeof(float));
    // Keep a guard just beyond the queried count. The allocator may round up the actual allocation.
    device::Buffer work((size ? static_cast<size_t>(size) + 1 : 0) * sizeof(ApiComplex)), info(sizeof(int));
    auto* scratch = work.As<ApiComplex>();
    if (size)
        device::Require(aclrtMemcpy(scratch + size, sizeof(guard), &guard, sizeof(guard), ACL_MEMCPY_HOST_TO_DEVICE),
                        "upload workspace guard");
    device::UploadVector(a, packed);
    device::Require(aclsolverDnCheevj(handle_, mode, uplo, n, a.As<ApiComplex>(), lda, w.As<float>(), scratch, size,
                                      info.As<int>(), params_),
                    "aclsolverDnCheevj");

    if (size)
    {
        Complex tail;
        device::Require(aclrtMemcpy(&tail, sizeof(tail), scratch + size, sizeof(tail), ACL_MEMCPY_DEVICE_TO_HOST),
                        "download workspace guard");
        EXPECT_EQ(tail, guard);
    }
    Result result;
    device::Require(aclsolverDnXsyevjGetResidual(handle_, params_, &result.residual), "GetResidual");
    device::Require(aclsolverDnXsyevjGetSweeps(handle_, params_, &result.sweeps), "GetSweeps");
    info.Download(&result.info, sizeof(result.info));
    result.w = device::DownloadVector<float>(w, n);
    if (n && mode == kVector)
    {
        a.Download(packed.data(), a.Bytes());
        result.q.reserve(input.size());
        for (int col = 0; col < n; ++col)
        {
            const auto begin = packed.begin() + col * lda;
            result.q.insert(result.q.end(), begin, begin + n);
            for (int i = n; i < lda; ++i) EXPECT_EQ(begin[i], guard) << "column " << col;
        }
    }
    return result;
}
}  // namespace cheevj_test
