/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file syevj_lapack_test.cpp
 * \brief Ssyevj 与 LAPACK DSYEV 的一致性测试，以及工作区、参数和收敛边界检查。
 *
 * 每行 CSV 注册一个用例。对同一份完整实对称矩阵，先在主机上调用 DSYEV，再分别运行
 * 设备上的 VECTOR 和 NOVECTOR 模式。重根的特征向量可以有不同的正交基，因此检查重构和正交性。
 */

#include <algorithm>
#include <cctype>
#include <cmath>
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
#include "solver_test/eigen_checks.h"
#include "solver_test/framework.h"
#include "solver_test/lapack_reference.h"

namespace
{
namespace device = solver_test::device;
using solver_test::ColumnMajorIndex;

enum class SyevjMatrixKind
{
    kZero,
    kIndefinite,
    kRankOne,
    kTridiagonal,
    kClustered,
    kDense
};

struct SyevjCase
{
    std::string name;
    int n;
    aclsolverFillMode_t uplo;
    SyevjMatrixKind kind;
    int scaleExponent;  // 随机元素乘以 2 的 scaleExponent 次方。
};

void PrintTo(const SyevjCase& p, std::ostream* out)
{
    *out << p.name << " n=" << p.n << " uplo=" << (p.uplo == ACLSOLVER_FILL_MODE_LOWER ? "LOWER" : "UPPER")
         << " scale=2^" << p.scaleExponent;
}

struct CsvLocation
{
    const char* path;
    std::size_t lineNumber = 1;

    [[noreturn]] void Fail(const char* message) const
    {
        // 此时 GoogleTest 尚未进入测试体，--gtest_list_tests 也必须报告失败。
        std::cerr << path << ':' << lineNumber << ": " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
};

void ValidateSyevjParameters(const SyevjCase& p, const CsvLocation& location)
{
    using Kind = SyevjMatrixKind;
    // VECTOR 的列跨度为 n + 3，缓冲区大小和下标使用 int。
    if (p.n <= 0 || p.n > std::numeric_limits<int>::max() / p.n - 3) location.Fail("invalid matrix order n");
    if (p.kind == Kind::kIndefinite && p.n != 2) location.Fail("INDEFINITE requires n=2");
    if (p.scaleExponent < -149 || p.scaleExponent > 127) location.Fail("scale_exponent out of FP32 range");
    if (p.scaleExponent != 0 && p.kind != Kind::kDense && p.kind != Kind::kClustered)
    {
        location.Fail("only DENSE and CLUSTERED support a nonzero scale_exponent");
    }
}

// 五列均为不带引号的简单字段。
SyevjCase ParseSyevjCase(const std::string& line, const CsvLocation& location)
{
    using Kind = SyevjMatrixKind;
    static const std::map<std::string, Kind> kinds = {
        {"ZERO", Kind::kZero},           {"INDEFINITE", Kind::kIndefinite},
        {"RANK_ONE", Kind::kRankOne},    {"TRIDIAGONAL", Kind::kTridiagonal},
        {"CLUSTERED", Kind::kClustered}, {"DENSE", Kind::kDense}};
    std::istringstream row(line);
    SyevjCase p{};
    std::string type, uplo;
    char comma;
    if (!std::getline(row, p.name, ',') || !std::getline(row, type, ',') || !std::getline(row, uplo, ',') ||
        !(row >> std::noskipws >> p.n >> comma >> p.scaleExponent) || comma != ',' || !row.eof())
    {
        location.Fail("expected case_name,matrix_type,uplo,n,scale_exponent with integer n and scale_exponent");
    }
    if (p.name.empty() ||
        !std::all_of(p.name.begin(), p.name.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; }))
    {
        location.Fail("case_name must contain only letters, digits and underscores");
    }
    if (uplo != "LOWER" && uplo != "UPPER") location.Fail("uplo must be LOWER or UPPER");
    p.uplo = uplo == "LOWER" ? ACLSOLVER_FILL_MODE_LOWER : ACLSOLVER_FILL_MODE_UPPER;
    const auto kind = kinds.find(type);
    if (kind == kinds.end()) location.Fail("unknown matrix_type");
    p.kind = kind->second;
    ValidateSyevjParameters(p, location);
    return p;
}

// 注册测试时即检查整张表，防止坏行导致静默漏测。
std::vector<SyevjCase> LoadSyevjCases(const char* path)
{
    std::ifstream input(path);
    CsvLocation location{path};
    if (!input) location.Fail("cannot open Ssyevj case file");

    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "case_name,matrix_type,uplo,n,scale_exponent") location.Fail("invalid Ssyevj CSV header");

    std::vector<SyevjCase> cases;
    std::set<std::string> names;
    while (std::getline(input, line))
    {
        ++location.lineNumber;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const SyevjCase p = ParseSyevjCase(line, location);
        if (!names.insert(p.name).second) location.Fail("duplicate case_name");
        cases.push_back(p);
    }
    if (input.bad()) location.Fail("failed to read Ssyevj case file");
    if (cases.empty()) location.Fail("Ssyevj case file contains no cases");
    return cases;
}

// 相同阶数的上下三角用例使用相同的随机矩阵。
std::vector<float> DenseSyevjMatrix(int n, float scale = 1.0f)
{
    solver_test::Rng random(302 + n);
    std::vector<float> a(n * n);
    for (int col = 0; col < n; ++col)
    {
        for (int row = col; row < n; ++row)
        {
            const float value = random.Next<float>() * scale;
            a[ColumnMajorIndex(n, row, col)] = a[ColumnMajorIndex(n, col, row)] = value;
        }
    }
    return a;
}

std::vector<float> GenerateSyevjMatrix(const SyevjCase& testCase)
{
    const int n = testCase.n;
    switch (testCase.kind)
    {
        case SyevjMatrixKind::kZero:
            return std::vector<float>(n * n, 0.0f);
        case SyevjMatrixKind::kRankOne:
            return std::vector<float>(n * n, 1.0f);
        case SyevjMatrixKind::kIndefinite:
            return {2, -3, -3, 2};
        case SyevjMatrixKind::kTridiagonal:
        {
            std::vector<float> a(n * n, 0.0f);
            for (int i = 0; i < n; ++i)
            {
                a[ColumnMajorIndex(n, i, i)] = 2.0f;
                if (i > 0)
                {
                    a[ColumnMajorIndex(n, i, i - 1)] = a[ColumnMajorIndex(n, i - 1, i)] = -1.0f;
                }
            }
            return a;
        }
        case SyevjMatrixKind::kClustered:
        case SyevjMatrixKind::kDense:
        {
            auto a = DenseSyevjMatrix(n, std::ldexp(1.0f, testCase.scaleExponent));
            if (testCase.kind == SyevjMatrixKind::kClustered)
            {
                for (int i = 0; i < n; ++i)
                {
                    a[ColumnMajorIndex(n, i, i)] += 1.0f;
                }
            }
            return a;
        }
    }
    throw std::invalid_argument("GenerateSyevjMatrix: unknown matrix kind");
}

struct SyevjResult
{
    std::vector<float> w;
    std::vector<float> q;
    int info = -1;
    int sweeps = -1;
    double residual = -1.0;
};

// 同一测试套件共用设备环境。每个用例单独创建参数对象，避免继承上个用例的容差和扫描次数。
class SsyevjTest : public ::testing::Test
{
   protected:
    static constexpr auto kLower = ACLSOLVER_FILL_MODE_LOWER;
    static constexpr auto kUpper = ACLSOLVER_FILL_MODE_UPPER;
    static constexpr auto kVector = ACLSOLVER_EIG_MODE_VECTOR;
    static constexpr auto kNoVector = ACLSOLVER_EIG_MODE_NOVECTOR;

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
        if (params_ != nullptr)
        {
            EXPECT_EQ(aclsolverDnDestroySyevjInfo(params_), ACLSOLVER_STATUS_SUCCESS);
        }
    }

    SyevjResult Solve(const std::vector<float>& input, int n, aclsolverFillMode_t uplo, aclsolverEigMode_t jobz,
                      int padding = 3) const;
    void CheckAccuracy(const std::vector<float>& a, int n, aclsolverFillMode_t uplo) const;

    aclsolverHandle_t handle_ = nullptr;
    aclsolverSyevjInfo_t params_ = nullptr;

   private:
    inline static std::unique_ptr<device::Session> session_;
};

// 未选中的三角区填 NaN，检查求解器是否误读。各列的补齐区在调用前后应保持不变。
std::vector<float> PackTriangle(const std::vector<float>& input, int n, int lda, aclsolverFillMode_t uplo, float guard)
{
    std::vector<float> packed(lda * n, guard);
    for (int col = 0; col < n; ++col)
    {
        for (int row = 0; row < n; ++row)
        {
            const bool stored = uplo == ACLSOLVER_FILL_MODE_LOWER ? row >= col : row <= col;
            packed[ColumnMajorIndex(lda, row, col)] =
                stored ? input[ColumnMajorIndex(n, row, col)] : std::numeric_limits<float>::quiet_NaN();
        }
    }
    return packed;
}

SyevjResult SsyevjTest::Solve(const std::vector<float>& input, int n, aclsolverFillMode_t uplo, aclsolverEigMode_t jobz,
                              int padding) const
{
    const int lda = n + padding;
    int lwork = -1;
    device::Require(aclsolverDnSsyevj_bufferSize(handle_, jobz, uplo, n, nullptr, lda, nullptr, &lwork, params_),
                    "aclsolverDnSsyevj_bufferSize");
    if (n == 0 ? lwork != 0 : lwork <= 0)
    {
        throw std::runtime_error("aclsolverDnSsyevj_bufferSize returned an invalid workspace size");
    }

    constexpr float guard = -12345.0f;
    auto packed = PackTriangle(input, n, lda, uplo, guard);
    device::Buffer a(packed.size() * sizeof(float));
    device::Buffer w(n * sizeof(float));
    device::Buffer work(lwork * sizeof(float));
    device::Buffer info(sizeof(int));
    device::UploadVector(a, packed);
    device::Require(aclsolverDnSsyevj(handle_, jobz, uplo, n, a.As<float>(), lda, w.As<float>(), work.As<float>(),
                                      lwork, info.As<int>(), params_),
                    "aclsolverDnSsyevj");

    SyevjResult result;
    device::Require(aclsolverDnXsyevjGetResidual(handle_, params_, &result.residual), "aclsolverDnXsyevjGetResidual");
    device::Require(aclsolverDnXsyevjGetSweeps(handle_, params_, &result.sweeps), "aclsolverDnXsyevjGetSweeps");
    info.Download(&result.info, sizeof(result.info));
    result.w = device::DownloadVector<float>(w, n);
    if (n == 0)
    {
        return result;
    }
    a.Download(packed.data(), a.Bytes());
    for (int col = 0; col < n; ++col)
    {
        const auto start = packed.begin() + col * lda;
        for (int row = n; row < lda; ++row)
        {
            EXPECT_EQ(start[row], guard) << "padding in column " << col;
        }
        if (jobz == kVector)
        {
            result.q.insert(result.q.end(), start, start + n);
        }
    }
    return result;
}

void CheckSyevjConvergence(const SyevjResult& result, double norm)
{
    SCOPED_TRACE(result.q.empty() ? "NOVECTOR" : "VECTOR");
    EXPECT_EQ(result.info, 0);
    EXPECT_GE(result.sweeps, 0);
    EXPECT_LE(result.sweeps, 100);
    EXPECT_GE(result.residual, 0.0);
    EXPECT_LE(result.residual, norm * std::numeric_limits<float>::epsilon() * 1.0001);
    EXPECT_TRUE(solver_test::AllFinite(result.w));
    EXPECT_TRUE(solver_test::AllFinite(result.q));
    EXPECT_TRUE(std::is_sorted(result.w.begin(), result.w.end()));
}

void SsyevjTest::CheckAccuracy(const std::vector<float>& a, int n, aclsolverFillMode_t uplo) const
{
    const auto referenceValues = solver_test::reference::SyevEigenvalues(a, n);
    ASSERT_TRUE(solver_test::AllFinite(referenceValues));

    // VECTOR 验证带补齐的 lda，NOVECTOR 验证紧凑存储。
    const SyevjResult withVectors = Solve(a, n, uplo, kVector);
    const SyevjResult valuesOnly = Solve(a, n, uplo, kNoVector, 0);
    double normSq = 0.0;
    for (double x : a)
    {
        normSq += x * x;
    }
    const double norm = std::sqrt(normSq);
    CheckSyevjConvergence(withVectors, norm);
    CheckSyevjConvergence(valuesOnly, norm);

    const solver_test::checks::EigenResiduals residuals =
        solver_test::checks::SymmetricEigenResiduals(a, withVectors.w, withVectors.q, valuesOnly.w, referenceValues);
    EXPECT_LT(residuals.reconstruction, solver_test::checks::kEigenResidualThreshold)
        << "normalized reconstruction residual";
    EXPECT_LT(residuals.orthogonality, solver_test::checks::kEigenResidualThreshold)
        << "normalized orthogonality residual";
    EXPECT_LT(residuals.modeDifference, solver_test::checks::kEigenResidualThreshold) << "VECTOR vs NOVECTOR";
    EXPECT_LT(residuals.referenceDifference, solver_test::checks::kEigenResidualThreshold) << "VECTOR vs DSYEV";
}

class SsyevjLapack : public SsyevjTest, public ::testing::WithParamInterface<SyevjCase>
{
};

TEST_P(SsyevjLapack, MatchesLapackReference)
{
    const auto& p = GetParam();
    CheckAccuracy(GenerateSyevjMatrix(p), p.n, p.uplo);
}

INSTANTIATE_TEST_SUITE_P(Cases, SsyevjLapack, ::testing::ValuesIn(LoadSyevjCases(SSYEVJ_TEST_CSV)),
                         [](const ::testing::TestParamInfo<SyevjCase>& info) { return info.param.name; });

TEST_F(SsyevjTest, OnlyWorkspaceQueryAcceptsUnboundStream)
{
    // 框架创建的句柄已经绑定流，另建一个未绑定流的句柄验证两个接口的行为。
    device::Buffer info(sizeof(int));
    aclsolverHandle_t unbound = nullptr;
    ASSERT_EQ(aclsolverCreate(&unbound), ACLSOLVER_STATUS_SUCCESS);
    int size = -1;
    EXPECT_EQ(aclsolverDnSsyevj_bufferSize(unbound, kNoVector, kLower, 0, nullptr, 1, nullptr, &size, params_),
              ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(size, 0);
    EXPECT_EQ(
        aclsolverDnSsyevj(unbound, kNoVector, kLower, 0, nullptr, 1, nullptr, nullptr, 0, info.As<int>(), params_),
        ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsolverDestroy(unbound), ACLSOLVER_STATUS_SUCCESS);
}

TEST_F(SsyevjTest, WorkspaceQueryRejectsInvalidArguments)
{
    constexpr auto invalid = ACLSOLVER_STATUS_INVALID_VALUE;
    const int large = std::numeric_limits<int>::max();
    int size = -1;
    EXPECT_EQ(aclsolverDnSsyevj_bufferSize(handle_, kVector, kLower, large, nullptr, large, nullptr, &size, params_),
              invalid);
    EXPECT_EQ(aclsolverDnSsyevj_bufferSize(handle_, kVector, kLower, 0, nullptr, 0, nullptr, &size, params_), invalid);
    device::Buffer info(sizeof(int));
    EXPECT_EQ(aclsolverDnSsyevj_bufferSize(handle_, kVector, kLower, 3, nullptr, 3, nullptr, info.As<int>(), params_),
              invalid);
    EXPECT_EQ(aclsolverDnSsyevj_bufferSize(handle_, kVector, kLower, 3, nullptr, 3, nullptr, &size, nullptr), invalid);
    EXPECT_EQ(size, -1);
}

TEST_F(SsyevjTest, InvalidArgumentsReportNegativeInfo)
{
    constexpr auto invalid = ACLSOLVER_STATUS_INVALID_VALUE;
    device::Buffer matrixBuffer(9 * sizeof(float)), valuesBuffer(3 * sizeof(float)), info(sizeof(int));
    auto* a = matrixBuffer.As<float>();
    auto* w = valuesBuffer.As<float>();
    int size = -1;
    ASSERT_EQ(aclsolverDnSsyevj_bufferSize(handle_, kVector, kLower, 3, a, 3, w, &size, params_),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(size, 0);
    device::Buffer workspace(size * sizeof(float));
    auto* work = workspace.As<float>();
    auto reject = [&](int index, aclsolverEigMode_t mode, aclsolverFillMode_t fill, int n, float* matrix, int lda,
                      float* values, float* buffer, int count, aclsolverSyevjInfo_t settings)
    {
        SCOPED_TRACE(index);
        ASSERT_EQ(
            aclsolverDnSsyevj(handle_, mode, fill, n, matrix, lda, values, buffer, count, info.As<int>(), settings),
            invalid);
        int value = 0;
        info.Download(&value, sizeof(value));
        EXPECT_EQ(value, -index);
    };
    reject(1, static_cast<aclsolverEigMode_t>(2), kLower, 3, a, 3, w, work, size, params_);
    reject(2, kVector, static_cast<aclsolverFillMode_t>(2), 3, a, 3, w, work, size, params_);
    reject(3, kVector, kLower, -1, a, 3, w, work, size, params_);
    reject(4, kVector, kLower, 3, nullptr, 3, w, work, size, params_);
    float hostMatrix[9]{};
    reject(4, kVector, kLower, 3, hostMatrix, 3, w, work, size, params_);
    reject(5, kVector, kLower, 3, a, 2, w, work, size, params_);
    reject(6, kVector, kLower, 3, a, 3, a + 1, work, size, params_);
    reject(7, kVector, kLower, 3, a, 3, w, nullptr, size, params_);
    reject(7, kVector, kLower, 3, a, 3, w, a, size, params_);
    reject(8, kVector, kLower, 3, a, 3, w, work, size - 1, params_);
    reject(10, kVector, kLower, 3, a, 3, w, work, size, nullptr);
    EXPECT_EQ(aclsolverDnSsyevj(handle_, kVector, kLower, 3, a, 3, w, work, size, &size, params_), invalid);
    ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, -1.0), ACLSOLVER_STATUS_SUCCESS);
    reject(10, kVector, kLower, 3, a, 3, w, work, size, params_);
    int sweeps = -1;
    EXPECT_EQ(aclsolverDnXsyevjGetSweeps(handle_, params_, &sweeps), ACLSOLVER_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(sweeps, -1);
}

TEST_F(SsyevjTest, SingleMatrixAlwaysSortsRepeatedEigenvalues)
{
    ASSERT_EQ(aclsolverDnXsyevjSetSortEig(params_, 0), ACLSOLVER_STATUS_SUCCESS);
    const std::vector<float> diagonal{3, 0, 0, 0, -1, 0, 0, 0, 3};
    const auto sorted = Solve(diagonal, 3, kLower, kVector);
    EXPECT_EQ(sorted.info, 0);
    EXPECT_EQ(sorted.sweeps, 0);
    EXPECT_EQ(sorted.residual, 0);
    EXPECT_EQ(sorted.w, (std::vector<float>{-1, 3, 3}));
    CheckAccuracy(diagonal, 3, kUpper);
}

TEST_F(SsyevjTest, ReusedParamsTrackSweepLimitToleranceAndEmptySolve)
{
    const std::vector<float> a{4, 1, 2, 1, -3, 2, 2, 2, 5};
    ASSERT_EQ(aclsolverDnXsyevjSetMaxSweeps(params_, 1), ACLSOLVER_STATUS_SUCCESS);
    const auto limited = Solve(a, 3, kLower, kVector);
    EXPECT_EQ(limited.info, 4);
    EXPECT_EQ(limited.sweeps, 1);
    EXPECT_GT(limited.residual, 0);
    EXPECT_TRUE(std::isfinite(limited.residual));

    ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, 0.75), ACLSOLVER_STATUS_SUCCESS);
    const auto loose = Solve(a, 3, kUpper, kNoVector);
    EXPECT_EQ(loose.info, 0);
    EXPECT_EQ(loose.sweeps, 0);
    EXPECT_NEAR(loose.residual, std::sqrt(18.0), 1e-6);

    ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, 0.0), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(aclsolverDnXsyevjSetMaxSweeps(params_, 100), ACLSOLVER_STATUS_SUCCESS);
    CheckAccuracy(a, 3, kLower);
    const auto empty = Solve({}, 0, kLower, kVector, 1);
    EXPECT_EQ(empty.info, 0);
    EXPECT_EQ(empty.sweeps, 0);
    EXPECT_EQ(empty.residual, 0);
}

TEST_F(SsyevjTest, InclusiveToleranceAndConvergenceOnLastSweep)
{
    // 两个容差转为 float 时相等，所有核仍须按传入的双精度容差做出一致判断。
    constexpr int n = 65;
    std::vector<float> a(n * n, 0.0f);
    ASSERT_EQ(aclsolverDnXsyevjSetMaxSweeps(params_, 1), ACLSOLVER_STATUS_SUCCESS);
    for (float x : {0x1p-149f, 0x1.8p127f})
    {
        SCOPED_TRACE(x);
        // 仅有一对非对角元素非零，故 ‖E‖F = ‖A‖F = sqrt(2) * x。
        a[n - 1] = a[(n - 1) * n] = x;
        ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, 1.0), ACLSOLVER_STATUS_SUCCESS);
        const auto initial = Solve(a, n, kLower, kNoVector);
        EXPECT_EQ(initial.info, 0);
        EXPECT_EQ(initial.sweeps, 0);
        EXPECT_NEAR(initial.residual / x, std::sqrt(2.0), 1e-6);

        ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, std::nextafter(1.0, 0.0)), ACLSOLVER_STATUS_SUCCESS);
        const auto rotated = Solve(a, n, kUpper, kVector);
        EXPECT_EQ(rotated.info, 0);
        EXPECT_EQ(rotated.sweeps, 1);
        EXPECT_EQ(rotated.residual, 0);
        EXPECT_EQ(rotated.w.front(), -x);
        EXPECT_EQ(rotated.w.back(), x);
    }
}

TEST_F(SsyevjTest, DenseMatrixAtToleranceAndSweepLimits)
{
    constexpr int n = 65;
    auto offDiagonal = DenseSyevjMatrix(n);
    for (int i = 0; i < n; ++i) offDiagonal[i * (n + 1)] = 0.0f;
    ASSERT_EQ(aclsolverDnXsyevjSetMaxSweeps(params_, 1), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, 1.0), ACLSOLVER_STATUS_SUCCESS);
    const auto equal = Solve(offDiagonal, n, kLower, kNoVector);
    EXPECT_EQ(equal.info, 0);
    EXPECT_EQ(equal.sweeps, 0);
    EXPECT_GT(equal.residual, 0);

    ASSERT_EQ(aclsolverDnXsyevjSetTolerance(params_, std::numeric_limits<double>::denorm_min()),
              ACLSOLVER_STATUS_SUCCESS);
    const auto limited = Solve(DenseSyevjMatrix(n), n, kLower, kNoVector);
    EXPECT_EQ(limited.info, n + 1);
    EXPECT_EQ(limited.sweeps, 1);
    EXPECT_GT(limited.residual, 0);
    EXPECT_TRUE(std::is_sorted(limited.w.begin(), limited.w.end()));
}

TEST_F(SsyevjTest, DenseMatrixSpansMultiplePanelsPerVectorCore)
{
    // 65 对分块覆盖同一向量核处理多对分块的情况，末尾同时有不满 32 阶和 256 列的分块。
    constexpr int n = 2049;
    const auto a = DenseSyevjMatrix(n);
    const auto vectors = Solve(a, n, kUpper, kVector);
    const auto values = Solve(a, n, kLower, kNoVector, 0);
    double normSq = 0.0;
    for (double x : a) normSq += x * x;
    CheckSyevjConvergence(vectors, std::sqrt(normSq));
    CheckSyevjConvergence(values, std::sqrt(normSq));

    // 比较全部特征值，抽查谱两端和中间的 A q = λ q，避免大矩阵在 Host 上做三次方规模的重构。
    const double largest = std::max(std::abs(vectors.w.front()), std::abs(vectors.w.back()));
    const double tolerance = solver_test::checks::kEigenResidualThreshold * std::numeric_limits<float>::epsilon();
    for (int i = 0; i < n; ++i)
    {
        ASSERT_NEAR(vectors.w[i], values.w[i], tolerance * largest) << "eigenvalue " << i;
    }
    for (int col : {0, n / 2, n - 1})
    {
        SCOPED_TRACE(col);
        const auto* q = vectors.q.data() + col * n;
        double errorSq = 0.0;
        double lengthSq = 0.0;
        for (int row = 0; row < n; ++row)
        {
            double aq = 0.0;
            for (int k = 0; k < n; ++k) aq += static_cast<double>(a[ColumnMajorIndex(n, row, k)]) * q[k];
            const double x = q[row];
            const double error = aq - vectors.w[col] * x;
            errorSq += error * error;
            lengthSq += x * x;
        }
        EXPECT_NEAR(std::sqrt(lengthSq), 1.0, tolerance);
        EXPECT_LT(std::sqrt(errorSq), tolerance * largest);
    }
}

TEST_F(SsyevjTest, ReportsUnrepresentableEigenvalue)
{
    const auto overflow = Solve(std::vector<float>(4, std::numeric_limits<float>::max()), 2, kLower, kNoVector);
    EXPECT_EQ(overflow.info, 3);
    EXPECT_EQ(overflow.sweeps, 1);
}
}  // namespace
