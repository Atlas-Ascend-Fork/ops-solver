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
 * \file selfcheck.cpp
 * \brief 测试基础库的主机自检：在没有 NPU 的环境下验证 LAPACK 参考实现和残差检查本身。
 *
 * 由 tests/common/test_host_framework_lapack.py 编译并运行，退出码 0 表示全部通过。
 */

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "solver_test/eigen_checks.h"
#include "solver_test/framework.h"
#include "solver_test/lapack_reference.h"
#include "solver_test/lu_checks.h"
#include "solver_test/solve_checks.h"
#include "solver_test/svd_checks.h"

namespace
{
int g_checks = 0;
int g_failures = 0;

void Check(bool passed, const std::string& name, const std::string& detail)
{
    ++g_checks;
    if (passed)
    {
        std::cout << "[PASS] " << name << "\n";
    }
    else
    {
        ++g_failures;
        std::cout << "[FAIL] " << name << ": " << detail << "\n";
    }
}

// 良态矩阵：LAPACK 必须报告成功，分解结果通过残差检查和结构检查。
template <typename T>
void CheckRandomCase(const std::string& name, std::size_t m, std::size_t n, std::uint64_t seed)
{
    const std::vector<T> a = solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, m, n, seed);
    const solver_test::reference::LuReference<T> reference = solver_test::reference::Getrf(a, m, n);
    Check(reference.info == 0 && solver_test::AllFinite(reference.factors), name + " info",
          "info=" + std::to_string(reference.info));
    const solver_test::checks::LuResidual<T> residual =
        solver_test::checks::LuReconstructionResidual<T>(a, reference.factors, reference.ipiv, m, n);
    Check(residual.passed, name + " residual", "residual=" + std::to_string(residual.value));
    std::string reason;
    Check(solver_test::checks::LuFactorsAreWellFormed(reference.factors, reference.ipiv, m, n, &reason),
          name + " structure", reason);
}

// 含零列的矩阵：info 必须等于该列的序号（LAPACK 的语义是 U 的第 info 个对角元恰好为零），
// 并且已经完成的部分分解仍然满足 P·A = L·U。
template <typename T>
void CheckSingularCase(const std::string& name, std::size_t m, std::size_t n, std::size_t zeroColumn,
                       std::uint64_t seed)
{
    const std::vector<T> a =
        solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kZeroColumn, m, n, seed, zeroColumn);
    const solver_test::reference::LuReference<T> reference = solver_test::reference::Getrf(a, m, n);
    Check(reference.info == static_cast<int>(zeroColumn), name + " info",
          "info=" + std::to_string(reference.info) + ", expected " + std::to_string(zeroColumn));
    const solver_test::checks::LuResidual<T> residual =
        solver_test::checks::LuReconstructionResidual<T>(a, reference.factors, reference.ipiv, m, n);
    Check(residual.passed, name + " residual", "residual=" + std::to_string(residual.value));
}

// 空矩阵（m 或 n 为 0）：参考分解返回 info=0，并且不触发 LAPACK 的参数报错（XERBLA 会终止进程）。
// 本用例的意义在于调用能够正常返回；info 之外的字段对空矩阵没有可检查的内容。
template <typename T>
void CheckEmptyCase(const std::string& name, std::size_t m, std::size_t n)
{
    const std::vector<T> a(m * n, T{});
    const solver_test::reference::LuReference<T> reference = solver_test::reference::Getrf(a, m, n);
    Check(reference.info == 0, name, "info=" + std::to_string(reference.info));
}

// 反向验证：人为破坏分解结果后，残差检查必须能够发现。
template <typename T>
void CheckResidualDetectsCorruption()
{
    const std::size_t m = 12;
    const std::size_t n = 12;
    const std::vector<T> a = solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, m, n, 77, 1);
    solver_test::reference::LuReference<T> corrupted = solver_test::reference::Getrf(a, m, n);
    T& element = corrupted.factors[solver_test::ColumnMajorIndex(m, 0, n - 1)];
    if constexpr (solver_test::TypeTraits<T>::kComplex)
    {
        element = T(element.real() * 1.01, element.imag());
    }
    else
    {
        element = element * static_cast<typename solver_test::TypeTraits<T>::Real>(1.01);
    }
    const solver_test::checks::LuResidual<T> residual =
        solver_test::checks::LuReconstructionResidual<T>(a, corrupted.factors, corrupted.ipiv, m, n);
    Check(!residual.passed, std::string("corrupted factors are rejected ") + solver_test::TypeTraits<T>::kName,
          "residual=" + std::to_string(residual.value));
}

// 反向验证：分解结果含 NaN 时残差检查必须判为不通过，不能因为范数计算丢弃了 NaN 而放行。
template <typename T>
void CheckResidualRejectsNan()
{
    using Real = typename solver_test::TypeTraits<T>::Real;
    const std::size_t m = 12;
    const std::size_t n = 12;
    const std::vector<T> a = solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, m, n, 78, 1);
    solver_test::reference::LuReference<T> corrupted = solver_test::reference::Getrf(a, m, n);
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    T& element = corrupted.factors[solver_test::ColumnMajorIndex(m, 3, 3)];
    if constexpr (solver_test::TypeTraits<T>::kComplex)
    {
        element = T(nan, Real{});
    }
    else
    {
        element = T(nan);
    }
    const solver_test::checks::LuResidual<T> residual =
        solver_test::checks::LuReconstructionResidual<T>(a, corrupted.factors, corrupted.ipiv, m, n);
    Check(!residual.passed, std::string("NaN factors are rejected ") + solver_test::TypeTraits<T>::kName,
          "residual=" + std::to_string(residual.value));
}

// 求解相关的检查定义在 CheckAllCases 之后，这里先声明。
template <typename T>
void CheckSolveCase(const std::string& name, std::size_t n, std::size_t nrhs, std::uint64_t seed);
template <typename T>
void CheckSingularSolveCase(const std::string& name, std::size_t n, std::size_t zeroColumn, std::uint64_t seed);
template <typename T>
void CheckEmptySolveCase(const std::string& name, std::size_t n, std::size_t nrhs);
template <typename T>
void CheckSolveResidualDetectsCorruption();

template <typename T>
void CheckAllCases()
{
    const std::string prefix = solver_test::TypeTraits<T>::kName;
    CheckRandomCase<T>(prefix + " random 1x1", 1, 1, 11);
    CheckRandomCase<T>(prefix + " random 17x9", 17, 9, 12);
    CheckRandomCase<T>(prefix + " random 9x17", 9, 17, 13);
    CheckRandomCase<T>(prefix + " random 33x32", 33, 32, 14);
    CheckSingularCase<T>(prefix + " zero column 5 of 16x16", 16, 16, 5, 15);
    CheckSingularCase<T>(prefix + " zero column 7 of 12x20", 12, 20, 7, 16);
    CheckSingularCase<T>(prefix + " zero column 7 of 20x12", 20, 12, 7, 17);
    CheckEmptyCase<T>(prefix + " empty 0x0", 0, 0);
    CheckEmptyCase<T>(prefix + " empty 0x6", 0, 6);
    CheckEmptyCase<T>(prefix + " empty 6x0", 6, 0);
    CheckResidualDetectsCorruption<T>();
    CheckResidualRejectsNan<T>();
    CheckSolveCase<T>(prefix + " solve 1x1", 1, 1, 21);
    CheckSolveCase<T>(prefix + " solve 17x3", 17, 3, 22);
    CheckSingularSolveCase<T>(prefix + " singular solve zero column 4 of 9x9", 9, 4, 23);
    CheckEmptySolveCase<T>(prefix + " empty solve 0x0", 0, 0);
    CheckEmptySolveCase<T>(prefix + " empty solve 6x0", 6, 0);
    CheckSolveResidualDetectsCorruption<T>();
}

// 良态方程组：LAPACK 必须报告成功，参考解不含 NaN 或 Inf，并且通过求解结果的残差检查。
template <typename T>
void CheckSolveCase(const std::string& name, std::size_t n, std::size_t nrhs, std::uint64_t seed)
{
    const std::vector<T> a = solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, n, n, seed);
    const std::vector<T> b = solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, n, nrhs, seed + 1);
    const solver_test::reference::SolveReference<T> reference = solver_test::reference::Gesv(a, n, b, nrhs);
    Check(reference.info == 0 && solver_test::AllFinite(reference.x), name + " info",
          "info=" + std::to_string(reference.info));
    const solver_test::checks::SolveResidual<T> residual =
        solver_test::checks::SolveReconstructionResidual<T>(a, n, b, n, reference.x, n, n, nrhs);
    Check(residual.passed, name + " residual", "residual=" + std::to_string(residual.value));
}

// 奇异方程组（系数矩阵含零列）：info 必须等于该列的序号，此时方程组没有被求解。
template <typename T>
void CheckSingularSolveCase(const std::string& name, std::size_t n, std::size_t zeroColumn, std::uint64_t seed)
{
    const std::vector<T> a =
        solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kZeroColumn, n, n, seed, zeroColumn);
    const std::vector<T> b = solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, n, 2, seed + 1);
    const solver_test::reference::SolveReference<T> reference = solver_test::reference::Gesv(a, n, b, 2);
    Check(reference.info == static_cast<int>(zeroColumn), name,
          "info=" + std::to_string(reference.info) + ", expected " + std::to_string(zeroColumn));
}

// 空问题（n 为 0 或右端项个数为 0）：参考求解返回 info=0，并且不触发 LAPACK 的参数报错。
template <typename T>
void CheckEmptySolveCase(const std::string& name, std::size_t n, std::size_t nrhs)
{
    // n 大于 0 时系数矩阵必须是良态的：全零的矩阵是奇异的，LAPACK 会报告主元为零。
    const std::vector<T> a = n == 0 ? std::vector<T>(n * n, T{})
                                    : solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, n, n, 24);
    const std::vector<T> b(n * nrhs, T{});
    const solver_test::reference::SolveReference<T> reference = solver_test::reference::Gesv(a, n, b, nrhs);
    Check(reference.info == 0, name, "info=" + std::to_string(reference.info));
}

// 生成求解残差检查用的矩阵和参考解：n = 12、nrhs = 3，a、b 的元素由固定种子生成。
template <typename T>
void BuildSolveFixture(std::vector<T>& a, std::vector<T>& b, std::vector<T>& x)
{
    const std::size_t n = 12;
    const std::size_t nrhs = 3;
    a = solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, n, n, 81, 1);
    b = solver_test::GenerateMatrix<T>(solver_test::MatrixKind::kRandom, n, nrhs, 82, 1);
    const solver_test::reference::SolveReference<T> reference = solver_test::reference::Gesv(a, n, b, nrhs);
    Check(reference.info == 0, "solve reference", "info=" + std::to_string(reference.info));
    x = reference.x;
}

// 求解残差检查必须拒绝被破坏的解和非有限的解。
template <typename T>
void CheckSolveResidualRejectsCorruptSolutions(const std::vector<T>& a, const std::vector<T>& b,
                                               const std::vector<T>& x, const std::string& prefix)
{
    using Real = typename solver_test::TypeTraits<T>::Real;
    const std::size_t n = 12;
    const std::size_t nrhs = 3;
    std::vector<T> corrupted = x;
    // 把整个解放大 1%：只改一个元素时改动量可能远小于解的范数，残差仍然落在阈值以内。
    for (T& value : corrupted)
    {
        if constexpr (solver_test::TypeTraits<T>::kComplex)
        {
            value = T(value.real() * 1.01, value.imag());
        }
        else
        {
            value = value * static_cast<Real>(1.01);
        }
    }
    const solver_test::checks::SolveResidual<T> scaled =
        solver_test::checks::SolveReconstructionResidual<T>(a, n, b, n, corrupted, n, n, nrhs);
    Check(!scaled.passed, prefix + " corrupted solution", "residual=" + std::to_string(scaled.value));

    corrupted = x;
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    if constexpr (solver_test::TypeTraits<T>::kComplex)
    {
        corrupted[solver_test::ColumnMajorIndex(n, 2, 1)] = T(nan, Real{});
    }
    else
    {
        corrupted[solver_test::ColumnMajorIndex(n, 2, 1)] = T(nan);
    }
    const solver_test::checks::SolveResidual<T> notFinite =
        solver_test::checks::SolveReconstructionResidual<T>(a, n, b, n, corrupted, n, n, nrhs);
    Check(!notFinite.passed, prefix + " NaN solution", "residual=" + std::to_string(notFinite.value));
}

// 右端项为零时只有零解通过。
template <typename T>
void CheckSolveResidualZeroRightHandSide(const std::vector<T>& a, const std::string& prefix)
{
    const std::size_t n = 12;
    const std::size_t nrhs = 3;
    const std::vector<T> zeroB(n * nrhs, T{});
    const std::vector<T> zeroX(n * nrhs, T{});
    solver_test::checks::SolveResidual<T> residual =
        solver_test::checks::SolveReconstructionResidual<T>(a, n, zeroB, n, zeroX, n, n, nrhs);
    Check(residual.passed, prefix + " accepts the zero solution of a zero right-hand side",
          "residual=" + std::to_string(residual.value));

    std::vector<T> nonzeroX(n * nrhs, T{});
    for (std::size_t row = 0; row < n; ++row)
    {
        nonzeroX[solver_test::ColumnMajorIndex(n, row, 0)] = a[solver_test::ColumnMajorIndex(n, row, 0)];
    }
    residual = solver_test::checks::SolveReconstructionResidual<T>(a, n, zeroB, n, nonzeroX, n, n, nrhs);
    Check(!residual.passed, prefix + " rejects a nonzero solution of a zero right-hand side",
          "residual=" + std::to_string(residual.value));
}

// leading dimension 大于 n 时读取会越界，小于 n 时会读到错位的元素。三个矩阵各试一种，都必须报错。
template <typename T>
void CheckSolveResidualRejectsBadLeadingDimensions(const std::vector<T>& a, const std::vector<T>& b,
                                                   const std::vector<T>& x, const std::string& prefix)
{
    const std::size_t n = 12;
    const std::size_t nrhs = 3;
    const std::size_t invalidLds[3][3] = {{n + 1, n, n}, {n, n - 1, n}, {n, n, n - 1}};
    for (const auto& lds : invalidLds)
    {
        bool rejected = false;
        try
        {
            (void)solver_test::checks::SolveReconstructionResidual<T>(a, lds[0], b, lds[1], x, lds[2], n, nrhs);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        Check(rejected, prefix + " rejects a leading dimension other than the matrix order", "no exception was thrown");
    }
}

// 反向验证：求解结果的残差检查必须拒绝被破坏的解、非有限的解和非法的前导维；右端项为零时只有零解通过。
template <typename T>
void CheckSolveResidualDetectsCorruption()
{
    const std::string prefix = std::string("solve residual rejects ") + solver_test::TypeTraits<T>::kName;
    std::vector<T> a, b, x;
    BuildSolveFixture(a, b, x);
    CheckSolveResidualRejectsCorruptSolutions<T>(a, b, x, prefix);
    CheckSolveResidualZeroRightHandSide<T>(a, prefix);
    CheckSolveResidualRejectsBadLeadingDimensions<T>(a, b, x, prefix);
}

template <typename T>
void CheckSolveResidualAtExtremeScales()
{
    using solver_test::checks::SolveReconstructionResidual;
    const double large = std::ldexp(1.0, 1023);
    const std::vector<T> a{T{large}, T{}, T{large}, T{large}};
    const double x = std::ldexp(1.0, -10);
    const std::vector<T> rhs{T{2 * (large * x)}, T{large * x}};
    const std::vector<T> exact{T{x}, T{x}};
    const std::vector<T> wrong{T{x - std::ldexp(1.0, -55)}, T{x}};
    const auto good = SolveReconstructionResidual(a, 2, rhs, 2, exact, 2, 2, 1);
    const auto bad = SolveReconstructionResidual(a, 2, rhs, 2, wrong, 2, 2, 1);
    Check(good.passed && good.value == 0.0, "large exact solve", "expected zero residual");
    Check(!bad.passed && std::isfinite(bad.value), "large corrupt solve", "expected a finite failing residual");
}

template <typename T>
void CheckResidualAtExtremeScales()
{
    using namespace solver_test;
    const std::vector<T> tiny = {T{std::ldexp(1.0, -1023)}};
    const auto exact = checks::LuReconstructionResidual(tiny, tiny, {1}, 1, 1);
    Check(exact.passed && exact.value == 0.0, "tiny exact LU", "unexpected residual");

    const std::vector<T> large(2, T{std::ldexp(1.0, 1023)});
    auto lu = reference::Getrf(large, 2, 1);
    lu.factors[1] = T{0.5};
    const auto bad = checks::LuReconstructionResidual(large, lu.factors, lu.ipiv, 2, 1);
    Check(!bad.passed && std::isfinite(bad.value), "large corrupt LU", "expected a finite failing residual");
}

// zeroColumn 越界时必须报错，不能悄悄生成一个没有零列的普通矩阵。
void CheckZeroColumnRange()
{
    bool rejected = false;
    try
    {
        (void)solver_test::GenerateMatrix<float>(solver_test::MatrixKind::kZeroColumn, 4, 4, 79, 0);
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }
    Check(rejected, "zero column index out of range is rejected", "no exception was thrown");
}

// 验证 xGESVD 参考封装：奇异值降序且与向量模式无关，U/V（而非 VT/VH）满足半酉性与 A = U·Σ·V^H。
template <typename T>
void CheckSvdReference(const std::string& prefix)
{
    using namespace solver_test;
    const std::string tag = prefix + " xGESVD reference ";
    for (const auto& shape : {std::pair<std::size_t, std::size_t>{5, 3}, {3, 5}, {4, 4}, {0, 3}, {3, 0}, {0, 0}})
    {
        const std::size_t m = shape.first;
        const std::size_t n = shape.second;
        const std::vector<T> a = GenerateMatrix<T>(MatrixKind::kRandom, m, n, 900U + m * 17U + n);
        const auto full = reference::Gesvd<T>(a, m, n, reference::SvdJob::kFullVectors);
        const auto econ = reference::Gesvd<T>(a, m, n, reference::SvdJob::kEconomyVectors);
        const auto valuesOnly = reference::Gesvd<T>(a, m, n, reference::SvdJob::kNoVectors);
        const std::string dimTag = tag + std::to_string(m) + "x" + std::to_string(n);
        Check(full.info == 0 && econ.info == 0 && valuesOnly.info == 0, dimTag + " info", "nonzero info");
        auto closeS =
            [](const std::vector<typename TypeTraits<T>::Real>& x, const std::vector<typename TypeTraits<T>::Real>& y)
        {
            for (std::size_t i = 0; i < x.size(); ++i)
            {
                if (std::abs(x[i] - y[i]) > 1e-4 * (1.0 + y[i])) return false;
            }
            return x.size() == y.size();
        };
        Check(closeS(full.s, valuesOnly.s) && closeS(econ.s, valuesOnly.s), dimTag + " S consistent across jobs",
              "S differs beyond rounding");
        Check(checks::IsDescendingSingularValues(valuesOnly.s), dimTag + " S descending", "not descending");
        const std::size_t k = std::min(m, n);
        Check(full.u.size() == m * m && full.v.size() == n * n && econ.u.size() == m * k && econ.v.size() == n * k &&
                  valuesOnly.u.empty() && valuesOnly.v.empty(),
              dimTag + " U/V shapes", "unexpected U/V sizes");
        Check(checks::UnitarityDefect(full.u, m, m, m) < 1e-4 && checks::UnitarityDefect(full.v, n, n, n) < 1e-4 &&
                  checks::UnitarityDefect(econ.u, m, m, k) < 1e-4 && checks::UnitarityDefect(econ.v, n, n, k) < 1e-4,
              dimTag + " U/V orthonormality", "unitarity defect too large");
        Check(checks::ReconstructionRelativeError(a, m, m, n, full.u, m, full.s, full.v, n) < 1e-4 &&
                  checks::ReconstructionRelativeError(a, m, m, n, econ.u, m, econ.s, econ.v, n) < 1e-4,
              dimTag + " A = U S V^H", "reconstruction error too large");
    }
}

void CheckSyevEigenvalues()
{
    using solver_test::reference::SyevEigenvalues;
    // 只读下三角。上三角故意填入不同的值，防止把列主序误作行主序。
    const auto w = SyevEigenvalues({2, -3, 0, 2}, 2);
    Check(w.size() == 2 && std::abs(w[0] + 1) < 1e-12 && std::abs(w[1] - 5) < 1e-12, "DSYEV lower triangle",
          "expected eigenvalues -1 and 5");
    Check(SyevEigenvalues({}, 0).empty(), "DSYEV empty matrix", "expected no eigenvalues");

    bool rejected = false;
    try
    {
        (void)SyevEigenvalues({1}, 2);
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }
    Check(rejected, "DSYEV mismatched dimensions are rejected", "no exception was thrown");
}

// 已知谱分解 A = Q·diag(-10, 15)·Qᵀ，Q 取非对称的旋转矩阵，用于检查列主序索引。
void CheckEigenResiduals()
{
    using solver_test::checks::kEigenResidualThreshold;
    using solver_test::checks::SymmetricEigenResiduals;
    const std::vector<float> a{6, -12, -12, -1};
    const std::vector<float> w{-10, 15};
    const std::vector<float> q{0.6f, 0.8f, -0.8f, 0.6f};
    const auto reference = solver_test::reference::SyevEigenvalues(a, 2);
    const auto good = SymmetricEigenResiduals(a, w, q, w, reference);
    Check(good.reconstruction < kEigenResidualThreshold && good.orthogonality < kEigenResidualThreshold &&
              good.modeDifference == 0 && good.referenceDifference < kEigenResidualThreshold,
          "symmetric eigen decomposition", "incorrect residuals for a known eigensystem");

    const auto zero = SymmetricEigenResiduals({0}, {0}, {1}, {0}, {0});
    Check(zero.reconstruction == 0 && zero.orthogonality == 0 && zero.modeDifference == 0 &&
              zero.referenceDifference == 0,
          "symmetric eigen zero matrix", "expected four zero residuals");

    // 分别破坏特征向量、模式间一致性和参考特征值，确保每个判据都能独立发现错误。
    const auto wrongBasis = SymmetricEigenResiduals(a, w, {1, 0, 0, 1}, w, reference);
    Check(wrongBasis.reconstruction >= kEigenResidualThreshold, "wrong eigenbasis is rejected",
          "reconstruction residual below threshold");
    const auto nonOrthogonal = SymmetricEigenResiduals({0}, {0}, {2}, {0}, {0});
    Check(nonOrthogonal.orthogonality >= kEigenResidualThreshold, "non-orthogonal eigenvectors are rejected",
          "orthogonality residual below threshold");
    const auto wrongMode = SymmetricEigenResiduals(a, w, q, {-10, 14}, reference);
    Check(wrongMode.modeDifference >= kEigenResidualThreshold, "inconsistent eigenvalues are rejected",
          "mode difference below threshold");
    const auto wrongReference = SymmetricEigenResiduals(a, w, q, w, {-11, 15});
    Check(wrongReference.referenceDifference >= kEigenResidualThreshold, "wrong reference eigenvalues are rejected",
          "reference difference below threshold");

    const auto nan = SymmetricEigenResiduals({0}, {0}, {std::numeric_limits<float>::quiet_NaN()}, {0}, {0});
    Check(!std::isfinite(nan.orthogonality), "NaN eigenvectors are rejected", "finite residual for NaN input");
    const auto inf = SymmetricEigenResiduals({0}, {0}, {1}, {std::numeric_limits<float>::infinity()}, {0});
    Check(!std::isfinite(inf.modeDifference), "infinite eigenvalues are rejected", "finite residual for Inf input");
}
}  // namespace

int main()
{
    const solver_test::reference::LapackVersion version = solver_test::reference::GetLapackVersion();
    std::cout << "LAPACK version: " << version.ToString() << "\n";
    std::cout << "LAPACK library: " << solver_test::reference::GetLapackLibraryPath() << "\n";
    // 设置 SOLVER_TEST_EXPECT_LAPACK_VERSION（例如 3.12.0）时，版本不一致即判定失败。
    const char* expected = std::getenv("SOLVER_TEST_EXPECT_LAPACK_VERSION");
    Check(expected == nullptr || version.ToString() == expected, "LAPACK version matches the expected one",
          expected == nullptr ? std::string() : "expected " + std::string(expected) + ", got " + version.ToString());

    CheckAllCases<float>();
    CheckAllCases<double>();
    CheckAllCases<std::complex<float>>();
    CheckAllCases<std::complex<double>>();
    CheckResidualAtExtremeScales<double>();
    CheckResidualAtExtremeScales<std::complex<double>>();
    CheckSolveResidualAtExtremeScales<double>();
    CheckSolveResidualAtExtremeScales<std::complex<double>>();
    CheckZeroColumnRange();
    CheckSvdReference<float>("float32");
    CheckSvdReference<std::complex<float>>("complex64");
    CheckSyevEigenvalues();
    CheckEigenResiduals();

    std::cout << "SELFCHECK checks=" << g_checks << " failures=" << g_failures << "\n";
    return g_failures == 0 ? 0 : 1;
}
