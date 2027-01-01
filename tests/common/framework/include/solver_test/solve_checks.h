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
 * \file solve_checks.h
 * \brief 线性方程组求解结果的检查：按 LAPACK 测试包的归一化方式计算残差。主元下标的范围检查见 lu_checks.h。
 */

#ifndef TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_SOLVE_CHECKS_H
#define TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_SOLVE_CHECKS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "solver_test/framework.h"

namespace solver_test::checks
{
// 归一化残差的阈值，与 LAPACK 测试包输入文件中 THRESH 的取值相同（见 lu_checks.h）。
constexpr double kSolveResidualThreshold = 30.0;

// 归一化残差。value 是残差与阈值的比值意义下的原始数值，passed 表示是否低于 kSolveResidualThreshold。
// 右端项为零时解也为零，比值记为 0；右端项为零而残差不为零时比值记为无穷大。
template <typename T>
struct SolveResidual
{
    double value = 0.0;
    bool passed = false;
};

namespace detail
{
template <typename T>
using SolveWide = std::conditional_t<solver_test::TypeTraits<T>::kComplex, std::complex<long double>, long double>;

template <typename T>
long double SolveInfinityNorm(const std::vector<T>& a, std::size_t m, std::size_t n, std::size_t lda)
{
    long double norm = 0.0L;
    for (std::size_t row = 0; row < m; ++row)
    {
        long double sum = 0.0L;
        for (std::size_t col = 0; col < n; ++col)
        {
            sum += std::abs(static_cast<SolveWide<T>>(a[ColumnMajorIndex(lda, row, col)]));
        }
        if (!std::isfinite(sum))
        {
            return sum;
        }
        norm = std::max(norm, sum);
    }
    return norm;
}

// 计算 B − A·X，结果以提升后的精度存放。a 是 n×n 矩阵，b 和 x 是 n×nrhs 矩阵。
template <typename T>
long double SolveReconstructionError(const std::vector<T>& a, std::size_t lda, const std::vector<T>& b, std::size_t ldb,
                                     const std::vector<T>& x, std::size_t ldx, std::size_t n, std::size_t nrhs)
{
    using Wide = SolveWide<T>;
    long double norm = 0.0L;
    for (std::size_t row = 0; row < n; ++row)
    {
        long double rowSum = 0.0L;
        for (std::size_t col = 0; col < nrhs; ++col)
        {
            Wide sum = static_cast<Wide>(b[ColumnMajorIndex(ldb, row, col)]);
            for (std::size_t k = 0; k < n; ++k)
            {
                sum -= static_cast<Wide>(a[ColumnMajorIndex(lda, row, k)]) *
                       static_cast<Wide>(x[ColumnMajorIndex(ldx, k, col)]);
            }
            rowSum += std::abs(sum);
        }
        if (!std::isfinite(rowSum))
        {
            return rowSum;
        }
        norm = std::max(norm, rowSum);
    }
    return norm;
}
}  // namespace detail

// 求解结果的残差：‖B − A·X‖∞ / (n · eps · ‖A‖∞ · ‖X‖∞)，eps 是 T 的机器精度。
// a 是分解前的列主序 n×n 矩阵，b 是右端项，x 是解，b 和 x 都是 n×nrhs 矩阵。
// a、b 或 x 含 NaN 或 Inf 时比值不是有限值，结果不通过。只适用于非奇异的方程组。
template <typename T>
SolveResidual<T> SolveReconstructionResidual(const std::vector<T>& a, std::size_t lda, const std::vector<T>& b,
                                             std::size_t ldb, const std::vector<T>& x, std::size_t ldx, std::size_t n,
                                             std::size_t nrhs)
{
    if (a.size() < lda * n || b.size() < ldb * nrhs || x.size() < ldx * nrhs || lda < n || ldb < n || ldx < n)
    {
        throw std::invalid_argument("SolveReconstructionResidual: argument sizes do not match the dimensions");
    }
    // Keep all intermediates in the wider range until after normalization.
    const long double residualNorm = detail::SolveReconstructionError(a, lda, b, ldb, x, ldx, n, nrhs);
    const long double aNorm = detail::SolveInfinityNorm(a, n, n, lda);
    const long double xNorm = detail::SolveInfinityNorm(x, n, nrhs, ldx);
    const double eps = static_cast<double>(std::numeric_limits<typename TypeTraits<T>::Real>::epsilon());
    SolveResidual<T> result{};
    if (!std::isfinite(residualNorm) || !std::isfinite(aNorm) || !std::isfinite(xNorm))
    {
        result.value = std::numeric_limits<double>::infinity();
    }
    else if (aNorm == 0.0L || xNorm == 0.0L)
    {
        result.value = (residualNorm == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    else
    {
        result.value = static_cast<double>(residualNorm / static_cast<long double>(n) / eps / aNorm / xNorm);
    }
    result.passed = std::isfinite(result.value) && result.value < kSolveResidualThreshold;
    return result;
}
}  // namespace solver_test::checks

#endif  // TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_SOLVE_CHECKS_H
