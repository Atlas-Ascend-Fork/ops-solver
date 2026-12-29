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
 * \file eigen_checks.h
 * \brief FP32 实对称特征值分解的归一化残差检查。
 *
 * 参考 LAPACK 的 SDRVST 检查重构误差、正交性及两种求解模式的特征值差异。
 * 另用双精度参考特征值检查带特征向量的结果。全部残差在 CPU 上以双精度累加。
 */

#ifndef TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_EIGEN_CHECKS_H
#define TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_EIGEN_CHECKS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "solver_test/framework.h"

namespace solver_test::checks
{
// LAPACK 对称特征值问题测试输入文件 TESTING/sep.in 中的 THRESH。
constexpr double kEigenResidualThreshold = 60.0;

struct EigenResiduals
{
    double reconstruction;
    double orthogonality;
    double modeDifference;
    double referenceDifference;
};

namespace detail
{
inline double EigenResidualRatio(double error, double scale)
{
    if (scale == 0.0 || std::signbit(scale) || !std::isfinite(scale))
    {
        return std::numeric_limits<double>::infinity();
    }
    return error / scale;
}
}  // namespace detail

// a 是完整的列主序对称矩阵，q 的各列是与 w 对应的特征向量。
// valuesOnly 是不求特征向量时的特征值。三组特征值均按升序排列。
inline EigenResiduals SymmetricEigenResiduals(const std::vector<float>& a, const std::vector<float>& w,
                                              const std::vector<float>& q, const std::vector<float>& valuesOnly,
                                              const std::vector<double>& reference)
{
    const std::size_t n = w.size();
    if (n == 0 || a.size() / n != n || a.size() % n != 0 || q.size() != a.size() || valuesOnly.size() != n ||
        reference.size() != n)
    {
        throw std::invalid_argument("SymmetricEigenResiduals: argument sizes do not match the matrix order");
    }
    // std::max 会忽略第二个参数中的 NaN，须在计算列范数之前拒绝非有限值。
    if (!AllFinite(a) || !AllFinite(w) || !AllFinite(q) || !AllFinite(valuesOnly) || !AllFinite(reference))
    {
        constexpr double invalid = std::numeric_limits<double>::infinity();
        return {invalid, invalid, invalid, invalid};
    }

    EigenResiduals errors{};
    double largest = 0.0;
    for (std::size_t col = 0; col < n; ++col)
    {
        const double value = w[col];
        largest = std::max(largest, std::abs(value));
        errors.modeDifference = std::max(errors.modeDifference, std::abs(value - valuesOnly[col]));
        errors.referenceDifference = std::max(errors.referenceDifference, std::abs(value - reference[col]));

        // 逐列求 A - Q·diag(w)·Qᵀ 和 I - Q·Qᵀ 的 1 范数，共用两个内积中的乘积。
        double colError = 0.0;
        double colOrth = 0.0;
        for (std::size_t row = 0; row < n; ++row)
        {
            double projected = 0.0;
            double product = 0.0;
            for (std::size_t k = 0; k < n; ++k)
            {
                const double term = ReadElement(q, n, row, k) * ReadElement(q, n, col, k);
                projected += term * w[k];
                product += term;
            }
            colError += std::abs(ReadElement(a, n, row, col) - projected);
            colOrth += std::abs((row == col ? 1.0 : 0.0) - product);
        }
        errors.reconstruction = std::max(errors.reconstruction, colError);
        errors.orthogonality = std::max(errors.orthogonality, colOrth);
    }

    constexpr double eps = std::numeric_limits<float>::epsilon();
    constexpr double safeMin = std::numeric_limits<float>::min();
    const double aNorm = std::max(safeMin, OneNorm(a, n, n, n));
    const double eigenvalueScale = std::max(safeMin, largest * eps);
    return {detail::EigenResidualRatio(errors.reconstruction, aNorm * n * eps),
            detail::EigenResidualRatio(errors.orthogonality, n * eps),
            detail::EigenResidualRatio(errors.modeDifference, eigenvalueScale),
            detail::EigenResidualRatio(errors.referenceDifference, eigenvalueScale)};
}
}  // namespace solver_test::checks

#endif  // TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_EIGEN_CHECKS_H
