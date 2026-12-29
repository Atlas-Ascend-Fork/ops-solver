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
 * \file lu_checks.h
 * \brief LU 分解的检查方法，供 getrf、getrs、getri 等同族算子共用。
 *
 * 残差按 LAPACK 测试包对 LU 分解的归一化方式计算：|P·L·U − A|₁ / (n · eps · ‖A‖₁)，
 * 其中 eps 取被测数据类型的机器精度，阈值取 LAPACK 测试包输入文件（dtest.in 等）使用的 30。
 * 检查只用到矩阵乘法和范数，在 CPU 上以提升后的精度计算，不依赖参考实现。
 */

#ifndef TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_LU_CHECKS_H
#define TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_LU_CHECKS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "solver_test/framework.h"

namespace solver_test::checks
{
// 归一化残差的阈值，与 LAPACK 测试包输入文件（dtest.in、stest.in、ctest.in、ztest.in）中 THRESH 的取值相同。
// LAPACK 测试包的 xGET01 用这个阈值判定 LU 分解的残差是否通过。
constexpr double kLuResidualThreshold = 30.0;

// 归一化残差。value 为残差与阈值的比值意义下的原始数值，passed 表示是否低于 kLuResidualThreshold。
// 矩阵为零时残差也为零，比值记为 0；矩阵为零而残差不为零时比值记为无穷大。
template <typename T>
struct LuResidual
{
    double value = 0.0;
    bool passed = false;
};

namespace detail
{
// 按主元下标逐步对 A 做行交换，得到 P·A。ipiv 从 1 开始计数，下标越界时抛出异常。
template <typename T>
std::vector<PromotedT<T>> ApplyRowSwaps(const std::vector<T>& a, const std::vector<int>& ipiv, std::size_t m,
                                        std::size_t n)
{
    std::vector<PromotedT<T>> pa(m * n);
    for (std::size_t col = 0; col < n; ++col)
    {
        for (std::size_t row = 0; row < m; ++row)
        {
            pa[ColumnMajorIndex(m, row, col)] = ReadElement<T>(a, m, row, col);
        }
    }
    for (std::size_t pivot = 0; pivot < ipiv.size(); ++pivot)
    {
        const int index = ipiv[pivot];
        if (index < 1 || static_cast<std::size_t>(index) > m)
        {
            throw std::invalid_argument("LuReconstructionResidual: pivot index is out of range");
        }
        const std::size_t target = static_cast<std::size_t>(index) - 1;
        for (std::size_t col = 0; col < n; ++col)
        {
            std::swap(pa[ColumnMajorIndex(m, pivot, col)], pa[ColumnMajorIndex(m, target, col)]);
        }
    }
    return pa;
}

// 计算 P·A − L·U，结果以提升后的精度存放。
// L 是 m×k 的单位下三角矩阵，存放在 lu 的下三角部分；U 是 k×n 的上三角矩阵。
// 行号不小于列号时 U 的元素为零，这些位置存放的是 L。
template <typename T>
std::vector<PromotedT<T>> LuReconstructionError(const std::vector<PromotedT<T>>& pa, const std::vector<T>& lu,
                                                std::size_t m, std::size_t n)
{
    const std::size_t k = std::min(m, n);
    std::vector<PromotedT<T>> residual(m * n);
    for (std::size_t col = 0; col < n; ++col)
    {
        for (std::size_t row = 0; row < m; ++row)
        {
            PromotedT<T> sum = pa[ColumnMajorIndex(m, row, col)];
            const std::size_t terms = std::min(row, k);
            for (std::size_t p = 0; p < terms; ++p)
            {
                if (col >= p)
                {
                    sum -= ReadElement<T>(lu, m, row, p) * ReadElement<T>(lu, m, p, col);
                }
            }
            if (row < k && col >= row)
            {
                sum -= ReadElement<T>(lu, m, row, col);
            }
            residual[ColumnMajorIndex(m, row, col)] = sum;
        }
    }
    return residual;
}
}  // namespace detail

// a 是分解前的列主序 m×n 矩阵，lu 是分解结果（lda = m），ipiv 从 1 开始计数。
// a 或 lu 含 NaN 或 Inf 时比值不是有限值，结果不通过。
template <typename T>
LuResidual<T> LuReconstructionResidual(const std::vector<T>& a, const std::vector<T>& lu, const std::vector<int>& ipiv,
                                       std::size_t m, std::size_t n)
{
    const std::size_t k = std::min(m, n);
    if (a.size() != m * n || lu.size() != m * n || ipiv.size() != k)
    {
        throw std::invalid_argument("LuReconstructionResidual: argument sizes do not match the dimensions");
    }
    // 先按主元对 A 做行交换，得到 P·A；再逐列减去 L·U。
    auto pa = detail::ApplyRowSwaps<T>(a, ipiv, m, n);
    auto residual = detail::LuReconstructionError<T>(pa, lu, m, n);
    // 同步缩放两侧，避免列和溢出或极小矩阵的归一化分母下溢。
    double scale = 0.0;
    for (const auto& value : pa)
    {
        scale = std::max({scale, std::abs(std::real(value)), std::abs(std::imag(value))});
    }
    if (scale > 0.0 && std::isfinite(scale))
    {
        for (std::size_t i = 0; i < pa.size(); ++i)
        {
            pa[i] /= scale;
            residual[i] /= scale;
        }
    }
    const double residualNorm = PromotedOneNorm(residual, m, n, m);
    const double aNorm = PromotedOneNorm(pa, m, n, m);
    const double eps = static_cast<double>(std::numeric_limits<typename TypeTraits<T>::Real>::epsilon());
    LuResidual<T> result{};
    if (aNorm == 0.0)
    {
        result.value = (residualNorm == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    else
    {
        result.value = residualNorm / (static_cast<double>(n) * eps * aNorm);
    }
    result.passed = std::isfinite(result.value) && result.value < kLuResidualThreshold;
    return result;
}

// 主元下标的范围检查：第 pivot 个主元（pivot 从 0 开始计数）只能与本行或它下面的行交换，
// 所以下标在 [pivot + 1, m] 内。发现问题时把原因写入 reason。
inline bool PivotsAreWellFormed(const std::vector<int>& ipiv, std::size_t m, std::string* reason)
{
    if (reason == nullptr)
    {
        throw std::invalid_argument("PivotsAreWellFormed: reason must not be null");
    }
    for (std::size_t pivot = 0; pivot < ipiv.size(); ++pivot)
    {
        if (ipiv[pivot] < static_cast<int>(pivot) + 1 || static_cast<std::size_t>(ipiv[pivot]) > m)
        {
            *reason = "pivot " + std::to_string(pivot + 1) + " is " + std::to_string(ipiv[pivot]) + ", expected in [" +
                      std::to_string(pivot + 1) + ", " + std::to_string(m) + "]";
            return false;
        }
    }
    return true;
}

// LU 分解结果的结构检查：主元下标在合法范围内（见 PivotsAreWellFormed）。L 的单位对角元不占用存储，结果矩阵的对角线位置
// 存放的是 U 的对角元，因此不能用它判断 L 的对角元是否为 1。
// 发现问题时把原因写入 reason。
template <typename T>
bool LuFactorsAreWellFormed(const std::vector<T>& lu, const std::vector<int>& ipiv, std::size_t m, std::size_t n,
                            std::string* reason)
{
    if (reason == nullptr)
    {
        throw std::invalid_argument("LuFactorsAreWellFormed: reason must not be null");
    }
    const std::size_t k = std::min(m, n);
    if (lu.size() != m * n || ipiv.size() != k)
    {
        *reason = "argument sizes do not match the dimensions";
        return false;
    }
    return PivotsAreWellFormed(ipiv, m, reason);
}
}  // namespace solver_test::checks

#endif  // TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_LU_CHECKS_H
