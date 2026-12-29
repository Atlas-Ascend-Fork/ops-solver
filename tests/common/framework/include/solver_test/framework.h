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
 * \file framework.h
 * \brief C++ 一致性测试基础库的公共部分：数据类型、矩阵生成和与设备无关的矩阵运算。
 *
 * 本头文件只依赖标准库，可以在没有 NPU 的主机上单独编译，供参考实现和残差检查使用。
 */

#ifndef TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_FRAMEWORK_H
#define TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_FRAMEWORK_H

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace solver_test
{
// 测试支持的数据类型。Promoted 是残差计算时提升到的精度：单精度一律提升到 double，
// 避免 CPU 参考计算本身的舍入误差干扰对设备结果的判断。
template <typename T>
struct TypeTraits;

template <>
struct TypeTraits<float>
{
    using Real = float;
    using Promoted = double;
    static constexpr bool kComplex = false;
    static constexpr const char* kName = "float32";
};

template <>
struct TypeTraits<double>
{
    using Real = double;
    using Promoted = double;
    static constexpr bool kComplex = false;
    static constexpr const char* kName = "float64";
};

template <>
struct TypeTraits<std::complex<float>>
{
    using Real = float;
    using Promoted = std::complex<double>;
    static constexpr bool kComplex = true;
    static constexpr const char* kName = "complex64";
};

template <>
struct TypeTraits<std::complex<double>>
{
    using Real = double;
    using Promoted = std::complex<double>;
    static constexpr bool kComplex = true;
    static constexpr const char* kName = "complex128";
};

template <typename T>
using PromotedT = typename TypeTraits<T>::Promoted;

// 列主序存储下第 row 行、第 col 列元素的下标。
inline std::size_t ColumnMajorIndex(std::size_t lda, std::size_t row, std::size_t col) { return row + lda * col; }

// 确定性随机数源：同一个种子在任何平台上产生同一个序列，失败可以用种子复现。
class Rng
{
   public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}

    // 返回 [-1, 1) 内的均匀分布实数。
    double NextUniform()
    {
        state_ += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return static_cast<double>(z >> 11) / static_cast<double>(1ULL << 53) * 2.0 - 1.0;
    }

    template <typename T>
    T Next();

   private:
    std::uint64_t state_;
};

template <>
inline float Rng::Next<float>()
{
    return static_cast<float>(NextUniform());
}

template <>
inline double Rng::Next<double>()
{
    return NextUniform();
}

template <>
inline std::complex<float> Rng::Next<std::complex<float>>()
{
    // 分两步取值，固定先实部后虚部：写在一个表达式里时两个实参的求值顺序由编译器决定。
    const float real = static_cast<float>(NextUniform());
    const float imag = static_cast<float>(NextUniform());
    return std::complex<float>(real, imag);
}

template <>
inline std::complex<double> Rng::Next<std::complex<double>>()
{
    const double real = NextUniform();
    const double imag = NextUniform();
    return std::complex<double>(real, imag);
}

// 输入矩阵的种类。
enum class MatrixKind
{
    kRandom,     // 元素均匀分布在 [-1, 1)，良态
    kZeroColumn  // 指定的列全为零：xGETRF 必须在该列报告恰好为零的主元
};

// 生成列主序的 m×n 矩阵（lda = m）。zeroColumn 从 1 开始计数，只在 kZeroColumn 下生效。
template <typename T>
std::vector<T> GenerateMatrix(MatrixKind kind, std::size_t m, std::size_t n, std::uint64_t seed,
                              std::size_t zeroColumn = 1)
{
    if (kind == MatrixKind::kZeroColumn && (zeroColumn < 1 || zeroColumn > n))
    {
        throw std::invalid_argument("GenerateMatrix: zeroColumn must be in [1, n] for kZeroColumn");
    }
    std::vector<T> a(m * n);
    Rng rng(seed);
    for (std::size_t col = 0; col < n; ++col)
    {
        for (std::size_t row = 0; row < m; ++row)
        {
            const bool isZero = (kind == MatrixKind::kZeroColumn) && (col + 1 == zeroColumn);
            a[ColumnMajorIndex(m, row, col)] = isZero ? T{} : rng.Next<T>();
        }
    }
    return a;
}

template <typename T>
PromotedT<T> ReadElement(const std::vector<T>& a, std::size_t lda, std::size_t row, std::size_t col)
{
    const T& value = a[ColumnMajorIndex(lda, row, col)];
    if constexpr (TypeTraits<T>::kComplex)
    {
        return PromotedT<T>(value.real(), value.imag());
    }
    else
    {
        return static_cast<PromotedT<T>>(value);
    }
}

template <typename T>
bool AllFinite(const std::vector<T>& a)
{
    for (const T& value : a)
    {
        if constexpr (TypeTraits<T>::kComplex)
        {
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
            {
                return false;
            }
        }
        else
        {
            if (!std::isfinite(static_cast<double>(value)))
            {
                return false;
            }
        }
    }
    return true;
}

// 列求和范数（LAPACK 中的 "1" 范数）：各列元素绝对值之和的最大值。累加时按最大值缩放，避免溢出。
template <typename T>
double OneNorm(const std::vector<T>& a, std::size_t m, std::size_t n, std::size_t lda)
{
    double norm = 0.0;
    for (std::size_t col = 0; col < n; ++col)
    {
        double sum = 0.0;
        double scale = 0.0;
        for (std::size_t row = 0; row < m; ++row)
        {
            double magnitude = std::abs(ReadElement<T>(a, lda, row, col));
            if (magnitude == 0.0)
            {
                continue;
            }
            if (magnitude > scale)
            {
                const double ratio = scale / magnitude;
                scale = magnitude;
                sum = sum * ratio + 1.0;
            }
            else
            {
                sum += magnitude / scale;
            }
        }
        const double columnNorm = scale * sum;
        // 含 NaN 的列不能参与取最大值：std::max 会把它丢掉，使范数看起来是有限值。
        if (std::isnan(columnNorm))
        {
            return columnNorm;
        }
        norm = std::max(norm, columnNorm);
    }
    return norm;
}

// 已提升精度（double 或 complex<double>）的列主序矩阵的列求和范数。
template <typename P>
double PromotedOneNorm(const std::vector<P>& a, std::size_t m, std::size_t n, std::size_t lda)
{
    double norm = 0.0;
    for (std::size_t col = 0; col < n; ++col)
    {
        double sum = 0.0;
        for (std::size_t row = 0; row < m; ++row)
        {
            sum += std::abs(a[ColumnMajorIndex(lda, row, col)]);
        }
        if (std::isnan(sum))
        {
            return sum;
        }
        norm = std::max(norm, sum);
    }
    return norm;
}

namespace detail
{
// 列主序矩阵的行求和范数，元素值由 value 取出。
template <typename T, typename Getter>
double RowSumNorm(const std::vector<T>& a, std::size_t m, std::size_t n, std::size_t lda, Getter value)
{
    double norm = 0.0;
    for (std::size_t row = 0; row < m; ++row)
    {
        double sum = 0.0;
        for (std::size_t col = 0; col < n; ++col)
        {
            sum += std::abs(value(a, lda, row, col));
        }
        if (std::isnan(sum))
        {
            return sum;
        }
        norm = std::max(norm, sum);
    }
    return norm;
}
}  // namespace detail

// 行求和范数（LAPACK 中的 "无穷" 范数）：各行元素绝对值之和的最大值。含 NaN 或 Inf 时返回该值。
template <typename T>
double InfinityNorm(const std::vector<T>& a, std::size_t m, std::size_t n, std::size_t lda)
{
    return detail::RowSumNorm(a, m, n, lda,
                              [](const std::vector<T>& v, std::size_t ld, std::size_t row, std::size_t col)
                              { return ReadElement<T>(v, ld, row, col); });
}

// 已提升精度（double 或 complex<double>）的列主序矩阵的行求和范数。
template <typename P>
double PromotedInfinityNorm(const std::vector<P>& a, std::size_t m, std::size_t n, std::size_t lda)
{
    return detail::RowSumNorm(a, m, n, lda,
                              [](const std::vector<P>& v, std::size_t ld, std::size_t row, std::size_t col)
                              { return v[ColumnMajorIndex(ld, row, col)]; });
}
}  // namespace solver_test

#endif  // TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_FRAMEWORK_H
