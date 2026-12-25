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
 * \file lapack_reference.cpp
 * \brief LAPACK 参考实现的类型化封装的实现。
 */

#include "solver_test/lapack_reference.h"

#include <algorithm>
#include <complex>
#include <dlfcn.h>
#include <stdexcept>

namespace
{
// LAPACK 的复数参数按两个连续的实数传递，与 std::complex 的内存布局一致；这里单独声明是为了
// 不依赖任何 LAPACK 实现自带的头文件。
struct ComplexFloat
{
    float real;
    float imag;
};

struct ComplexDouble
{
    double real;
    double imag;
};

// Fortran 调用约定：所有参数按引用传递，整数参数为 32 位，符号名带一个下划线。
extern "C"
{
    void sgetrf_(const int* m, const int* n, float* a, const int* lda, int* ipiv, int* info);
    void dgetrf_(const int* m, const int* n, double* a, const int* lda, int* ipiv, int* info);
    void cgetrf_(const int* m, const int* n, ComplexFloat* a, const int* lda, int* ipiv, int* info);
    void zgetrf_(const int* m, const int* n, ComplexDouble* a, const int* lda, int* ipiv, int* info);
    void ilaver_(int* major, int* minor, int* patch);
}

template <typename T>
struct GetrfCaller;

template <>
struct GetrfCaller<float>
{
    static void Call(int m, int n, float* a, int lda, int* ipiv, int* info) { sgetrf_(&m, &n, a, &lda, ipiv, info); }
};

template <>
struct GetrfCaller<double>
{
    static void Call(int m, int n, double* a, int lda, int* ipiv, int* info) { dgetrf_(&m, &n, a, &lda, ipiv, info); }
};

template <>
struct GetrfCaller<std::complex<float>>
{
    static void Call(int m, int n, std::complex<float>* a, int lda, int* ipiv, int* info)
    {
        cgetrf_(&m, &n, reinterpret_cast<ComplexFloat*>(a), &lda, ipiv, info);
    }
};

template <>
struct GetrfCaller<std::complex<double>>
{
    static void Call(int m, int n, std::complex<double>* a, int lda, int* ipiv, int* info)
    {
        zgetrf_(&m, &n, reinterpret_cast<ComplexDouble*>(a), &lda, ipiv, info);
    }
};

// 测试矩阵的规模远小于 int 的表示范围；超过时属于测试用例自身的错误。
int ToLapackInt(std::size_t value)
{
    if (value > 1000000U)
    {
        throw std::invalid_argument("test matrix dimension exceeds the range supported by the framework");
    }
    return static_cast<int>(value);
}
}  // namespace

namespace solver_test::reference
{
std::string LapackVersion::ToString() const
{
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

LapackVersion GetLapackVersion()
{
    LapackVersion version;
    ilaver_(&version.major, &version.minor, &version.patch);
    return version;
}

std::string GetLapackLibraryPath()
{
    Dl_info owner{};
    if (dladdr(reinterpret_cast<const void*>(&sgetrf_), &owner) == 0 || owner.dli_fname == nullptr)
    {
        return "<unknown>";
    }
    return owner.dli_fname;
}

template <typename T>
LuReference<T> Getrf(const std::vector<T>& a, std::size_t m, std::size_t n)
{
    if (a.size() != m * n)
    {
        throw std::invalid_argument("Getrf: matrix size does not match its dimensions");
    }
    LuReference<T> result;
    result.factors = a;
    const std::size_t pivotCount = std::min(m, n);
    result.ipiv.assign(pivotCount, 0);
    int info = 0;
    const int rows = ToLapackInt(m);
    const int cols = ToLapackInt(n);
    // LAPACK 要求 lda >= max(1, m)。m 为 0 时 lda 取 1，否则 LAPACK 会调用 XERBLA 并终止进程。
    const int lda = rows > 0 ? rows : 1;
    GetrfCaller<T>::Call(rows, cols, result.factors.data(), lda, result.ipiv.data(), &info);
    result.info = info;
    return result;
}

template LuReference<float> Getrf<float>(const std::vector<float>&, std::size_t, std::size_t);
template LuReference<double> Getrf<double>(const std::vector<double>&, std::size_t, std::size_t);
template LuReference<std::complex<float>> Getrf<std::complex<float>>(const std::vector<std::complex<float>>&,
                                                                     std::size_t, std::size_t);
template LuReference<std::complex<double>> Getrf<std::complex<double>>(const std::vector<std::complex<double>>&,
                                                                       std::size_t, std::size_t);
}  // namespace solver_test::reference
