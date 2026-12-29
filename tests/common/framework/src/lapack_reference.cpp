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
    void sgesv_(const int* n, const int* nrhs, float* a, const int* lda, int* ipiv, float* b, const int* ldb,
                int* info);
    void dgesv_(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b, const int* ldb,
                int* info);
    void cgesv_(const int* n, const int* nrhs, ComplexFloat* a, const int* lda, int* ipiv, ComplexFloat* b,
                const int* ldb, int* info);
    void zgesv_(const int* n, const int* nrhs, ComplexDouble* a, const int* lda, int* ipiv, ComplexDouble* b,
                const int* ldb, int* info);
    void sgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n, float* a, const int* lda, float* s,
                 float* u, const int* ldu, float* vt, const int* ldvt, float* work, const int* lwork, int* info);
    void cgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n, ComplexFloat* a, const int* lda,
                 float* s, ComplexFloat* u, const int* ldu, ComplexFloat* vt, const int* ldvt, ComplexFloat* work,
                 const int* lwork, float* rwork, int* info);
    void dsyev_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w, double* work,
                const int* lwork, int* info);
    void ilaver_(int* major, int* minor, int* patch);
}

template <typename T>
struct GesvCaller;

template <>
struct GesvCaller<float>
{
    static void Call(int n, int nrhs, float* a, int lda, int* ipiv, float* b, int ldb, int* info)
    {
        sgesv_(&n, &nrhs, a, &lda, ipiv, b, &ldb, info);
    }
};

template <>
struct GesvCaller<double>
{
    static void Call(int n, int nrhs, double* a, int lda, int* ipiv, double* b, int ldb, int* info)
    {
        dgesv_(&n, &nrhs, a, &lda, ipiv, b, &ldb, info);
    }
};

template <>
struct GesvCaller<std::complex<float>>
{
    static void Call(int n, int nrhs, std::complex<float>* a, int lda, int* ipiv, std::complex<float>* b, int ldb,
                     int* info)
    {
        cgesv_(&n, &nrhs, reinterpret_cast<ComplexFloat*>(a), &lda, ipiv, reinterpret_cast<ComplexFloat*>(b), &ldb,
               info);
    }
};

template <>
struct GesvCaller<std::complex<double>>
{
    static void Call(int n, int nrhs, std::complex<double>* a, int lda, int* ipiv, std::complex<double>* b, int ldb,
                     int* info)
    {
        zgesv_(&n, &nrhs, reinterpret_cast<ComplexDouble*>(a), &lda, ipiv, reinterpret_cast<ComplexDouble*>(b), &ldb,
               info);
    }
};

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

template <typename T>
struct SvdCaller;

template <>
struct SvdCaller<float>
{
    static void Call(char jobu, char jobvt, int m, int n, float* a, int lda, float* s, float* u, int ldu, float* vt,
                     int ldvt, float* work, int lwork, float*, int* info)
    {
        sgesvd_(&jobu, &jobvt, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, work, &lwork, info);
    }
};

template <>
struct SvdCaller<std::complex<float>>
{
    static void Call(char jobu, char jobvt, int m, int n, std::complex<float>* a, int lda, float* s,
                     std::complex<float>* u, int ldu, std::complex<float>* vt, int ldvt, std::complex<float>* work,
                     int lwork, float* rwork, int* info)
    {
        cgesvd_(&jobu, &jobvt, &m, &n, reinterpret_cast<ComplexFloat*>(a), &lda, s, reinterpret_cast<ComplexFloat*>(u),
                &ldu, reinterpret_cast<ComplexFloat*>(vt), &ldvt, reinterpret_cast<ComplexFloat*>(work), &lwork, rwork,
                info);
    }
};

float ConjugateValue(float value) { return value; }
std::complex<float> ConjugateValue(const std::complex<float>& value) { return std::conj(value); }

float WorkRealPart(float value) { return value; }
float WorkRealPart(const std::complex<float>& value) { return value.real(); }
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
template <typename T>
SolveReference<T> Gesv(const std::vector<T>& a, std::size_t n, const std::vector<T>& b, std::size_t nrhs)
{
    if (a.size() != n * n || b.size() != n * nrhs)
    {
        throw std::invalid_argument("Gesv: matrix size does not match its dimensions");
    }
    SolveReference<T> result;
    result.x = b;
    // xGESV 会用 LU 分解结果覆盖 A 的第一个参数，所以在副本上计算。
    std::vector<T> factored = a;
    std::vector<int> ipiv(n, 0);
    int info = 0;
    const int order = ToLapackInt(n);
    const int rhsCount = ToLapackInt(nrhs);
    // LAPACK 要求 lda、ldb 都不小于 max(1, n)，n 为 0 时取 1。
    const int ld = order > 0 ? order : 1;
    GesvCaller<T>::Call(order, rhsCount, factored.data(), ld, ipiv.data(), result.x.data(), ld, &info);
    result.info = info;
    return result;
}

template SolveReference<float> Gesv<float>(const std::vector<float>&, std::size_t, const std::vector<float>&,
                                           std::size_t);
template SolveReference<double> Gesv<double>(const std::vector<double>&, std::size_t, const std::vector<double>&,
                                             std::size_t);
template SolveReference<std::complex<float>> Gesv<std::complex<float>>(const std::vector<std::complex<float>>&,
                                                                       std::size_t,
                                                                       const std::vector<std::complex<float>>&,
                                                                       std::size_t);
template SolveReference<std::complex<double>> Gesv<std::complex<double>>(const std::vector<std::complex<double>>&,
                                                                         std::size_t,
                                                                         const std::vector<std::complex<double>>&,
                                                                         std::size_t);

template <typename T>
static void CopySvdVectors(SvdReference<T>& result, const std::vector<T>& uWork, const std::vector<T>& vtWork,
                           std::size_t m, std::size_t n, std::size_t uCols, std::size_t vCols, int ldu, int ldvt)
{
    // 结果矩阵按紧凑列主序存放（前导维分别为 m 与 n），便于与设备输出逐列对照。
    result.u.assign(m * uCols, T{});
    for (std::size_t col = 0; col < uCols; ++col)
    {
        for (std::size_t row = 0; row < m; ++row)
        {
            result.u[row + m * col] = uWork[row + static_cast<std::size_t>(ldu) * col];
        }
    }
    // LAPACK 的 VT/VH 是 vCols×n（前导维 ldvt），V(c, r) = conj(VT(r, c))，即 V = (VT)^H。
    result.v.assign(n * vCols, T{});
    for (std::size_t col = 0; col < vCols; ++col)
    {
        for (std::size_t row = 0; row < n; ++row)
        {
            result.v[row + n * col] = ConjugateValue(vtWork[col + static_cast<std::size_t>(ldvt) * row]);
        }
    }
}

template <typename T>
static SvdReference<T> EmptySvd(std::size_t m, std::size_t n, bool full)
{
    SvdReference<T> result;
    // LAPACK 对空矩阵直接返回，完整向量模式的非空侧仍需一组正交基。
    if (full)
    {
        auto& basis = m == 0 ? result.v : result.u;
        const std::size_t order = std::max(m, n);
        basis.assign(order * order, T{});
        for (std::size_t i = 0; i < order; ++i)
        {
            basis[i * order + i] = T{1};
        }
    }
    return result;
}

template <typename T>
SvdReference<T> Gesvd(const std::vector<T>& a, std::size_t m, std::size_t n, SvdJob job)
{
    if (a.size() != m * n)
    {
        throw std::invalid_argument("Gesvd: matrix size does not match its dimensions");
    }
    using Real = typename TypeTraits<T>::Real;
    const std::size_t k = std::min(m, n);
    const bool full = job == SvdJob::kFullVectors;
    const int rows = ToLapackInt(m);
    const int cols = ToLapackInt(n);
    if (k == 0)
    {
        return EmptySvd<T>(m, n, full);
    }
    SvdReference<T> result;
    result.s.assign(k, Real{0});
    const bool vectors = job != SvdJob::kNoVectors;
    const char mode = full ? 'A' : (vectors ? 'S' : 'N');
    const std::size_t uCols = full ? m : (vectors ? k : 0);
    const std::size_t vCols = full ? n : (vectors ? k : 0);
    std::vector<T> aWork(a);
    std::vector<Real> sWork(std::max<std::size_t>(k, 1), Real{0});
    // LAPACK 要求 ldu >= 1，jobu != 'N' 时 ldu >= m；ldvt 的下限同理（'A' 时为 n，'S' 时为 min(m,n)）。
    const int lda = ToLapackInt(m > 0 ? m : 1);
    const int ldu = vectors ? lda : 1;
    const int ldvt = ToLapackInt(std::max<std::size_t>(1, vCols));
    std::vector<T> uWork(static_cast<std::size_t>(ldu) * (uCols > 0 ? uCols : 1), T{});
    std::vector<T> vtWork(static_cast<std::size_t>(ldvt) * (n > 0 ? n : 1), T{});
    std::vector<Real> rwork(std::max<std::size_t>(5 * k, 1), Real{0});

    using Caller = SvdCaller<T>;
    // 先做 lwork = -1 的工作区查询，再按 LAPACK 建议的大小分配并真正执行。
    T workQuery{};
    int querySize = -1;
    Caller::Call(mode, mode, rows, cols, aWork.data(), lda, sWork.data(), uWork.data(), ldu, vtWork.data(), ldvt,
                 &workQuery, querySize, rwork.data(), &result.info);
    if (result.info != 0)
    {
        return result;
    }
    const int lwork = std::max(1, static_cast<int>(WorkRealPart(workQuery) + 0.5));
    std::vector<T> work(static_cast<std::size_t>(lwork), T{});
    aWork = a;
    Caller::Call(mode, mode, rows, cols, aWork.data(), lda, sWork.data(), uWork.data(), ldu, vtWork.data(), ldvt,
                 work.data(), lwork, rwork.data(), &result.info);

    std::copy_n(sWork.begin(), k, result.s.begin());
    if (vectors)
    {
        CopySvdVectors(result, uWork, vtWork, m, n, uCols, vCols, ldu, ldvt);
    }
    return result;
}

template SvdReference<float> Gesvd<float>(const std::vector<float>&, std::size_t, std::size_t, SvdJob);
template SvdReference<std::complex<float>> Gesvd<std::complex<float>>(const std::vector<std::complex<float>>&,
                                                                      std::size_t, std::size_t, SvdJob);

std::vector<double> SyevEigenvalues(const std::vector<float>& a, std::size_t n)
{
    const int order = ToLapackInt(n);
    if (a.size() != n * n)
    {
        throw std::invalid_argument("SyevEigenvalues: matrix size does not match its order");
    }
    if (n == 0) return {};

    std::vector<double> matrix(a.begin(), a.end()), w(n);
    const int lwork = 3 * order - 1;
    std::vector<double> work(lwork);
    int info = 0;
    dsyev_("N", "L", &order, matrix.data(), &order, w.data(), work.data(), &lwork, &info);
    if (info != 0)
    {
        throw std::runtime_error("DSYEV failed with info=" + std::to_string(info));
    }
    return w;
}
}  // namespace solver_test::reference
