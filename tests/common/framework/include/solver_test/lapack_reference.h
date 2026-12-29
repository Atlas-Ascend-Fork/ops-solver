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
 * \file lapack_reference.h
 * \brief LAPACK 参考实现的类型化封装。
 *
 * 这是测试基础库中唯一直接接触 LAPACK 的入口：这里用 Fortran 调用约定声明用到的 LAPACK 例程，
 * 不依赖 LAPACKE 头文件，只需要在链接时提供 liblapack 和 libblas。其他测试代码只包含本头文件。
 */

#ifndef TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_LAPACK_REFERENCE_H
#define TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_LAPACK_REFERENCE_H

#include <complex>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "solver_test/framework.h"

namespace solver_test::reference
{
struct LapackVersion
{
    int major = 0;
    int minor = 0;
    int patch = 0;

    std::string ToString() const;
};

// 实际链接的 LAPACK 的版本号，来自 LAPACK 自带的 ILAVER 例程。
LapackVersion GetLapackVersion();

// 提供 xGETRF 符号的库文件路径，用于确认运行时加载的不是另一份 LAPACK 实现。
std::string GetLapackLibraryPath();

// xGETRF 的参考结果。factors 是列主序的 m×n 矩阵（lda = m），前 min(m, n) 个主元下标存放在 ipiv 中
// （从 1 开始计数），info 采用 LAPACK 的语义：info = i 表示 U 的第 i 个对角元恰好为零。
template <typename T>
struct LuReference
{
    std::vector<T> factors;
    std::vector<int> ipiv;
    int info = 0;
};

// 调用 LAPACK 的 xGETRF。a 是列主序的 m×n 矩阵（lda = m；m 为 0 时把 lda = 1 传给 LAPACK，满足它的下限要求）。
// 这里按 LP64 约定声明整数参数（32 位）。符号名不带后缀的 ILP64 版 LAPACK 不能使用，
// 它的整数是 64 位，传入 32 位变量的地址会破坏内存；带 64_ 等后缀的 ILP64 版本在链接阶段就会报错。
template <typename T>
LuReference<T> Getrf(const std::vector<T>& a, std::size_t m, std::size_t n);

// xGESV 的参考结果。x 是列主序的 n×nrhs 的解；info 采用 LAPACK 的语义：info = i 表示 U 的第 i 个对角元
// 恰好为零，此时方程组没有被求解，x 的内容没有定义。
template <typename T>
struct SolveReference
{
    std::vector<T> x;
    int info = 0;
};

// 调用 LAPACK 的 xGESV 求解 A·X = B。a 是列主序的 n×n 矩阵，b 是列主序的 n×nrhs 的右端项（lda = ldb = n，
// n 为 0 时把 1 传给 LAPACK，满足它的下限要求）。LP64 约定与 Getrf 相同。
template <typename T>
SolveReference<T> Gesv(const std::vector<T>& a, std::size_t n, const std::vector<T>& b, std::size_t nrhs);
// xGESVD 的向量输出模式：kNoVectors 对应 job='N'（只算奇异值），kFullVectors 对应 job='A'
// （完整 m×m 的 U 与 n×n 的 V），kEconomyVectors 对应 job='S'（精简 m×k 的 U 与 n×k 的 V，k = min(m, n)）。
enum class SvdJob
{
    kNoVectors,
    kFullVectors,
    kEconomyVectors
};

// xGESVD 的参考结果。奇异值 s 为 min(m, n) 个降序实数（对复数类型实数部分类型为 float）；
// u、v 均为列主序且前导维分别为 m、n：kFullVectors 时分别为 m×m 与 n×n，kEconomyVectors 时分别为
// m×min(m,n) 与 n×min(m,n)，kNoVectors 时为空。LAPACK 原生返回 VT（复数为 VH），这里已转置（并取共轭）
// 回 V，满足 A = U·Σ·V^H。info 为 LAPACK 原生语义：0 表示收敛，正整数表示未收敛的超对角元个数。
template <typename T>
struct SvdReference
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, std::complex<float>>,
                  "Gesvd supports only float and std::complex<float>");

    std::vector<typename TypeTraits<T>::Real> s;
    std::vector<T> u;
    std::vector<T> v;
    int info = 0;
};

// 调用 LAPACK 的 SGESVD 或 CGESVD。a 是列主序的 m×n 矩阵（lda = m，大小须等于 m*n）。
// 不修改输入 a；LAPACK 内部会覆写传入的工作副本。支持 jobz 的三种模式（full / econ / 仅奇异值）。
template <typename T>
SvdReference<T> Gesvd(const std::vector<T>& a, std::size_t m, std::size_t n, SvdJob job);

// 将列主序的 FP32 实对称矩阵提升到双精度，用 DSYEV 读取下三角并返回升序特征值。
std::vector<double> SyevEigenvalues(const std::vector<float>& a, std::size_t n);
}  // namespace solver_test::reference

#endif  // TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_LAPACK_REFERENCE_H
