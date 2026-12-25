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

#include <cstddef>
#include <string>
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
}  // namespace solver_test::reference

#endif  // TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_LAPACK_REFERENCE_H
