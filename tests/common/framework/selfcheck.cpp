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

#include "solver_test/framework.h"
#include "solver_test/lapack_reference.h"
#include "solver_test/lu_checks.h"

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
    CheckZeroColumnRange();

    std::cout << "SELFCHECK checks=" << g_checks << " failures=" << g_failures << "\n";
    return g_failures == 0 ? 0 : 1;
}
