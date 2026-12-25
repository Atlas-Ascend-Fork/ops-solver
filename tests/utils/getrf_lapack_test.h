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
 * \file getrf_lapack_test.h
 * \brief getrf 与 LAPACK xGETRF 的一致性用例，由 tests/sgetrf/sgetrf_lapack_test.cpp 和
 * tests/cgetrf/cgetrf_lapack_test.cpp 共用。
 *
 * 对每个用例，先用 LAPACK 在主机上算出参考结果，再在设备上运行 getrf，然后检查：
 * - info 与 LAPACK 的 info 相同（奇异矩阵报告同一个主元位置）；
 * - 分解结果不含 NaN 或 Inf，主元下标在合法范围内；
 * - 归一化残差 |P·L·U − A|₁ / (n · eps · ‖A‖₁) 低于阈值。
 * 设备与 LAPACK 的选主元顺序可以不同，因此不逐元素比较分解结果，而是比较分解满足的数学性质。
 */

#ifndef TESTS_UTILS_GETRF_LAPACK_TEST_H
#define TESTS_UTILS_GETRF_LAPACK_TEST_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "cann_ops_solver.h"
#include "solver_test/device.h"
#include "solver_test/framework.h"
#include "solver_test/lapack_reference.h"
#include "solver_test/lu_checks.h"

namespace solver_test
{
// 设备侧的 getrf 接口：实数和复数各一个，这里按数据类型分发到对应的接口。
template <typename T>
struct GetrfApi;

template <>
struct GetrfApi<float>
{
    using DeviceType = float;
    static constexpr auto BufferSize = aclsolverSgetrf_bufferSize;
    static constexpr auto Factorize = aclsolverSgetrf;
};

template <>
struct GetrfApi<std::complex<float>>
{
    using DeviceType = aclFloatComplex;
    static constexpr auto BufferSize = aclsolverCgetrf_bufferSize;
    static constexpr auto Factorize = aclsolverCgetrf;
};

struct GetrfCase
{
    const char* name;
    int m;
    int n;
    MatrixKind kind;
    int zeroColumn;  // 从 1 开始计数，只在 kZeroColumn 下生效
};

// 覆盖方阵、宽矩阵、高矩阵，以及零列位于不同位置（主元列范围内）的奇异矩阵。
inline constexpr GetrfCase kGetrfCases[] = {
    {"square_1x1", 1, 1, MatrixKind::kRandom, 0},
    {"square_16x16", 16, 16, MatrixKind::kRandom, 0},
    {"near_square_33x32", 33, 32, MatrixKind::kRandom, 0},
    {"wide_8x24", 8, 24, MatrixKind::kRandom, 0},
    {"tall_24x8", 24, 8, MatrixKind::kRandom, 0},
    {"singular_zero_column_5_of_16x16", 16, 16, MatrixKind::kZeroColumn, 5},
    {"singular_zero_column_3_of_8x24", 8, 24, MatrixKind::kZeroColumn, 3},
    {"singular_zero_column_7_of_24x8", 24, 8, MatrixKind::kZeroColumn, 7},
};

// 测试套件的基类：按数据类型区分，参数是用例。
// 每个数据类型的测试套件共用一个设备环境，由 gtest 在套件开始和结束时创建、销毁。
template <typename T>
class GetrfLapackTest : public ::testing::TestWithParam<GetrfCase>
{
   public:
    static void SetUpTestSuite() { session_ = std::make_unique<device::Session>(device::DeviceIdFromEnvironment()); }

    static void TearDownTestSuite() { session_.reset(); }

    static device::Session& Session() { return *session_; }

   private:
    static std::unique_ptr<device::Session> session_;
};

template <typename T>
std::unique_ptr<device::Session> GetrfLapackTest<T>::session_;

inline std::string GetrfCaseName(const ::testing::TestParamInfo<GetrfCase>& info) { return info.param.name; }

// 状态码的名称，用于让失败信息可读。
inline std::string StatusName(int status)
{
    switch (status)
    {
        case ACLSOLVER_STATUS_SUCCESS:
            return "SUCCESS";
        case ACLSOLVER_STATUS_INVALID_VALUE:
            return "INVALID_VALUE";
        case ACLSOLVER_STATUS_ALLOC_FAILED:
            return "ALLOC_FAILED";
        case ACLSOLVER_STATUS_EXECUTION_FAILED:
            return "EXECUTION_FAILED";
        case ACLSOLVER_STATUS_INTERNAL_ERROR:
            return "INTERNAL_ERROR";
        case ACLSOLVER_STATUS_NOT_SUPPORTED:
            return "NOT_SUPPORTED";
        case ACLSOLVER_STATUS_ARCH_MISMATCH:
            return "ARCH_MISMATCH";
        case ACLSOLVER_STATUS_HANDLE_IS_NULLPTR:
            return "HANDLE_IS_NULLPTR";
        default:
            return "status " + std::to_string(status);
    }
}
// 测试名形如 Cases/SgetrfLapack.MatchesLapackReference/square_16x16。
template <typename T>
void RunGetrfLapackCase(const GetrfCase& testCase)
{
    using Api = GetrfApi<T>;
    static_assert(sizeof(typename Api::DeviceType) == sizeof(T), "device and host element sizes must match");

    device::Session& session = GetrfLapackTest<T>::Session();
    const std::size_t m = static_cast<std::size_t>(testCase.m);
    const std::size_t n = static_cast<std::size_t>(testCase.n);
    const std::size_t pivotCount = std::min(m, n);
    // 同一个用例在不同数据类型下使用同一个种子，便于对照。
    const std::vector<T> a = GenerateMatrix<T>(testCase.kind, m, n, 20261224U + static_cast<std::uint64_t>(m * 131 + n),
                                               testCase.zeroColumn);
    const reference::LuReference<T> reference = reference::Getrf(a, m, n);

    device::Buffer matrixBuffer(m * n * sizeof(T));
    device::Buffer pivotBuffer(pivotCount * sizeof(int));
    device::Buffer infoBuffer(sizeof(int));
    device::UploadVector(matrixBuffer, a);

    int workspaceSize = -1;
    const int queryStatus = Api::BufferSize(session.Handle(), testCase.m, testCase.n,
                                            matrixBuffer.As<typename Api::DeviceType>(), testCase.m, &workspaceSize);
    ASSERT_EQ(queryStatus, ACLSOLVER_STATUS_SUCCESS) << "bufferSize returned " << StatusName(queryStatus);
    ASSERT_GE(workspaceSize, 0);
    device::Buffer workspaceBuffer(static_cast<std::size_t>(workspaceSize) * sizeof(T));

    const int status = Api::Factorize(
        session.Handle(), testCase.m, testCase.n, matrixBuffer.As<typename Api::DeviceType>(), testCase.m,
        workspaceBuffer.As<typename Api::DeviceType>(), pivotBuffer.As<int>(), infoBuffer.As<int>());
    ASSERT_EQ(status, ACLSOLVER_STATUS_SUCCESS) << "getrf returned " << StatusName(status);
    session.Synchronize();

    const std::vector<T> factors = device::DownloadVector<T>(matrixBuffer, m * n);
    const std::vector<int> ipiv = device::DownloadVector<int>(pivotBuffer, pivotCount);
    const int info = device::DownloadVector<int>(infoBuffer, 1).front();

    EXPECT_TRUE(AllFinite(factors)) << "the device factors contain NaN or Inf";
    EXPECT_EQ(info, reference.info) << "device info differs from LAPACK info";
    std::string reason;
    const bool wellFormed = checks::LuFactorsAreWellFormed(factors, ipiv, m, n, &reason);
    EXPECT_TRUE(wellFormed) << reason;
    if (!wellFormed)
    {
        // 主元下标不合法时无法重构 P·A，残差没有意义。
        return;
    }
    // info > 0 表示分解已经完成，只是 U 的第 info 个对角元恰好为零（LAPACK 的语义），P·L·U = A 仍然成立，
    // 因此奇异用例同样检查残差。
    const checks::LuResidual<T> residual = checks::LuReconstructionResidual<T>(a, factors, ipiv, m, n);
    EXPECT_LT(residual.value, checks::kLuResidualThreshold) << "normalized LU residual";
}
}  // namespace solver_test

#endif  // TESTS_UTILS_GETRF_LAPACK_TEST_H
