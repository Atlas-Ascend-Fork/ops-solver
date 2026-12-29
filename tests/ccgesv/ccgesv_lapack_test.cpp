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
 * \file ccgesv_lapack_test.cpp
 * \brief CCgesv 与 LAPACK CGESV 的一致性测试：设备结果必须满足与 LAPACK 参考解相同的数学性质。
 *
 * 对每个用例，先在设备上运行 aclsolverDnCCgesv，再用 LAPACK 在主机上求解，然后检查：
 * - dinfo 与 LAPACK 的 info 相同；
 * - dB 不被修改；
 * - 方程组非奇异时：niter 不小于 1（空问题为 0），dA 不被修改；有右端项时，解不含 NaN 或 Inf，
 *   主元下标在合法范围内，归一化残差 ‖B − A·X‖∞ / (n · eps · ‖A‖∞ · ‖X‖∞) 低于阈值；
 * - 方程组奇异时：返回值为 ACLSOLVER_STATUS_IRS_OUT_OF_RANGE，niter 为 -3，dA 保持不变，方程组没有被求解，
 *   dX 不被写入，解和残差都不检查。
 * 设备与 LAPACK 的浮点舍入不同，因此不逐元素比较解，而是检查解满足的数学性质。
 */

#include <algorithm>
#include <complex>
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
#include "solver_test/solve_checks.h"

namespace
{
using Complex = std::complex<float>;

struct CcgesvCase
{
    const char* name;
    int n;
    int nrhs;
    solver_test::MatrixKind kind;
    int zeroColumn;  // 从 1 开始计数，只在 kZeroColumn 下生效
};

// 覆盖不同阶数和右端项个数、没有右端项的问题，以及零列位于不同位置的奇异方程组。
inline constexpr CcgesvCase kCcgesvCases[] = {
    {"n1_nrhs1", 1, 1, solver_test::MatrixKind::kRandom, 0},
    {"n16_nrhs1", 16, 1, solver_test::MatrixKind::kRandom, 0},
    {"n33_nrhs5", 33, 5, solver_test::MatrixKind::kRandom, 0},
    {"n64_nrhs8", 64, 8, solver_test::MatrixKind::kRandom, 0},
    {"n16_nrhs0", 16, 0, solver_test::MatrixKind::kRandom, 0},
    {"singular_zero_column_1_of_9", 9, 2, solver_test::MatrixKind::kZeroColumn, 1},
    {"singular_zero_column_5_of_16", 16, 3, solver_test::MatrixKind::kZeroColumn, 5},
    {"empty_0x0", 0, 0, solver_test::MatrixKind::kRandom, 0},
};

// 整个测试套件共用一个设备环境，由 gtest 在套件开始和结束时创建、销毁。
class CcgesvLapack : public ::testing::TestWithParam<CcgesvCase>
{
   public:
    static void SetUpTestSuite()
    {
        session_ = std::make_unique<solver_test::device::Session>(solver_test::device::DeviceIdFromEnvironment());
    }

    static void TearDownTestSuite() { session_.reset(); }

    static solver_test::device::Session& Session() { return *session_; }

   private:
    static std::unique_ptr<solver_test::device::Session> session_;
};

std::unique_ptr<solver_test::device::Session> CcgesvLapack::session_;

// 测试名形如 Cases/CcgesvLapack.MatchesLapackReference/n16_nrhs1。
std::string CcgesvCaseName(const ::testing::TestParamInfo<CcgesvCase>& info) { return info.param.name; }

// 一次设备调用的输入和输出，leading dimension 都取 max(1, n)。
struct DeviceRun
{
    std::vector<Complex> a;
    std::vector<Complex> b;
    std::vector<Complex> matrixAfter;
    std::vector<Complex> rhsAfter;
    std::vector<Complex> solution;
    std::vector<int> pivots;
    int info = 0;
    int niter = -999;
    int status = ACLSOLVER_STATUS_UNKNOWN;
    bool completed = false;  // 两个接口都返回 SUCCESS 时为 true
};

// 在设备上求解一个用例并读回全部输出。接口没有返回 SUCCESS 时没有可读的输出，completed 保持 false。
void RunOnDevice(const CcgesvCase& testCase, DeviceRun& run)
{
    using solver_test::device::Buffer;
    const std::size_t n = static_cast<std::size_t>(testCase.n);
    const std::size_t nrhs = static_cast<std::size_t>(testCase.nrhs);
    const int ld = static_cast<int>(std::max<std::size_t>(n, 1));
    run.a = solver_test::GenerateMatrix<Complex>(testCase.kind, n, n, 20261225U + n * 131U, testCase.zeroColumn);
    run.b = solver_test::GenerateMatrix<Complex>(solver_test::MatrixKind::kRandom, n, nrhs, 20261226U + n * 17U + nrhs);

    Buffer matrixBuffer(run.a.size() * sizeof(Complex));
    Buffer rhsBuffer(run.b.size() * sizeof(Complex));
    Buffer solutionBuffer(n * nrhs * sizeof(Complex));
    Buffer pivotBuffer(n * sizeof(int));
    Buffer infoBuffer(sizeof(int));
    solver_test::device::UploadVector(matrixBuffer, run.a);
    solver_test::device::UploadVector(rhsBuffer, run.b);
    // 解和主元的缓冲区先清零：设备没有写入时读到的是 0，不是未初始化的内存。
    solver_test::device::UploadVector(solutionBuffer, std::vector<Complex>(n * nrhs));
    solver_test::device::UploadVector(pivotBuffer, std::vector<int>(n));
    run.info = 0;
    infoBuffer.Upload(&run.info, sizeof(run.info));

    // 查询工作区时设备指针被忽略，可以传空指针；leading dimension 必须与实际调用的一致。
    std::size_t workspaceBytes = 0;
    int status = aclsolverDnCCgesv_bufferSize(CcgesvLapack::Session().Handle(), testCase.n, testCase.nrhs, nullptr, ld,
                                              nullptr, nullptr, ld, nullptr, ld, nullptr, &workspaceBytes);
    ASSERT_EQ(status, ACLSOLVER_STATUS_SUCCESS) << "aclsolverDnCCgesv_bufferSize returned " << status;
    Buffer workspaceBuffer(workspaceBytes);

    status = aclsolverDnCCgesv(CcgesvLapack::Session().Handle(), testCase.n, testCase.nrhs,
                               matrixBuffer.As<aclsolverFloatComplex>(), ld, pivotBuffer.As<int>(),
                               rhsBuffer.As<aclsolverFloatComplex>(), ld, solutionBuffer.As<aclsolverFloatComplex>(),
                               ld, workspaceBuffer.As<void>(), workspaceBytes, &run.niter, infoBuffer.As<int>());
    // 失败时返回的状态码由用例判断：方程组奇异时它不是 SUCCESS。
    run.status = status;
    CcgesvLapack::Session().Synchronize();

    run.solution = solver_test::device::DownloadVector<Complex>(solutionBuffer, n * nrhs);
    run.matrixAfter = solver_test::device::DownloadVector<Complex>(matrixBuffer, n * n);
    run.rhsAfter = solver_test::device::DownloadVector<Complex>(rhsBuffer, n * nrhs);
    run.pivots = solver_test::device::DownloadVector<int>(pivotBuffer, n);
    run.info = solver_test::device::DownloadVector<int>(infoBuffer, 1).front();
    run.completed = true;
}

// 方程组奇异时的检查：不解方程组，dA 不变，dX 不被写入。
void CheckSingularSystem(const DeviceRun& run)
{
    EXPECT_EQ(run.niter, -3) << "niter of a singular system";
    EXPECT_EQ(run.matrixAfter, run.a) << "dA was modified for a singular system";
    // dX was cleared to zero before the call: a singular system must leave it untouched.
    EXPECT_TRUE(std::all_of(run.solution.begin(), run.solution.end(),
                            [](Complex value) { return value == Complex{0.0f, 0.0f}; }))
        << "dX was written for a singular system";
}

// 方程组非奇异时的检查：dA 不被修改；空问题和没有右端项的问题此外只检查 niter，其余情况还检查解、主元和残差。
void CheckSolvedSystem(const CcgesvCase& testCase, const DeviceRun& run)
{
    const std::size_t n = static_cast<std::size_t>(testCase.n);
    const std::size_t nrhs = static_cast<std::size_t>(testCase.nrhs);
    EXPECT_EQ(run.matrixAfter, run.a) << "dA was modified although the refinement converged";
    if (n == 0)
    {
        EXPECT_EQ(run.niter, 0) << "niter of an empty problem";
        return;
    }
    if (nrhs == 0)
    {
        // 没有右端项时接口不访问矩阵，不写主元，也没有解可以检查。
        EXPECT_EQ(run.niter, 0) << "niter of a problem without right-hand sides";
        return;
    }
    EXPECT_GE(run.niter, 1) << "niter of a solved system";
    EXPECT_TRUE(solver_test::AllFinite(run.solution)) << "the device solution contains NaN or Inf";
    std::string reason;
    const bool wellFormed = solver_test::checks::PivotsAreWellFormed(run.pivots, n, &reason);
    EXPECT_TRUE(wellFormed) << reason;
    if (!wellFormed || !solver_test::AllFinite(run.solution))
    {
        // 主元下标不合法或解非有限时残差没有意义。
        return;
    }
    const solver_test::checks::SolveResidual<Complex> residual =
        solver_test::checks::SolveReconstructionResidual<Complex>(run.a, n, run.b, n, run.solution, n, n, nrhs);
    EXPECT_LT(residual.value, solver_test::checks::kSolveResidualThreshold) << "normalized solve residual";
}

void RunCcgesvLapackCase(const CcgesvCase& testCase)
{
    DeviceRun run;
    RunOnDevice(testCase, run);
    if (!run.completed)
    {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(testCase.n);
    const std::size_t nrhs = static_cast<std::size_t>(testCase.nrhs);
    const solver_test::reference::SolveReference<Complex> reference =
        solver_test::reference::Gesv(run.a, n, run.b, nrhs);
    EXPECT_EQ(run.rhsAfter, run.b) << "dB was modified";
    EXPECT_EQ(run.info, reference.info) << "device dinfo differs from the LAPACK info";
    if (reference.info > 0)
    {
        EXPECT_EQ(run.status, ACLSOLVER_STATUS_IRS_OUT_OF_RANGE) << "status of a singular system";
        CheckSingularSystem(run);
        return;
    }
    EXPECT_EQ(run.status, ACLSOLVER_STATUS_SUCCESS) << "aclsolverDnCCgesv returned " << run.status;
    CheckSolvedSystem(testCase, run);
}
}  // namespace

TEST_P(CcgesvLapack, MatchesLapackReference) { RunCcgesvLapackCase(GetParam()); }

INSTANTIATE_TEST_SUITE_P(Cases, CcgesvLapack, ::testing::ValuesIn(kCcgesvCases), CcgesvCaseName);

// 两个入口都不得接受空句柄。
TEST(CcgesvLapackArguments, EntryPointsRejectNullHandle)
{
    int niter = 0;
    std::size_t workspaceBytes = 0;
    EXPECT_NE(
        aclsolverDnCCgesv(nullptr, 4, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr, 0, &niter, nullptr),
        ACLSOLVER_STATUS_SUCCESS);
    EXPECT_NE(aclsolverDnCCgesv_bufferSize(nullptr, 4, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr,
                                           &workspaceBytes),
              ACLSOLVER_STATUS_SUCCESS);
}
