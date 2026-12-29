/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
 * an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations under the License.
 */

#ifndef TESTS_COMMON_GESVDJ_SINGLE_TEST_H
#define TESTS_COMMON_GESVDJ_SINGLE_TEST_H
#include "gesvdj_lapack_test.h"

namespace solver_test::gesvdj_test
{
template <typename T>
void CheckSingleSpectrum(const std::vector<T>& aOriginalPadded, int lda, std::size_t rows, std::size_t cols,
                         const std::vector<float>& sDevice, reference::SvdJob job, bool checkSorted, const char* label,
                         double& relativeDiff)
{
    const auto k = std::min(rows, cols);
    ASSERT_GE(sDevice.size(), k);
    for (std::size_t i = 0; i < k; ++i)
    {
        ASSERT_TRUE(std::isfinite(sDevice[i]) && sDevice[i] >= 0.0F) << label << ": bad S[" << i << "]=" << sDevice[i];
    }

    // 提取紧凑原矩阵供 LAPACK 参考使用。
    std::vector<T> compactA(rows * cols, T{});
    for (std::size_t c = 0; c < cols; ++c)
    {
        for (std::size_t r = 0; r < rows; ++r)
        {
            compactA[r + rows * c] = aOriginalPadded[r + static_cast<std::size_t>(lda) * c];
        }
    }
    const reference::SvdReference<T> ref = reference::Gesvd<T>(compactA, rows, cols, job);
    ASSERT_EQ(ref.info, 0) << label << ": LAPACK reference failed to converge";
    ASSERT_TRUE(AllFinite(ref.s)) << label << ": non-finite LAPACK singular values";
    ASSERT_EQ(ref.s.size(), k);

    double maxSigmaDiff = 0.0;
    for (std::size_t i = 0; i < k; ++i)
    {
        ASSERT_TRUE(std::isfinite(sDevice[i]));
        maxSigmaDiff = std::max(maxSigmaDiff, static_cast<double>(std::abs(sDevice[i] - ref.s[i])));
    }
    // A zero reference spectrum requires exact zeros.
    const double sigmaTol = 2.0 * checks::kSvdRelativeTolerance * static_cast<double>(ref.s[0]);
    EXPECT_LE(maxSigmaDiff, sigmaTol) << label << ": singular values differ from LAPACK, max diff=" << maxSigmaDiff;
    if (checkSorted)
    {
        EXPECT_TRUE(checks::IsDescendingSingularValues(sDevice)) << label << ": S is not descending";
    }
    relativeDiff = ref.s[0] > 0 ? maxSigmaDiff / ref.s[0] : maxSigmaDiff;
}

// 对单个矩阵的设备结果（列主序 + 各自前导维）做通用数值与结构检查。
// checkVectors=false 时只检查 S 与 LAPACK 一致；true 时额外检查 U/V 酉性、重构与 padding。
template <typename T>
void CheckSingleResult(const std::vector<T>& aOriginalPadded, int lda, int m, int n, const std::vector<float>& sDevice,
                       const std::vector<T>& uDevice, int ldu, int uCols, const std::vector<T>& vDevice, int ldv,
                       int vCols, bool vectors, bool checkSorted, int infoValue, const char* label)
{
    const std::size_t rows = static_cast<std::size_t>(m);
    const std::size_t cols = static_cast<std::size_t>(n);
    const std::size_t k = std::min(rows, cols);

    ASSERT_EQ(infoValue, 0) << label << ": info expected 0 on converged case";
    const auto job =
        !vectors ? reference::SvdJob::kNoVectors
                 : (uCols == static_cast<int>(k) && vCols == static_cast<int>(k) ? reference::SvdJob::kEconomyVectors
                                                                                 : reference::SvdJob::kFullVectors);
    double relativeDiff = 0;
    ASSERT_NO_FATAL_FAILURE(
        CheckSingleSpectrum(aOriginalPadded, lda, rows, cols, sDevice, job, checkSorted, label, relativeDiff));
    if (!vectors)
    {
        return;
    }

    const double uDefect =
        checks::UnitarityDefect(uDevice, static_cast<std::size_t>(ldu), rows, static_cast<std::size_t>(uCols));
    const double vDefect =
        checks::UnitarityDefect(vDevice, static_cast<std::size_t>(ldv), cols, static_cast<std::size_t>(vCols));
    EXPECT_LE(uDefect, checks::kSvdRelativeTolerance) << label << ": U unitarity defect " << uDefect;
    EXPECT_LE(vDefect, checks::kSvdRelativeTolerance) << label << ": V unitarity defect " << vDefect;
    // 提取 S 前 k 个奇异值（sDevice 本身即该矩阵的连续 S）。
    const double recon = checks::ReconstructionRelativeError(aOriginalPadded, static_cast<std::size_t>(lda), rows, cols,
                                                             uDevice, static_cast<std::size_t>(ldu), sDevice, vDevice,
                                                             static_cast<std::size_t>(ldv));
    if (std::max(m, n) >= 32)
    {
        std::printf("[accuracy] %s sigma=%.8e recon=%.8e U=%.8e V=%.8e\n", label, relativeDiff, recon, uDefect,
                    vDefect);
    }
    EXPECT_LE(recon, checks::kSvdRelativeTolerance) << label << ": A != U*S*V^H, relative error " << recon;
}

// 检查原矩阵 A 的 padding（[m, lda) 行）是否保持输入哨兵。
template <typename T>
void CheckPaddingA(const std::vector<T>& downloadedA, const std::vector<T>& hostA, int lda, int m, int n,
                   const char* label)
{
    for (int col = 0; col < n; ++col)
    {
        for (int row = m; row < lda; ++row)
        {
            const std::size_t idx =
                static_cast<std::size_t>(row) + static_cast<std::size_t>(lda) * static_cast<std::size_t>(col);
            EXPECT_TRUE(IsSentinel<T>(downloadedA[idx]) && downloadedA[idx] == hostA[idx])
                << label << ": A padding overwritten at (" << row << "," << col << ")";
        }
    }
}

template <typename T>
void CheckSpecialSpectrum(const SingleCase& c, const std::vector<T>& compact, const std::vector<float>& sDevice,
                          const std::vector<T>& outU, int ldu, const std::vector<T>& outV, int ldv)
{
    const auto rows = static_cast<std::size_t>(c.m);
    const auto k = sDevice.size();
    if (c.kind == InputKind::kExtremePair || c.kind == InputKind::kExtremePairReversed)
    {
        // Scale each assertion independently. The determinant fixes the small
        // singular value even when the FP32 rotation angle cannot be stored.
        EXPECT_NEAR(sDevice[0] / 1e30F, 1.0F, 1e-5F);
        EXPECT_NEAR(sDevice[1] / 1e-20F, 1.0F, 1e-5F);
    }
    if (c.kind == InputKind::kConditioned)
    {
        for (std::size_t i = 0; i < k; ++i)
        {
            const double expected = std::pow(10.0, -static_cast<double>(i));
            EXPECT_NEAR(sDevice[i], expected, 1e-5 * expected);
        }
    }
    if (c.kind == InputKind::kMixedScale || c.kind == InputKind::kNegativeSmall)
    {
        // Check each diagonal entry in its own units, including the sign in U S V^H.
        for (std::size_t i = 0; i < k; ++i)
        {
            const std::complex<double> expected = compact[i + rows * i];
            const double tolerance = 1e-5 * std::abs(expected);
            EXPECT_NEAR(sDevice[i], std::abs(expected), tolerance);
            std::complex<double> reconstructed{};
            for (std::size_t j = 0; j < k; ++j)
            {
                const std::complex<double> u = outU[i + ldu * j];
                const std::complex<double> v = outV[i + ldv * j];
                reconstructed += u * static_cast<double>(sDevice[j]) * std::conj(v);
            }
            EXPECT_LE(std::abs(reconstructed - expected), tolerance);
        }
    }
}

template <typename T>
void ExecuteSingle(device::Session& session, const SingleCase& c, CaseBuffers& buffers, int maxSweepsOverride)
{
    using Api = GesvdjApi<T>;
    auto& [bufA, bufS, bufU, bufV, bufInfo] = buffers;
    const int lda = std::max(1, c.m) + c.padA;
    const int ldu = std::max(1, c.m) + c.padU;
    const int ldv = std::max(1, c.n) + c.padV;
    InfoGuard params;
    ASSERT_NE(params.Get(), nullptr);

    int lwork = -1;
    ASSERT_EQ(Api::BufferSize(session.Handle(), c.jobz, c.econ, c.m, c.n, AsDeviceConst<T>(bufA.Get()), lda,
                              static_cast<const float*>(bufS.Get()), AsDeviceConst<T>(bufU.Get()), ldu,
                              AsDeviceConst<T>(bufV.Get()), ldv, &lwork, params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(lwork, 0);
    device::Buffer bufWork(static_cast<std::size_t>(lwork) * sizeof(T));

    if (maxSweepsOverride > 0)
    {
        ASSERT_EQ(aclsolverDnXgesvdjSetMaxSweeps(params.Get(), maxSweepsOverride), ACLSOLVER_STATUS_SUCCESS);
    }

    const auto start = std::chrono::steady_clock::now();
    const aclsolverStatus_t status =
        Api::Execute(session.Handle(), c.jobz, c.econ, c.m, c.n, AsDevice<T>(bufA.Get()), lda,
                     static_cast<float*>(bufS.Get()), AsDevice<T>(bufU.Get()), ldu, AsDevice<T>(bufV.Get()), ldv,
                     AsDevice<T>(bufWork.Get()), lwork, static_cast<int*>(bufInfo.Get()), params.Get());
    ASSERT_EQ(status, ACLSOLVER_STATUS_SUCCESS);
    session.Synchronize();
    if (std::max(c.m, c.n) >= 32)
    {
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::printf("[latency] %s %.3f ms\n", c.name, std::chrono::duration<double, std::milli>(elapsed).count());
    }
}

// 执行一个单矩阵用例（maxSweeps <= 0 表示使用 params 默认 100；>0 时显式 SetMaxSweeps）。
template <typename T>
void RunSingleCase(device::Session& session, const SingleCase& c, int maxSweepsOverride = -1)
{
    using Api = GesvdjApi<T>;
    using DeviceT = typename Api::DeviceT;
    static_assert(sizeof(T) == sizeof(DeviceT), "host and device element sizes must match");

    const std::size_t rows = static_cast<std::size_t>(c.m);
    const std::size_t cols = static_cast<std::size_t>(c.n);
    const std::size_t k = std::min(rows, cols);
    const int lda = std::max(1, c.m) + c.padA;
    const int ldu = std::max(1, c.m) + c.padU;
    const int ldv = std::max(1, c.n) + c.padV;
    const bool vectors = c.jobz == ACLSOLVER_EIG_MODE_VECTOR;
    const int uCols = vectors ? (c.econ != 0 ? static_cast<int>(k) : c.m) : 0;
    const int vCols = vectors ? (c.econ != 0 ? static_cast<int>(k) : c.n) : 0;

    const std::vector<T> compact = MakeInput<T>(c.kind, rows, cols, 20261225U + rows * 131U + cols);
    std::vector<T> hostA(static_cast<std::size_t>(lda) * cols, Sentinel<T>());
    for (std::size_t col = 0; col < cols; ++col)
    {
        for (std::size_t row = 0; row < rows; ++row)
        {
            hostA[row + static_cast<std::size_t>(lda) * col] = compact[row + rows * col];
        }
    }
    // Keep a guard column for large economy outputs without allocating a square matrix.
    const int allocatedU = c.m > 512 && vectors && c.econ ? uCols + 1 : std::max(1, c.m);
    const int allocatedV = c.n > 512 && vectors && c.econ ? vCols + 1 : std::max(1, c.n);
    std::vector<T> hostU(static_cast<std::size_t>(ldu) * allocatedU, Sentinel<T>());
    std::vector<T> hostV(static_cast<std::size_t>(ldv) * allocatedV, Sentinel<T>());

    CaseBuffers buffers(hostA, hostU, hostV, k, 1);
    ASSERT_NO_FATAL_FAILURE(ExecuteSingle<T>(session, c, buffers, maxSweepsOverride));
    auto& [bufA, bufS, bufU, bufV, bufInfo] = buffers;
    const int info = device::DownloadVector<int>(bufInfo, 1).at(0);
    const std::vector<float> sDevice = device::DownloadVector<float>(bufS, k);
    const std::vector<T> outA = device::DownloadVector<T>(bufA, hostA.size());
    const std::vector<T> outU = device::DownloadVector<T>(bufU, hostU.size());
    const std::vector<T> outV = device::DownloadVector<T>(bufV, hostV.size());

    CheckSingleResult<T>(hostA, lda, c.m, c.n, sDevice, outU, ldu, std::max(uCols, 1), outV, ldv, std::max(vCols, 1),
                         vectors, true, info, c.name);

    CheckSpecialSpectrum(c, compact, sDevice, outU, ldu, outV, ldv);
    CheckOutputPadding(outU, ldu, c.m, uCols, c.name);
    CheckOutputPadding(outV, ldv, c.n, vCols, c.name);
    CheckPaddingA(outA, hostA, lda, c.m, c.n, c.name);
}

// 参数化单矩阵测试套件基类。
template <typename T>
class GesvdjSingleLapackTest : public ::testing::TestWithParam<SingleCase>
{
   public:
    static void SetUpTestSuite() { session_ = std::make_unique<device::Session>(device::DeviceIdFromEnvironment()); }
    static void TearDownTestSuite() { session_.reset(); }
    static device::Session& Session() { return *session_; }

   private:
    static std::unique_ptr<device::Session> session_;
};

template <typename T>
std::unique_ptr<device::Session> GesvdjSingleLapackTest<T>::session_;

inline std::string SingleCaseName(const ::testing::TestParamInfo<SingleCase>& info) { return info.param.name; }

inline const SingleCase kSingleCases[] = {
    {"subnormal_rank_one", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kSubnormalRankOne},
    {"subnormal_min", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kMinSubnormal},
    {"subnormal_2x2", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kSubnormal},
    {"subnormal_7x7", 7, 7, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kSubnormal},
    {"subnormal_8x8", 8, 8, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kSubnormal},
    {"subnormal_9x9", 9, 9, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kSubnormal},
    {"subnormal_8x8_random", 8, 8, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kTinyRandom},
    {"subnormal_512x16_random", 512, 16, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kTinyRandom},
    {"subnormal_128x128", 128, 128, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kSubnormal},
    {"grid_odd_wide", 129, 137, ACLSOLVER_EIG_MODE_VECTOR, 1, 3, 2, 1, InputKind::kRandom},
    {"grid_values", 133, 128, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 1, 0, 0, InputKind::kRandom},
    {"tall_values", 1024, 32, ACLSOLVER_EIG_MODE_NOVECTOR, 1, 2, 0, 0, InputKind::kRandom},
    {"tall_deficient", 512, 16, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 1, 2, InputKind::kRankDeficient},
    {"tall_wide_padded", 16, 1024, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kRandom},
    {"parallel_9x9", 9, 9, ACLSOLVER_EIG_MODE_VECTOR, 0, 1, 2, 3, InputKind::kRandom},
    {"parallel_17x33", 17, 33, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 0, 2, InputKind::kRandom},
    {"parallel_39x33", 39, 33, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 1, 2, InputKind::kRandom},
    {"parallel_values_33x34", 33, 34, ACLSOLVER_EIG_MODE_NOVECTOR, 1, 1, 0, 0, InputKind::kRandom},
    {"parallel_rank_deficient", 18, 9, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 1, 1, InputKind::kRankDeficient},
    {"parallel_zero", 9, 11, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 1, 1, InputKind::kZero},
    {"hilbert", 6, 6, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kHilbert},
    {"repeated", 6, 6, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kRepeated},
    {"clustered", 6, 6, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kClustered},
    {"duplicate", 4, 2, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kDuplicate},
    {"condition_1e3", 4, 4, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kConditioned},
    {"condition_1e7", 8, 8, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kConditioned},
    {"large_256x256", 256, 256, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kRandom},
    {"large_512x64", 512, 64, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, InputKind::kRandom},
    {"large_64x512", 64, 512, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, InputKind::kRandom},
    {"large_2048x32", 2048, 32, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, InputKind::kRandom},
    {"large_32x2048", 32, 2048, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, InputKind::kRandom},
    {"large_4096x16", 4096, 16, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, InputKind::kRandom},
    {"large_16x4096", 16, 4096, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, InputKind::kRandom},
    {"large_64x64", 64, 64, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kRandom},
    {"large_128x128", 128, 128, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kRandom},
    {"large_256x64", 256, 64, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 2, 1, InputKind::kRandom},
    {"large_64x256", 64, 256, ACLSOLVER_EIG_MODE_VECTOR, 1, 2, 1, 2, InputKind::kRandom},
    {"large_1024x32", 1024, 32, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, InputKind::kRandom},
    {"extreme_pair", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kExtremePair},
    {"extreme_pair_reversed", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kExtremePairReversed},
    {"mixed_scale", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kMixedScale},
    {"negative_small", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kNegativeSmall},
    {"correlated_columns", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kCorrelated},
    {"small_scale", 2, 2, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 0, 0, 0, InputKind::kSmall},
    {"large_scale", 2, 2, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 0, 0, 0, InputKind::kLarge},
    {"tiny_scalar", 1, 1, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 0, 0, 0, InputKind::kTinyScalar},
    {"large_scalar", 1, 1, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 0, 0, 0, InputKind::kLargeScalar},
    {"tall_6x3_full_jobv_econ0_pad", 6, 3, ACLSOLVER_EIG_MODE_VECTOR, 0, 2, 1, 3, InputKind::kRandom},
    {"tall_6x3_full_jobv_econ1_pad", 6, 3, ACLSOLVER_EIG_MODE_VECTOR, 1, 2, 1, 3, InputKind::kRandom},
    {"tall_6x3_full_jobn_econ0", 6, 3, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 0, 0, 0, InputKind::kRandom},
    {"tall_6x3_full_jobn_econ1", 6, 3, ACLSOLVER_EIG_MODE_NOVECTOR, 1, 1, 1, 1, InputKind::kRandom},
    {"wide_3x6_full_jobv_econ0_pad", 3, 6, ACLSOLVER_EIG_MODE_VECTOR, 0, 1, 3, 2, InputKind::kRandom},
    {"wide_3x6_full_jobv_econ1_pad", 3, 6, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 3, 2, InputKind::kRandom},
    {"wide_3x6_full_jobn_econ0", 3, 6, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 2, 0, 2, InputKind::kRandom},
    {"wide_3x6_full_jobn_econ1", 3, 6, ACLSOLVER_EIG_MODE_NOVECTOR, 1, 0, 2, 0, InputKind::kRandom},
    {"square_4x4_full_jobv_econ0_pad", 4, 4, ACLSOLVER_EIG_MODE_VECTOR, 0, 2, 2, 2, InputKind::kRandom},
    {"square_4x4_full_jobv_econ1_pad", 4, 4, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 3, 1, InputKind::kRandom},
    {"square_4x4_full_jobn", 4, 4, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 0, 0, 0, InputKind::kRandom},
    {"square_8x8_jobv_econ0_pad", 8, 8, ACLSOLVER_EIG_MODE_VECTOR, 0, 1, 2, 1, InputKind::kRandom},
    {"tall_7x4_jobv_econ0_nopad", 7, 4, ACLSOLVER_EIG_MODE_VECTOR, 0, 0, 0, 0, InputKind::kRandom},
    {"wide_5x7_jobv_econ1_nopad", 5, 7, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, InputKind::kRandom},
    {"vector_1x1_jobv_full", 1, 1, ACLSOLVER_EIG_MODE_VECTOR, 0, 1, 1, 1, InputKind::kRandom},
    {"vector_1x5_jobv_econ", 1, 5, ACLSOLVER_EIG_MODE_VECTOR, 1, 1, 1, 2, InputKind::kRandom},
    {"vector_5x1_jobv_econ", 5, 1, ACLSOLVER_EIG_MODE_VECTOR, 1, 2, 2, 1, InputKind::kRandom},
    {"tall_5x3_rank_deficient_econ0", 5, 3, ACLSOLVER_EIG_MODE_VECTOR, 0, 1, 1, 1, InputKind::kRankDeficient},
    {"wide_3x5_rank_deficient_econ1", 3, 5, ACLSOLVER_EIG_MODE_VECTOR, 1, 2, 1, 1, InputKind::kRankDeficient},
    {"square_4x4_rank_deficient_jobn", 4, 4, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 1, 0, 0, InputKind::kRankDeficient},
    {"zero_5x3_jobv_econ0", 5, 3, ACLSOLVER_EIG_MODE_VECTOR, 0, 1, 2, 1, InputKind::kZero},
    {"zero_3x5_jobv_econ1", 3, 5, ACLSOLVER_EIG_MODE_VECTOR, 1, 2, 1, 2, InputKind::kZero},
    {"zero_4x4_jobn", 4, 4, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 0, 1, 1, InputKind::kZero},
};

}  // namespace solver_test::gesvdj_test
#endif  // TESTS_COMMON_GESVDJ_SINGLE_TEST_H
