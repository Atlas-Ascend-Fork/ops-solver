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

#ifndef TESTS_COMMON_GESVDJ_BATCHED_TEST_H
#define TESTS_COMMON_GESVDJ_BATCHED_TEST_H
#include "gesvdj_lapack_test.h"

namespace solver_test::gesvdj_test
{
template <typename T>
void CheckBatchedSpectrum(const BatchedCase& c, const std::vector<T>& aView, int lda, const std::vector<float>& sBatch,
                          const std::string& label, double& relativeDiff)
{
    const std::size_t m = static_cast<std::size_t>(c.m);
    const std::size_t n = static_cast<std::size_t>(c.n);
    const std::size_t k = std::min(m, n);
    for (float s : sBatch)
    {
        ASSERT_TRUE(std::isfinite(s) && s >= 0.0F) << label << ": invalid singular value " << s;
    }

    std::vector<T> aCompact(m * n, T{});
    for (std::size_t col = 0; col < n; ++col)
    {
        for (std::size_t row = 0; row < m; ++row)
        {
            aCompact[row + m * col] = aView[row + static_cast<std::size_t>(lda) * col];
        }
    }
    const auto ref = reference::Gesvd<T>(aCompact, m, n, reference::SvdJob::kFullVectors);
    ASSERT_EQ(ref.info, 0);
    ASSERT_TRUE(AllFinite(ref.s)) << label << ": non-finite LAPACK singular values";
    if (c.kind == InputKind::kUnsorted)
    {
        const std::vector<float> expected = c.sortEig ? std::vector<float>{3, 2, 1} : std::vector<float>{1, 3, 2};
        for (std::size_t i = 0; i < k; ++i)
        {
            EXPECT_NEAR(sBatch[i], expected[i], 1e-6F) << label;
        }
    }
    std::vector<float> sortedS = sBatch;
    if (c.sortEig != 0)
    {
        EXPECT_TRUE(checks::IsDescendingSingularValues(sBatch)) << label << ": sortEig!=0 not descending";
    }
    else
    {
        // sortEig==0 时保留 Jacobi 自然顺序（不强制有序），但奇异值多重集应与 LAPACK 一致。
        std::sort(sortedS.begin(), sortedS.end(), [](float x, float y) { return x > y; });
    }
    double maxDiff = 0.0;
    for (std::size_t i = 0; i < k; ++i)
    {
        ASSERT_TRUE(std::isfinite(sortedS[i]));
        maxDiff = std::max(maxDiff, static_cast<double>(std::abs(sortedS[i] - ref.s[i])));
    }
    EXPECT_LE(maxDiff, 2.0 * checks::kSvdRelativeTolerance * static_cast<double>(ref.s[0]))
        << label << ": singular value multiset differs from LAPACK";
    relativeDiff = ref.s[0] > 0 ? maxDiff / ref.s[0] : maxDiff;
}

template <typename T>
void CheckBatchedVectors(const BatchedCase& c, const std::vector<T>& aView, int lda, const std::vector<float>& sBatch,
                         const std::vector<T>& uView, int ldu, const std::vector<T>& vView, int ldv,
                         const std::string& label, double relativeDiff)
{
    const std::size_t m = static_cast<std::size_t>(c.m);
    const std::size_t n = static_cast<std::size_t>(c.n);
    const double uDefect = checks::UnitarityDefect(uView, static_cast<std::size_t>(ldu), m, m);
    const double vDefect = checks::UnitarityDefect(vView, static_cast<std::size_t>(ldv), n, n);
    EXPECT_LE(uDefect, checks::kSvdRelativeTolerance) << label << ": full U unitarity defect " << uDefect;
    EXPECT_LE(vDefect, checks::kSvdRelativeTolerance) << label << ": full V unitarity defect " << vDefect;

    // 构造本批紧凑 S，检查 A = U_k S V_k^H（对 sortEig=0 同样成立，因为 S 与 U/V 列一起置换）。
    const double recon = checks::ReconstructionRelativeError(aView, static_cast<std::size_t>(lda), m, n, uView,
                                                             static_cast<std::size_t>(ldu), sBatch, vView,
                                                             static_cast<std::size_t>(ldv));
    if (std::max(m, n) >= 32)
    {
        std::printf("[accuracy] %s sigma=%.8e recon=%.8e U=%.8e V=%.8e\n", label.c_str(), relativeDiff, recon, uDefect,
                    vDefect);
    }
    EXPECT_LE(recon, checks::kSvdRelativeTolerance) << label << ": batched reconstruction error " << recon;
}

template <typename T>
std::vector<T> BatchSlice(const std::vector<T>& values, std::size_t b, std::size_t stride)
{
    return std::vector<T>(values.begin() + b * stride, values.begin() + (b + 1) * stride);
}

// 检查连续 stride 的一批矩阵的 S、U/V（全尺寸）以及 padding。
template <typename T>
void CheckBatchedResult(const BatchedCase& c, const std::vector<T>& hostA, CaseBuffers& buffers)
{
    auto& [bufA, bufS, bufU, bufV, bufInfo] = buffers;
    const std::size_t m = static_cast<std::size_t>(c.m);
    const std::size_t n = static_cast<std::size_t>(c.n);
    const std::size_t k = std::min(m, n);
    const int lda = std::max(1, c.m) + c.padA;
    const int ldu = std::max(1, c.m) + c.padU;
    const int ldv = std::max(1, c.n) + c.padV;
    const bool vectors = c.jobz == ACLSOLVER_EIG_MODE_VECTOR;
    const std::size_t aBatchStride = static_cast<std::size_t>(lda) * n;
    const std::size_t uBatchStride = static_cast<std::size_t>(ldu) * m;
    const std::size_t vBatchStride = static_cast<std::size_t>(ldv) * n;

    const std::vector<int> infos = device::DownloadVector<int>(bufInfo, c.batch);
    const std::vector<float> sAll = device::DownloadVector<float>(bufS, k * static_cast<std::size_t>(c.batch));
    const std::vector<T> outA = device::DownloadVector<T>(bufA, hostA.size());
    const auto outU = device::DownloadVector<T>(bufU, uBatchStride * c.batch);
    const auto outV = device::DownloadVector<T>(bufV, vBatchStride * c.batch);
    for (int b = 0; b < c.batch; ++b)
    {
        const std::string label = MatrixScope(c.name, static_cast<std::size_t>(b));
        ASSERT_EQ(infos[b], 0) << label;
        const auto sBatch = BatchSlice(sAll, b, k);
        const auto aView = BatchSlice(hostA, b, aBatchStride);
        const auto uView = BatchSlice(outU, b, uBatchStride);
        const auto vView = BatchSlice(outV, b, vBatchStride);
        double relativeDiff = 0;
        ASSERT_NO_FATAL_FAILURE(CheckBatchedSpectrum(c, aView, lda, sBatch, label, relativeDiff));
        if (vectors)
        {
            CheckBatchedVectors(c, aView, lda, sBatch, uView, ldu, vView, ldv, label, relativeDiff);
        }
        CheckOutputPadding(BatchSlice(outA, b, aBatchStride), lda, c.m, c.n, c.name);
        CheckOutputPadding(uView, ldu, c.m, vectors ? c.m : 0, c.name);
        CheckOutputPadding(vView, ldv, c.n, vectors ? c.n : 0, c.name);
    }
}

template <typename T>
std::vector<T> MakeBatchedInput(const BatchedCase& c, int lda)
{
    const std::size_t m = static_cast<std::size_t>(c.m);
    const std::size_t n = static_cast<std::size_t>(c.n);
    const std::size_t aBatchStride = static_cast<std::size_t>(lda) * n;
    std::vector<T> hostA(static_cast<std::size_t>(c.batch) * aBatchStride, Sentinel<T>());
    for (int b = 0; b < c.batch; ++b)
    {
        const std::vector<T> compact =
            MakeInput<T>(c.kind, m, n, 20261225U + static_cast<std::uint64_t>(b * 977 + c.m * 31 + c.n));
        for (std::size_t col = 0; col < n; ++col)
        {
            for (std::size_t row = 0; row < m; ++row)
            {
                hostA[static_cast<std::size_t>(b) * aBatchStride + row + static_cast<std::size_t>(lda) * col] =
                    compact[row + m * col];
            }
        }
    }
    return hostA;
}

template <typename T>
void ExecuteBatched(device::Session& session, const BatchedCase& c, CaseBuffers& buffers, int maxSweepsOverride)
{
    using Api = GesvdjApi<T>;
    auto& [bufA, bufS, bufU, bufV, bufInfo] = buffers;
    const int lda = std::max(1, c.m) + c.padA;
    const int ldu = std::max(1, c.m) + c.padU;
    const int ldv = std::max(1, c.n) + c.padV;
    InfoGuard params;
    ASSERT_NE(params.Get(), nullptr);
    ASSERT_EQ(aclsolverDnXgesvdjSetSortEig(params.Get(), c.sortEig), ACLSOLVER_STATUS_SUCCESS);
    if (maxSweepsOverride >= 0)
    {
        ASSERT_EQ(aclsolverDnXgesvdjSetMaxSweeps(params.Get(), maxSweepsOverride), ACLSOLVER_STATUS_SUCCESS);
    }

    int lwork = -1;
    // 查询时 A/S/U/V 全部传 nullptr，按契约合法。
    ASSERT_EQ(Api::BatchedBufferSize(session.Handle(), c.jobz, c.m, c.n, nullptr, lda, nullptr, nullptr, ldu, nullptr,
                                     ldv, &lwork, params.Get(), c.batch),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(lwork, 0);
    device::Buffer bufWork(static_cast<std::size_t>(lwork) * sizeof(T));

    const auto start = std::chrono::steady_clock::now();
    const aclsolverStatus_t status =
        Api::BatchedExecute(session.Handle(), c.jobz, c.m, c.n, AsDevice<T>(bufA.Get()), lda,
                            static_cast<float*>(bufS.Get()), AsDevice<T>(bufU.Get()), ldu, AsDevice<T>(bufV.Get()), ldv,
                            AsDevice<T>(bufWork.Get()), lwork, static_cast<int*>(bufInfo.Get()), params.Get(), c.batch);
    ASSERT_EQ(status, ACLSOLVER_STATUS_SUCCESS);
    // batched 接口本身不同步 stream，由调用方显式同步后再读取结果。
    session.Synchronize();
    if (std::max(c.m, c.n) >= 32)
    {
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::printf("[latency] %s %.3f ms\n", c.name, std::chrono::duration<double, std::milli>(elapsed).count());
    }

    // batched 之后查询 residual/sweeps 返回 NOT_SUPPORTED。
    double residual = -777.0;
    int sweeps = -777;
    EXPECT_EQ(aclsolverDnXgesvdjGetResidual(session.Handle(), params.Get(), &residual), ACLSOLVER_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(aclsolverDnXgesvdjGetSweeps(session.Handle(), params.Get(), &sweeps), ACLSOLVER_STATUS_NOT_SUPPORTED);
}

template <typename T>
void RunBatchedCase(device::Session& session, const BatchedCase& c, int maxSweepsOverride = -1)
{
    using Api = GesvdjApi<T>;
    using DeviceT = typename Api::DeviceT;
    static_assert(sizeof(T) == sizeof(DeviceT), "host and device element sizes must match");

    const std::size_t m = static_cast<std::size_t>(c.m);
    const std::size_t n = static_cast<std::size_t>(c.n);
    const std::size_t k = std::min(m, n);
    const int lda = std::max(1, c.m) + c.padA;
    const int ldu = std::max(1, c.m) + c.padU;
    const int ldv = std::max(1, c.n) + c.padV;
    const std::size_t uBatchStride = static_cast<std::size_t>(ldu) * m;
    const std::size_t vBatchStride = static_cast<std::size_t>(ldv) * n;

    const auto hostA = MakeBatchedInput<T>(c, lda);
    std::vector<T> hostU(static_cast<std::size_t>(c.batch) * uBatchStride, Sentinel<T>());
    std::vector<T> hostV(static_cast<std::size_t>(c.batch) * vBatchStride, Sentinel<T>());

    CaseBuffers buffers(hostA, hostU, hostV, k * c.batch, c.batch);
    ASSERT_NO_FATAL_FAILURE(ExecuteBatched<T>(session, c, buffers, maxSweepsOverride));
    CheckBatchedResult(c, hostA, buffers);
}

template <typename T>
class GesvdjBatchedLapackTest : public ::testing::TestWithParam<BatchedCase>
{
   public:
    static void SetUpTestSuite() { session_ = std::make_unique<device::Session>(device::DeviceIdFromEnvironment()); }
    static void TearDownTestSuite() { session_.reset(); }
    static device::Session& Session() { return *session_; }

   private:
    static std::unique_ptr<device::Session> session_;
};

template <typename T>
std::unique_ptr<device::Session> GesvdjBatchedLapackTest<T>::session_;

inline std::string BatchedCaseName(const ::testing::TestParamInfo<BatchedCase>& info) { return info.param.name; }

inline const BatchedCase kBatchedCases[] = {
    {"subnormal_rank_one", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 3, 1, 2, 1, 1, InputKind::kSubnormalRankOne},
    {"subnormal_min", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 3, 1, 2, 1, 1, InputKind::kMinSubnormal},
    {"subnormal_2x2", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 3, 1, 2, 1, 1, InputKind::kSubnormal},
    {"subnormal_7x7", 7, 7, ACLSOLVER_EIG_MODE_VECTOR, 3, 1, 2, 1, 1, InputKind::kSubnormal},
    {"subnormal_8x8", 8, 8, ACLSOLVER_EIG_MODE_VECTOR, 3, 1, 2, 1, 1, InputKind::kSubnormal},
    {"subnormal_9x9", 9, 9, ACLSOLVER_EIG_MODE_VECTOR, 3, 1, 2, 1, 1, InputKind::kSubnormal},
    {"subnormal_8x8_random", 8, 8, ACLSOLVER_EIG_MODE_VECTOR, 5, 1, 2, 1, 1, InputKind::kTinyRandom},
    {"subnormal_2x4", 2, 4, ACLSOLVER_EIG_MODE_VECTOR, 257, 1, 2, 1, 0, InputKind::kSubnormal},
    {"fused_values", 4, 4, ACLSOLVER_EIG_MODE_NOVECTOR, 256, 1, 0, 0, 1, InputKind::kRandom},
    {"fused_padded", 8, 4, ACLSOLVER_EIG_MODE_VECTOR, 513, 1, 2, 3, 1, InputKind::kRandom},
    {"fused_wide", 3, 7, ACLSOLVER_EIG_MODE_VECTOR, 257, 3, 1, 2, 0, InputKind::kRandom},
    {"fused_zeros", 4, 2, ACLSOLVER_EIG_MODE_VECTOR, 259, 1, 1, 1, 0, InputKind::kZero},
    {"fused_hole", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 257, 0, 0, 0, 0, InputKind::kLeadingZero},
    {"reuse_33_tall", 17, 9, ACLSOLVER_EIG_MODE_VECTOR, 33, 0, 0, 0, 1, InputKind::kRandom},
    {"reuse_65_wide", 9, 17, ACLSOLVER_EIG_MODE_VECTOR, 65, 2, 1, 3, 0, InputKind::kRandom},
    {"reuse_33_values", 31, 32, ACLSOLVER_EIG_MODE_NOVECTOR, 33, 1, 0, 0, 0, InputKind::kRandom},
    {"reuse_65_small", 5, 3, ACLSOLVER_EIG_MODE_VECTOR, 65, 0, 0, 0, 1, InputKind::kRandom},
    {"parallel_rank_deficient", 9, 18, ACLSOLVER_EIG_MODE_VECTOR, 4, 1, 1, 1, 1, InputKind::kRankDeficient},
    {"parallel_zero", 9, 11, ACLSOLVER_EIG_MODE_VECTOR, 5, 0, 1, 1, 0, InputKind::kZero},
    {"large_32x32_batch16", 32, 32, ACLSOLVER_EIG_MODE_VECTOR, 16, 0, 0, 0, 0, InputKind::kRandom},
    {"large_32x32_batch32", 32, 32, ACLSOLVER_EIG_MODE_VECTOR, 32, 0, 0, 0, 1, InputKind::kRandom},
    {"large_32x32_batch4", 32, 32, ACLSOLVER_EIG_MODE_VECTOR, 4, 1, 1, 1, 1, InputKind::kRandom},
    {"natural_order", 3, 3, ACLSOLVER_EIG_MODE_VECTOR, 2, 0, 0, 0, 0, InputKind::kUnsorted},
    {"descending_order", 3, 3, ACLSOLVER_EIG_MODE_VECTOR, 2, 0, 0, 0, 1, InputKind::kUnsorted},
    {"leading_zero", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 2, 0, 0, 0, 0, InputKind::kLeadingZero},
    {"small_scale", 2, 2, ACLSOLVER_EIG_MODE_NOVECTOR, 2, 0, 0, 0, 1, InputKind::kSmall},
    {"square_4x4_batch3_sort1", 4, 4, ACLSOLVER_EIG_MODE_VECTOR, 3, 0, 0, 0, 1, InputKind::kRandom},
    {"tall_6x3_batch4_full_sort1_pad", 6, 3, ACLSOLVER_EIG_MODE_VECTOR, 4, 1, 2, 1, 1, InputKind::kRandom},
    {"wide_3x6_batch4_full_sort1_pad", 3, 6, ACLSOLVER_EIG_MODE_VECTOR, 4, 2, 1, 2, 1, InputKind::kRandom},
    {"square_5x5_batch2_unsorted_sort0", 5, 5, ACLSOLVER_EIG_MODE_VECTOR, 2, 1, 0, 1, 0, InputKind::kRandom},
    {"tall_5x3_batch3_unsorted_sort0", 5, 3, ACLSOLVER_EIG_MODE_VECTOR, 3, 0, 2, 1, 0, InputKind::kRandom},
    {"wide_4x7_batch2_unsorted_sort0", 4, 7, ACLSOLVER_EIG_MODE_VECTOR, 2, 2, 1, 0, 0, InputKind::kRandom},
    {"batch1_6x4_full", 6, 4, ACLSOLVER_EIG_MODE_VECTOR, 1, 0, 0, 0, 1, InputKind::kRandom},
    {"batch4_2x2_small", 2, 2, ACLSOLVER_EIG_MODE_VECTOR, 4, 1, 1, 1, 1, InputKind::kRandom},
    {"jobn_4x3_batch3_values_only", 4, 3, ACLSOLVER_EIG_MODE_NOVECTOR, 3, 1, 0, 0, 1, InputKind::kRandom},
    {"jobn_3x5_batch2_values_only_unsorted", 3, 5, ACLSOLVER_EIG_MODE_NOVECTOR, 2, 0, 1, 1, 0, InputKind::kRandom},
    {"rank_deficient_4x6_batch2", 4, 6, ACLSOLVER_EIG_MODE_VECTOR, 2, 1, 1, 1, 1, InputKind::kRankDeficient},
    {"zero_3x3_batch3_full", 3, 3, ACLSOLVER_EIG_MODE_VECTOR, 3, 1, 0, 1, 1, InputKind::kZero},
};

}  // namespace solver_test::gesvdj_test
#endif  // TESTS_COMMON_GESVDJ_BATCHED_TEST_H
