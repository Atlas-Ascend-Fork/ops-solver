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

/*!
 * \file gesvdj_lapack_test.h
 * \brief sgesvdj / cgesvdj 及 batched 版本与 LAPACK xGESVD 一致性测试的公共用例。
 *
 * 设备结果与 LAPACK 参考比较奇异值，同时检查：
 * - 收敛矩阵 info == 0；jobz=V 时 U、V（全尺寸或 econ）满足酉性/半酉性，且 A = U·Σ·V^H；
 * - 输出是 V 而不是 V^H（通过共轭转置重构验证）；lda/ldu/ldv padding 与未输出的列保持哨兵值；
 * - 单矩阵的 GetResidual / GetSweeps 可用且值合理，batched 调用返回 NOT_SUPPORTED；
 * - maxSweeps=0 时不收敛 info = min(m, n) + 1，batched 逐批报告各自的 info。
 */

#ifndef TESTS_COMMON_GESVDJ_LAPACK_TEST_H
#define TESTS_COMMON_GESVDJ_LAPACK_TEST_H

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "cann_ops_solver.h"
#include "solver_test/device.h"
#include "solver_test/framework.h"
#include "solver_test/lapack_reference.h"
#include "solver_test/svd_checks.h"

namespace solver_test::gesvdj_test
{
constexpr float kSentinelReal = -987654.5F;
constexpr float kSentinelImag = 12345.25F;

template <typename T>
T Sentinel()
{
    if constexpr (TypeTraits<T>::kComplex)
    {
        using Real = typename TypeTraits<T>::Real;
        return T(static_cast<Real>(kSentinelReal), static_cast<Real>(kSentinelImag));
    }
    else
    {
        return static_cast<T>(kSentinelReal);
    }
}

template <typename T>
bool IsSentinel(const T& value)
{
    using Real = typename TypeTraits<T>::Real;
    if constexpr (TypeTraits<T>::kComplex)
    {
        return value.real() == static_cast<Real>(kSentinelReal) && value.imag() == static_cast<Real>(kSentinelImag);
    }
    else
    {
        return value == static_cast<T>(kSentinelReal);
    }
}

template <typename T>
T FromPromoted(PromotedT<T> value)
{
    if constexpr (TypeTraits<T>::kComplex)
    {
        using Real = typename TypeTraits<T>::Real;
        return T(static_cast<Real>(value.real()), static_cast<Real>(value.imag()));
    }
    else
    {
        return static_cast<T>(value);
    }
}

enum class InputKind
{
    kRandom,
    kSubnormal,
    kSubnormalRankOne,
    kMinSubnormal,
    kTinyRandom,
    kZero,
    kRankDeficient,
    kDiagonal,
    kUnsorted,
    kLeadingZero,
    kCorrelated,
    kSmall,
    kLarge,
    kExtremePair,
    kExtremePairReversed,
    kMixedScale,
    kNegativeSmall,
    kHilbert,
    kRepeated,
    kClustered,
    kDuplicate,
    kConditioned,
    kTinyScalar,
    kLargeScalar
};

template <typename T>
T StructuredEntry(InputKind kind, std::size_t i, std::size_t j)
{
    if (kind == InputKind::kHilbert)
    {
        return T(1.0F / (1 + i + j));
    }
    if (kind == InputKind::kDuplicate)
    {
        return T(i + 1);
    }
    if (i / 2 != j / 2)
    {
        return T{};
    }
    // Orthogonal 2x2 blocks with a prescribed spectrum. For complex
    // input a common imaginary phase also exercises conjugation.
    const double sigma = kind == InputKind::kConditioned ? std::pow(10.0, -static_cast<double>(j))
                                                         : (kind == InputKind::kClustered ? 1.0 - j * 1e-6 : 1.0);
    const float value = static_cast<float>(sigma * (i == j ? 0.8 : (i < j ? -0.6 : 0.6)));
    if constexpr (TypeTraits<T>::kComplex)
    {
        return T(0, value);
    }
    return T(value);
}

template <typename T>
std::vector<T> MakeSpecialInput(InputKind kind)
{
    if (kind == InputKind::kExtremePair || kind == InputKind::kExtremePairReversed)
    {
        T parallel(1e-20F);
        if constexpr (TypeTraits<T>::kComplex)
        {
            parallel = T(0, 1e-20F);
        }
        if (kind == InputKind::kExtremePairReversed)
        {
            return {parallel, T(1e-20F), T(1e30F), T{}};
        }
        return {T(1e30F), T{}, parallel, T(1e-20F)};
    }
    if (kind == InputKind::kMixedScale || kind == InputKind::kNegativeSmall)
    {
        return {T(1), T{}, T{}, T(kind == InputKind::kMixedScale ? 1e-25F : -1e-7F)};
    }
    if (kind == InputKind::kUnsorted)
    {
        return {T(1), T{}, T{}, T{}, T(3), T{}, T{}, T{}, T(2)};
    }
    if (kind == InputKind::kLeadingZero)
    {
        return {T{}, T{}, T(1), T{}};
    }
    if (kind == InputKind::kCorrelated)
    {
        return {T(1), T{}, T(1e-7F), T(3e-7F)};
    }
    if (kind == InputKind::kSmall || kind == InputKind::kLarge)
    {
        const T scale(kind == InputKind::kSmall ? 1e-15F : 1e14F);
        return {scale, T{}, scale, scale};
    }
    const float scale = kind == InputKind::kTinyScalar ? 1e-25F : 1e20F;
    if constexpr (TypeTraits<T>::kComplex)
    {
        return {T(0.6F * scale, 0.8F * scale)};
    }
    return {T(scale)};
}

template <typename T>
std::vector<T> MakeRankDeficient(std::size_t m, std::size_t n, std::uint64_t seed)
{
    const std::size_t r = std::max<std::size_t>(1, std::min(m, n) - 1);
    const std::vector<T> left = GenerateMatrix<T>(MatrixKind::kRandom, m, r, seed + 101U);
    const std::vector<T> right = GenerateMatrix<T>(MatrixKind::kRandom, r, n, seed + 202U);
    std::vector<T> product(m * n, T{});
    for (std::size_t col = 0; col < n; ++col)
    {
        for (std::size_t row = 0; row < m; ++row)
        {
            PromotedT<T> sum{};
            for (std::size_t inner = 0; inner < r; ++inner)
            {
                sum += ReadElement<T>(left, m, row, inner) * ReadElement<T>(right, r, inner, col);
            }
            product[row + m * col] = FromPromoted<T>(sum);
        }
    }
    return product;
}

template <typename T>
std::vector<T> MakeSubnormal(InputKind kind, std::size_t m, std::size_t n)
{
    if (kind == InputKind::kSubnormalRankOne) return std::vector<T>(m * n, T(0x1.8p-127F));
    if (kind == InputKind::kMinSubnormal)
    {
        return {T(0x1p-149F), T{}, T{}, T(0x1p-149F)};
    }
    // The first two columns have normal norms despite subnormal entries.
    std::vector<T> a(m * n, T{});
    const T z(0x1.8p-127F);
    for (std::size_t j = 0; j < std::min(m, n); ++j) a[j * m + j] = z;
    if (std::min(m, n) >= 2)
    {
        a[1] = a[m] = z;
        a[m + 1] = -z;
        if constexpr (TypeTraits<T>::kComplex)
        {
            a[m] = T(0, 0x1.8p-127F);
            a[m + 1] = -a[m];
        }
    }
    return a;
}

template <typename T>
std::vector<T> MakeDiagonalInput(std::size_t m, std::size_t n)
{
    std::vector<T> a(m * n, T{});
    for (std::size_t i = 0; i < std::min(m, n); ++i)
    {
        if constexpr (TypeTraits<T>::kComplex)
        {
            using Real = typename TypeTraits<T>::Real;
            a[i + m * i] = T(static_cast<Real>(i + 1) + static_cast<Real>(0.5), static_cast<Real>(0.25));
        }
        else
        {
            a[i + m * i] = static_cast<T>(i + 1);
        }
    }
    return a;
}

// 生成 m×n 列主序（lda=m）测试输入。亏秩矩阵由随机 m×r 与 r×n 相乘得到（r < min(m, n)）。
template <typename T>
std::vector<T> MakeInput(InputKind kind, std::size_t m, std::size_t n, std::uint64_t seed)
{
    if (kind == InputKind::kTinyRandom)
    {
        auto a = GenerateMatrix<T>(MatrixKind::kRandom, m, n, seed);
        for (auto& x : a) x *= 0x1p-126F;
        return a;
    }
    if (kind == InputKind::kSubnormal || kind == InputKind::kSubnormalRankOne || kind == InputKind::kMinSubnormal)
    {
        return MakeSubnormal<T>(kind, m, n);
    }
    if (kind == InputKind::kHilbert || kind == InputKind::kRepeated || kind == InputKind::kClustered ||
        kind == InputKind::kDuplicate || kind == InputKind::kConditioned)
    {
        std::vector<T> a(m * n);
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t i = 0; i < m; ++i)
            {
                a[i + j * m] = StructuredEntry<T>(kind, i, j);
            }
        }
        return a;
    }
    if (kind == InputKind::kZero)
    {
        return std::vector<T>(m * n, T{});
    }
    if (kind == InputKind::kRandom)
    {
        return GenerateMatrix<T>(MatrixKind::kRandom, m, n, seed);
    }
    if (kind == InputKind::kDiagonal)
    {
        return MakeDiagonalInput<T>(m, n);
    }
    if (kind == InputKind::kRankDeficient)
    {
        return MakeRankDeficient<T>(m, n, seed);
    }
    return MakeSpecialInput<T>(kind);
}

// GesvdjInfo 的 RAII 封装，避免测试中途 ASSERT 失败时泄漏。
class InfoGuard
{
   public:
    InfoGuard() { EXPECT_EQ(aclsolverDnCreateGesvdjInfo(&info_), ACLSOLVER_STATUS_SUCCESS); }
    ~InfoGuard() { (void)aclsolverDnDestroyGesvdjInfo(info_); }

    InfoGuard(const InfoGuard&) = delete;
    InfoGuard& operator=(const InfoGuard&) = delete;

    aclsolverGesvdjInfo_t Get() const { return info_; }

   private:
    aclsolverGesvdjInfo_t info_ = nullptr;
};

// 设备侧接口签名适配：实数 float 与复数 aclsolverFloatComplex。
template <typename T>
struct GesvdjApi;

template <>
struct GesvdjApi<float>
{
    using DeviceT = float;

    static aclsolverStatus_t BufferSize(aclsolverHandle_t h, aclsolverEigMode_t jobz, int econ, int m, int n,
                                        const DeviceT* a, int lda, const float* s, const DeviceT* u, int ldu,
                                        const DeviceT* v, int ldv, int* lwork, aclsolverGesvdjInfo_t params)
    {
        return aclsolverDnSgesvdj_bufferSize(h, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, lwork, params);
    }

    static aclsolverStatus_t Execute(aclsolverHandle_t h, aclsolverEigMode_t jobz, int econ, int m, int n, DeviceT* a,
                                     int lda, float* s, DeviceT* u, int ldu, DeviceT* v, int ldv, DeviceT* work,
                                     int lwork, int* info, aclsolverGesvdjInfo_t params)
    {
        return aclsolverDnSgesvdj(h, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params);
    }

    static aclsolverStatus_t BatchedBufferSize(aclsolverHandle_t h, aclsolverEigMode_t jobz, int m, int n,
                                               const DeviceT* a, int lda, const float* s, const DeviceT* u, int ldu,
                                               const DeviceT* v, int ldv, int* lwork, aclsolverGesvdjInfo_t params,
                                               int batch)
    {
        return aclsolverDnSgesvdjBatched_bufferSize(h, jobz, m, n, a, lda, s, u, ldu, v, ldv, lwork, params, batch);
    }

    static aclsolverStatus_t BatchedExecute(aclsolverHandle_t h, aclsolverEigMode_t jobz, int m, int n, DeviceT* a,
                                            int lda, float* s, DeviceT* u, int ldu, DeviceT* v, int ldv, DeviceT* work,
                                            int lwork, int* info, aclsolverGesvdjInfo_t params, int batch)
    {
        return aclsolverDnSgesvdjBatched(h, jobz, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params, batch);
    }
};

template <>
struct GesvdjApi<std::complex<float>>
{
    using DeviceT = aclsolverFloatComplex;

    static aclsolverStatus_t BufferSize(aclsolverHandle_t h, aclsolverEigMode_t jobz, int econ, int m, int n,
                                        const DeviceT* a, int lda, const float* s, const DeviceT* u, int ldu,
                                        const DeviceT* v, int ldv, int* lwork, aclsolverGesvdjInfo_t params)
    {
        return aclsolverDnCgesvdj_bufferSize(h, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, lwork, params);
    }

    static aclsolverStatus_t Execute(aclsolverHandle_t h, aclsolverEigMode_t jobz, int econ, int m, int n, DeviceT* a,
                                     int lda, float* s, DeviceT* u, int ldu, DeviceT* v, int ldv, DeviceT* work,
                                     int lwork, int* info, aclsolverGesvdjInfo_t params)
    {
        return aclsolverDnCgesvdj(h, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params);
    }

    static aclsolverStatus_t BatchedBufferSize(aclsolverHandle_t h, aclsolverEigMode_t jobz, int m, int n,
                                               const DeviceT* a, int lda, const float* s, const DeviceT* u, int ldu,
                                               const DeviceT* v, int ldv, int* lwork, aclsolverGesvdjInfo_t params,
                                               int batch)
    {
        return aclsolverDnCgesvdjBatched_bufferSize(h, jobz, m, n, a, lda, s, u, ldu, v, ldv, lwork, params, batch);
    }

    static aclsolverStatus_t BatchedExecute(aclsolverHandle_t h, aclsolverEigMode_t jobz, int m, int n, DeviceT* a,
                                            int lda, float* s, DeviceT* u, int ldu, DeviceT* v, int ldv, DeviceT* work,
                                            int lwork, int* info, aclsolverGesvdjInfo_t params, int batch)
    {
        return aclsolverDnCgesvdjBatched(h, jobz, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params, batch);
    }
};

template <typename T>
typename GesvdjApi<T>::DeviceT* AsDevice(void* ptr)
{
    return static_cast<typename GesvdjApi<T>::DeviceT*>(ptr);
}

template <typename T>
const typename GesvdjApi<T>::DeviceT* AsDeviceConst(const void* ptr)
{
    return static_cast<const typename GesvdjApi<T>::DeviceT*>(ptr);
}

// 非参数化 Contract 测试与参数化套件分开调度（可能先于参数化套件 SetUpTestSuite 运行），
// 使用独立的进程内惰性单例 Session，避免依赖参数化套件的生命周期。
inline device::Session& ContractSession()
{
    static device::Session session(device::DeviceIdFromEnvironment());
    return session;
}

inline std::string MatrixScope(const char* tag, std::size_t batchIndex)
{
    return std::string(tag) + " (batch " + std::to_string(batchIndex) + ")";
}

template <typename T>
void CheckOutputPadding(const std::vector<T>& output, int ld, int rows, int activeCols, const char* label)
{
    ASSERT_GT(ld, 0);
    const auto stride = static_cast<std::size_t>(ld);
    std::size_t column = 0;
    for (std::size_t base = 0; base < output.size(); base += stride, ++column)
    {
        const auto firstPadding = column < static_cast<std::size_t>(activeCols) ? static_cast<std::size_t>(rows) : 0;
        const auto count = std::min(stride, output.size() - base);
        for (std::size_t row = firstPadding; row < count; ++row)
        {
            const auto index = base + row;
            EXPECT_TRUE(IsSentinel<T>(output[index])) << label << ": unexpected write at " << index;
        }
    }
}

struct CaseBuffers
{
    device::Buffer a, s, u, v, info;
    template <typename T>
    CaseBuffers(const std::vector<T>& hostA, const std::vector<T>& hostU, const std::vector<T>& hostV,
                std::size_t count, int batch)
        : a(hostA.size() * sizeof(T)),
          s(std::max<std::size_t>(count, 1) * sizeof(float)),
          u(hostU.size() * sizeof(T)),
          v(hostV.size() * sizeof(T)),
          info(std::max(1, batch) * sizeof(int))
    {
        device::UploadVector(a, hostA);
        device::UploadVector(u, hostU);
        device::UploadVector(v, hostV);
        device::UploadVector(s, std::vector<float>(count, -1.0F));
        device::UploadVector(info, std::vector<int>(batch, -999));
    }
};

struct SingleCase
{
    const char* name;
    int m;
    int n;
    aclsolverEigMode_t jobz;
    int econ;
    int padA;
    int padU;
    int padV;
    InputKind kind;
};

struct BatchedCase
{
    const char* name;
    int m;
    int n;
    aclsolverEigMode_t jobz;
    int batch;
    int padA;
    int padU;
    int padV;
    int sortEig;
    InputKind kind;
};

}  // namespace solver_test::gesvdj_test

#endif  // TESTS_COMMON_GESVDJ_LAPACK_TEST_H
