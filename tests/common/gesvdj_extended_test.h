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

#pragma once
#include "gesvdj_lapack_test.h"
#include "gesvdj_single_test.h"
#include "gesvdj_batched_test.h"
#include "gesvdj_contract_test.h"
#include <array>
#include <type_traits>
#include <limits>

namespace solver_test::gesvdj_test
{
struct InvalidArgs
{
    aclsolverEigMode_t job = ACLSOLVER_EIG_MODE_VECTOR;
    int econ = 0, m = 2, n = 2, lda = 2, ldu = 2, ldv = 2, batch = 1, work = 10;
    std::array<void*, 6> ptr;
    aclsolverGesvdjInfo_t config;
    aclsolverHandle_t handle;
};

template <typename Reject>
void CheckInvalidDimensions(bool batched, int shift, const Reject& reject)
{
    reject("jobz", 1, [](InvalidArgs& x) { x.job = static_cast<aclsolverEigMode_t>(-1); }, true);
    if (!batched)
    {
        for (int e : {-1, 2}) reject("econ", 2, [e](InvalidArgs& x) { x.econ = e; }, true);
        reject(
            "overflow", 13,
            [](InvalidArgs& x)
            {
                x.m = x.n = x.lda = x.ldu = x.ldv = 50000;
                for (int i = 0; i < 5; ++i) x.ptr[i] = nullptr;
            },
            true);
    }
    else
    {
        reject("m limit", 2, [](InvalidArgs& x) { x.m = x.lda = x.ldu = 33; }, true);
        reject("n limit", 3, [](InvalidArgs& x) { x.n = x.ldv = 33; }, true);
        reject(
            "batch overflow", 12,
            [](InvalidArgs& x)
            {
                x.batch = std::numeric_limits<int>::max();
                for (int i = 0; i < 5; ++i) x.ptr[i] = nullptr;
            },
            true);
    }
    reject("m", 3 - shift, [](InvalidArgs& x) { x.m = -1; }, true);
    reject("n", 4 - shift, [](InvalidArgs& x) { x.n = -1; }, true);
}

template <typename Reject>
void CheckInvalidStrides(int shift, const Reject& reject)
{
    for (auto job : {ACLSOLVER_EIG_MODE_VECTOR, ACLSOLVER_EIG_MODE_NOVECTOR})
    {
        reject(
            "lda", 6 - shift,
            [job](InvalidArgs& x)
            {
                x.job = job;
                x.lda = 1;
            },
            true);
        reject(
            "ldu", 9 - shift,
            [job](InvalidArgs& x)
            {
                x.job = job;
                x.ldu = 1;
            },
            true);
        reject(
            "ldv", 11 - shift,
            [job](InvalidArgs& x)
            {
                x.job = job;
                x.ldv = 1;
            },
            true);
    }
}

template <typename D, typename Reject>
void CheckInvalidBuffers(device::Buffer& storage, int shift, const Reject& reject)
{
    reject("params", 15 - shift, [](InvalidArgs& x) { x.config = nullptr; }, true);
    reject("short work with null params and aliased info", 0,
           [](InvalidArgs& x)
           {
               x.config = nullptr;
               --x.work;
               x.ptr[5] = static_cast<D*>(x.ptr[4]) + x.work;
           });
    reject("lwork", 13 - shift, [](InvalidArgs& x) { --x.work; });
    aclsolverHandle_t unbound = nullptr;
    ASSERT_EQ(aclsolverCreate(&unbound), ACLSOLVER_STATUS_SUCCESS);
    reject("unbound", 0, [&](InvalidArgs& x) { x.handle = unbound; });
    aclsolverDestroy(unbound);
    const int indices[] = {5, 7, 8, 10, 12, 0};
    for (int i = 0; i < 6; ++i)
    {
        SCOPED_TRACE(i);
        const int index = i == 5 ? 0 : indices[i] - shift;
        reject("null", index, [i](InvalidArgs& x) { x.ptr[i] = nullptr; });
        reject("misaligned", index, [i](InvalidArgs& x) { x.ptr[i] = static_cast<char*>(x.ptr[i]) + 1; });
        for (int j = 0; j < i; ++j)
        {
            SCOPED_TRACE(j);
            for (int offset : {0, 4})
                reject("alias", index, [=](InvalidArgs& x) { x.ptr[i] = static_cast<char*>(x.ptr[j]) + offset; });
        }
    }
    // Use the runtime allocation boundary since the allocator may round up.
    void* start = nullptr;
    size_t bytes = 0;
    ASSERT_EQ(aclrtMemGetAddressRange(storage.Get(), &start, &bytes), ACL_SUCCESS);
    ASSERT_GE(bytes, storage.Bytes());
    reject("short A", 5 - shift, [&](InvalidArgs& x) { x.ptr[0] = static_cast<char*>(start) + bytes - 3 * sizeof(D); });
}

template <typename Api>
void CheckInvalidQuery(const InvalidArgs& x, bool batched)
{
    int size = -1;
    const auto result = batched ? Api::BatchedBufferSize(x.handle, x.job, x.m, x.n, nullptr, x.lda, nullptr, nullptr,
                                                         x.ldu, nullptr, x.ldv, &size, x.config, x.batch)
                                : Api::BufferSize(x.handle, x.job, x.econ, x.m, x.n, nullptr, x.lda, nullptr, nullptr,
                                                  x.ldu, nullptr, x.ldv, &size, x.config);
    EXPECT_EQ(result, ACLSOLVER_STATUS_INVALID_VALUE);
}

// Each row changes one argument. Keep the remaining buffers valid, including
// info, so that an unrelated validation failure cannot satisfy the test.
template <typename T>
void CheckInvalidArguments(device::Session& session, bool batched)
{
    using Api = GesvdjApi<T>;
    using D = typename Api::DeviceT;
    InfoGuard params;
    // Keep info away from either allocation edge, even when the allocator
    // places status directly after the deliberately undersized A span.
    device::Buffer storage(4096 * sizeof(T)), status(5 * sizeof(int));
    const std::vector<T> original(4096, Sentinel<T>());
    device::UploadVector(storage, original);
    auto* base = AsDevice<T>(storage.Get());
    auto* info = status.As<int>() + 2;
    InvalidArgs valid;
    valid.ptr = {base, base + 128, base + 256, base + 1536, base + 3072, info};
    valid.config = params.Get();
    valid.handle = session.Handle();
    if (batched)
    {
        ASSERT_EQ(Api::BatchedBufferSize(valid.handle, valid.job, valid.m, valid.n, nullptr, valid.lda, nullptr,
                                         nullptr, valid.ldu, nullptr, valid.ldv, &valid.work, valid.config, valid.batch),
                  ACLSOLVER_STATUS_SUCCESS);
        ASSERT_GT(valid.work, 0);
    }
    const auto reject = [&](const char* label, int index, auto change, bool query = false)
    {
        SCOPED_TRACE(label);
        InvalidArgs x = valid;
        change(x);
        constexpr int marker = 123456;
        device::UploadVector(status, std::vector<int>(5, marker));
        if (query)
        {
            CheckInvalidQuery<Api>(x, batched);
        }
        auto& p = x.ptr;
        const auto result =
            batched
                ? Api::BatchedExecute(x.handle, x.job, x.m, x.n, static_cast<D*>(p[0]), x.lda,
                                      static_cast<float*>(p[1]), static_cast<D*>(p[2]), x.ldu, static_cast<D*>(p[3]),
                                      x.ldv, static_cast<D*>(p[4]), x.work, static_cast<int*>(p[5]), x.config, x.batch)
                : Api::Execute(x.handle, x.job, x.econ, x.m, x.n, static_cast<D*>(p[0]), x.lda,
                               static_cast<float*>(p[1]), static_cast<D*>(p[2]), x.ldu, static_cast<D*>(p[3]), x.ldv,
                               static_cast<D*>(p[4]), x.work, static_cast<int*>(p[5]), x.config);
        ASSERT_EQ(result, ACLSOLVER_STATUS_INVALID_VALUE);
        EXPECT_EQ(device::DownloadVector<int>(status, 5),
                  (std::vector<int>{marker, marker, index ? -index : marker, marker, marker}));
        EXPECT_EQ(device::DownloadVector<T>(storage, original.size()), original);
    };
    const int shift = batched ? 1 : 0;
    CheckInvalidDimensions(batched, shift, reject);
    CheckInvalidStrides(shift, reject);
    CheckInvalidBuffers<D>(storage, shift, reject);
}

template <typename T>
void CheckEmptyShape(device::Session& session, bool batched, InfoGuard& params, int m, int n, aclsolverEigMode_t job,
                     int econ)
{
    using Api = GesvdjApi<T>;
    const int lda = std::max(m, 1), ldv = std::max(n, 1);
    const int count = batched ? 2 : 1;
    const bool full = job == ACLSOLVER_EIG_MODE_VECTOR && !econ;
    int size = 0;
    ASSERT_EQ(batched ? Api::BatchedBufferSize(session.Handle(), job, m, n, nullptr, lda, nullptr, nullptr, lda,
                                               nullptr, ldv, &size, params.Get(), count)
                      : Api::BufferSize(session.Handle(), job, econ, m, n, nullptr, lda, nullptr, nullptr, lda, nullptr,
                                        ldv, &size, params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(size, 0);
    device::Buffer work(size * sizeof(T)), info(count * sizeof(int)), basis(count * 9 * sizeof(T));
    device::UploadVector(info, std::vector<int>(count, -99));
    device::UploadVector(basis, std::vector<T>(count * 9, Sentinel<T>()));
    auto* u = full && m ? AsDevice<T>(basis.Get()) : nullptr;
    auto* v = full && n ? AsDevice<T>(basis.Get()) : nullptr;
    auto* w = AsDevice<T>(work.Get());
    ASSERT_EQ(batched ? Api::BatchedExecute(session.Handle(), job, m, n, nullptr, lda, nullptr, u, lda, v, ldv, w, size,
                                            info.As<int>(), params.Get(), count)
                      : Api::Execute(session.Handle(), job, econ, m, n, nullptr, lda, nullptr, u, lda, v, ldv, w, size,
                                     info.As<int>(), params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    session.Synchronize();
    EXPECT_EQ(device::DownloadVector<int>(info, count), std::vector<int>(count, 0));
    if (u || v)
    {
        auto q = device::DownloadVector<T>(basis, count * 9);
        for (int b = 0; b < count; ++b)
        {
            std::vector<T> block(q.begin() + 9 * b, q.begin() + 9 * (b + 1));
            EXPECT_LE(checks::UnitarityDefect(block, 3, 3, 3), checks::kSvdRelativeTolerance);
        }
    }
    if (!batched)
    {
        int sweeps = -1;
        double residual = -1;
        ASSERT_EQ(aclsolverDnXgesvdjGetSweeps(session.Handle(), params.Get(), &sweeps), ACLSOLVER_STATUS_SUCCESS);
        ASSERT_EQ(aclsolverDnXgesvdjGetResidual(session.Handle(), params.Get(), &residual), ACLSOLVER_STATUS_SUCCESS);
        EXPECT_EQ(sweeps, 0);
        EXPECT_EQ(residual, 0);
    }
}

template <typename T>
void CheckEmpty(device::Session& session, bool batched)
{
    InfoGuard params;
    for (int m : {0, 3})
        for (int n : {0, 3})
        {
            if (m && n) continue;
            for (auto job : {ACLSOLVER_EIG_MODE_VECTOR, ACLSOLVER_EIG_MODE_NOVECTOR})
                for (int econ = 0; econ <= (batched ? 0 : 1); ++econ)
                {
                    ASSERT_NO_FATAL_FAILURE(CheckEmptyShape<T>(session, batched, params, m, n, job, econ));
                }
        }
}

inline void CheckToleranceState(device::Session& session, InfoGuard& params, bool rotate, double tolerance, int code)
{
    int sweeps = -1;
    double residual = -1;
    ASSERT_EQ(aclsolverDnXgesvdjGetSweeps(session.Handle(), params.Get(), &sweeps), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(aclsolverDnXgesvdjGetResidual(session.Handle(), params.Get(), &residual), ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(sweeps, rotate ? 1 : 0);
    if (rotate)
    {
        EXPECT_LT(residual, 1e-6);
        if (tolerance == 0) EXPECT_EQ(code, residual == 0 ? 0 : 3);
    }
    else
        EXPECT_NEAR(residual, std::sqrt(2.0) * 1e-3, 1e-8);
}

// The two components of the dot product are subnormal but its magnitude
// is normal. A single rotation must preserve both columns and their phase.
inline void CheckSubnormalPhase(device::Session& session, bool batched)
{
    using T = std::complex<float>;
    using Api = GesvdjApi<T>;
    InfoGuard params;
    ASSERT_EQ(aclsolverDnXgesvdjSetTolerance(params.Get(), 0.0), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(aclsolverDnXgesvdjSetMaxSweeps(params.Get(), 1), ACLSOLVER_STATUS_SUCCESS);
    const T z(0x1p-63F, 0x1p-63F);
    const std::vector<T> input{T(1), T{}, T(0x1.cp-63F), T(-0x1p-63F), T{}, T(1), z, z};
    const auto job = ACLSOLVER_EIG_MODE_VECTOR;
    int size = 0;
    ASSERT_EQ(batched ? Api::BatchedBufferSize(session.Handle(), job, 4, 2, nullptr, 4, nullptr, nullptr, 4, nullptr,
                                               2, &size, params.Get(), 1)
                      : Api::BufferSize(session.Handle(), job, 0, 4, 2, nullptr, 4, nullptr, nullptr, 4, nullptr,
                                        2, &size, params.Get()), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(size, 0);
    device::Buffer a(8 * sizeof(T)), s(2 * sizeof(float)), info(sizeof(int)), work(size * sizeof(T));
    device::Buffer u(16 * sizeof(T)), v(4 * sizeof(T));
    device::UploadVector(a, input);
    auto* data = AsDevice<T>(a.Get());
    auto* left = AsDevice<T>(u.Get());
    auto* right = AsDevice<T>(v.Get());
    auto* w = AsDevice<T>(work.Get());
    ASSERT_EQ(batched ? Api::BatchedExecute(session.Handle(), job, 4, 2, data, 4, s.As<float>(), left, 4, right, 2,
                                             w, size, info.As<int>(), params.Get(), 1)
                      : Api::Execute(session.Handle(), job, 0, 4, 2, data, 4, s.As<float>(), left, 4, right, 2,
                                      w, size, info.As<int>(), params.Get()), ACLSOLVER_STATUS_SUCCESS);
    session.Synchronize();
    const int code = device::DownloadVector<int>(info, 1).at(0);
    EXPECT_TRUE(code == 0 || code == 3);
    for (float sigma : device::DownloadVector<float>(s, 2)) EXPECT_NEAR(sigma, 1.0F, 1e-5F);
    const auto basis = device::DownloadVector<T>(v, 4);
    EXPECT_LT(checks::UnitarityDefect(basis, 2, 2, 2), 1e-5);
    for (const auto& x : basis) EXPECT_NEAR(std::abs(x), std::sqrt(0.5F), 1e-5F);
}

// With zero sweeps the initial normalized correlation is approximately 1e-3.
// This distinguishes a tolerance decision from a successful rotation.
template <typename T>
void CheckTolerance(device::Session& session, bool batched)
{
    using Api = GesvdjApi<T>;
    InfoGuard params;
    const auto job = ACLSOLVER_EIG_MODE_NOVECTOR;
    const std::vector<T> input{T(1), T{}, T(1e-3F), T(1)};
    const auto ref = reference::Gesvd<T>(input, 2, 2, reference::SvdJob::kNoVectors);
    ASSERT_EQ(ref.info, 0);
    device::Buffer a(4 * sizeof(T)), s(2 * sizeof(float)), work(6 * sizeof(T)), info(sizeof(int));
    for (double tolerance : {0.0, 1e-6, 1e-4, 1e-2})
    {
        SCOPED_TRACE(tolerance);
        ASSERT_EQ(aclsolverDnXgesvdjSetTolerance(params.Get(), tolerance), ACLSOLVER_STATUS_SUCCESS);
        for (int limit : {0, 1})
        {
            ASSERT_EQ(aclsolverDnXgesvdjSetMaxSweeps(params.Get(), limit), ACLSOLVER_STATUS_SUCCESS);
            device::UploadVector(a, input);
            auto* data = AsDevice<T>(a.Get());
            auto* w = AsDevice<T>(work.Get());
            ASSERT_EQ(batched ? Api::BatchedExecute(session.Handle(), job, 2, 2, data, 2, s.As<float>(), nullptr, 2,
                                                    nullptr, 2, w, 4, info.As<int>(), params.Get(), 1)
                              : Api::Execute(session.Handle(), job, 0, 2, 2, data, 2, s.As<float>(), nullptr, 2,
                                             nullptr, 2, w, 6, info.As<int>(), params.Get()),
                      ACLSOLVER_STATUS_SUCCESS);
            session.Synchronize();
            const bool rotate = limit && tolerance < 1e-3;
            const int code = device::DownloadVector<int>(info, 1).at(0);
            if (!rotate || tolerance > 0)
                EXPECT_EQ(code, (!rotate && tolerance < 1e-3) ? 3 : 0);
            else
                EXPECT_TRUE(code == 0 || code == 3);
            if (rotate)
            {
                auto values = device::DownloadVector<float>(s, 2);
                if (batched) std::sort(values.rbegin(), values.rend());
                for (int i = 0; i < 2; ++i) EXPECT_NEAR(values[i], ref.s[i], 1e-5);
            }
            if (!batched)
            {
                CheckToleranceState(session, params, rotate, tolerance, code);
            }
        }
    }
}

// 8 shape classes x 16 combinations. Vary dimensions within each class
// independently of the scalar flags and cover both sides of alignment boundaries.
template <typename Case>
std::vector<Case> CombinationCases()
{
    std::vector<Case> cases;
    for (int shape = 0; shape < 8; ++shape)
        for (int mask = 0; mask < 16; ++mask)
        {
            const int r = 2 + mask;
            const int m[] = {r, r + 1, r, 1, r, 32, r, 3 + r / 2};
            const int n[] = {r, r, r + 1, r, 1, r, 32, r + 5};
            const auto job = (mask & 1) ? ACLSOLVER_EIG_MODE_VECTOR : ACLSOLVER_EIG_MODE_NOVECTOR;
            const int option = (mask >> 1) & 1;
            const int pad = (mask >> 2) & 1;
            const auto kind = (mask & 8) ? InputKind::kDiagonal : InputKind::kRandom;
            if constexpr (std::is_same_v<Case, SingleCase>)
                cases.push_back({"combination", m[shape], n[shape], job, option, pad, 2 * pad, pad, kind});
            else
            {
                const int count = 1 + ((mask ^ (mask >> 2)) & 3);
                cases.push_back({"combination", m[shape], n[shape], job, count, pad, 2 * pad, pad, option, kind});
            }
        }
    return cases;
}
}  // namespace solver_test::gesvdj_test
