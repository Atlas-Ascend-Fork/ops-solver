/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <algorithm>
#include <cstring>
#include <thread>
#include "cann_ops_solver.h"
#include "../aclsolver_params.h"
#include "solve.hpp"
#include "solve_workers.h"

namespace BunchKaufman
{
inline bool IsHost(const void* ptr, size_t alignment)
{
    // As in ComplexSolver::HostOutput, ordinary Host memory can be unknown to the runtime.
    aclrtPtrAttributes attributes{};
    return ptr != nullptr && alignment != 0 && reinterpret_cast<uintptr_t>(ptr) % alignment == 0 &&
           (aclrtPointerGetAttributes(ptr, &attributes) != ACL_SUCCESS ||
            attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE);
}

inline bool DeviceSpan(const void* ptr, size_t bytes, size_t alignment)
{
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    aclrtPtrAttributes attributes{};
    int device = -1;
    if (ptr == nullptr || alignment == 0 || address % alignment != 0 || bytes > UINTPTR_MAX - address ||
        aclrtPointerGetAttributes(ptr, &attributes) != ACL_SUCCESS ||
        attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE || aclrtGetDevice(&device) != ACL_SUCCESS ||
        static_cast<int>(attributes.location.id) != device)
    {
        return false;
    }
    void* base = nullptr;
    size_t capacity = 0;
    if (aclrtMemGetAddressRange(const_cast<void*>(ptr), &base, &capacity) != ACL_SUCCESS)
    {
        return false;
    }
    const auto begin = reinterpret_cast<uintptr_t>(base);
    return address >= begin && bytes <= capacity && address - begin <= capacity - bytes;
}

inline bool Overlap(const void* first, size_t firstBytes, const void* second, size_t secondBytes)
{
    const auto a = reinterpret_cast<uintptr_t>(first);
    const auto b = reinterpret_cast<uintptr_t>(second);
    return a <= b ? b - a < firstBytes : a - b < secondBytes;
}

inline aclsolverStatus_t CheckEnvironment(aclsolverHandle_t handle)
{
    if (handle == nullptr)
    {
        return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    }
    aclrtContext context = nullptr;
    if (aclrtGetCurrentContext(&context) != ACL_SUCCESS || context == nullptr)
    {
        return ACLSOLVER_STATUS_NOT_INITIALIZED;
    }
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::strncmp(soc, "Ascend950", 9) != 0)
    {
        return ACLSOLVER_STATUS_ARCH_MISMATCH;
    }
    return IsHost(handle, alignof(void*)) ? ACLSOLVER_STATUS_SUCCESS : ACLSOLVER_STATUS_INVALID_VALUE;
}

inline aclsolverStatus_t GetExecutionStream(aclsolverHandle_t handle, int* info, aclrtStream& stream)
{
    const auto status = CheckEnvironment(handle);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    if (!DeviceSpan(info, sizeof(int), alignof(int)))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    const auto streamStatus = aclsolverGetStream(handle, &stream);
    if (streamStatus != ACLSOLVER_STATUS_SUCCESS)
    {
        return streamStatus;
    }
    return stream == nullptr ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS;
}

inline aclsolverStatus_t WriteInfo(int* info, int value, aclsolverStatus_t status)
{
    return aclrtMemcpy(info, sizeof(value), &value, sizeof(value), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS
               ? status
               : ACLSOLVER_STATUS_EXECUTION_FAILED;
}

// Pack just the selected physical columns, leaving the rest of the original
// n*n+n workspace for RHS columns. Upper factors use reversed logical axes.
template <bool Complex>
struct PackedFactors
{
    const double* data;
    int64_t n;
    bool upper;

    int64_t Physical(int64_t i) const { return upper ? n - 1 - i : i; }

    Xsytrf::Value<double, Complex> Load(int64_t row, int64_t col) const
    {
        const int64_t j = Physical(col);
        const int64_t triangle = j * (j + 1) / 2;
        const int64_t index = Physical(row) + (upper ? triangle : j * n - triangle);
        if constexpr (Complex)
        {
            return {data[2 * index], data[2 * index + 1]};
        }
        return {data[index], 0};
    }
};

// The first argument after handle is uplo for Xsytrs and params for Xhetrs.
template <bool Hermitian>
struct Solve
{
    aclsolverParams_t params;
    aclsolverFillMode_t uplo;
    int64_t n;
    int64_t nrhs;
    aclsolverDataType_t typeA;
    const void* a;
    int64_t lda;
    const int64_t* pivots;
    aclsolverDataType_t typeB;
    void* b;
    int64_t ldb;

    enum Argument
    {
        UPLO = Hermitian ? 2 : 1,
        ORDER,
        RHS_COUNT,
        TYPE_A,
        FACTORS,
        LDA,
        PIVOTS,
        TYPE_B,
        RHS,
        LDB,
        DEVICE_WORK,
        DEVICE_BYTES,
        HOST_WORK,
        HOST_BYTES,
        INFO
    };

    bool complexData = false;
    bool useHost = false;
    size_t elementBytes = 0;
    size_t aBytes = 0;
    size_t bBytes = 0;
    size_t pivotBytes = 0;
    size_t hostBytes = 0;

    bool Empty() const { return n == 0 || nrhs == 0; }

    int Plan()
    {
        if constexpr (Hermitian)
        {
            if (!AclsolverParams::IsValid(params))
            {
                return 1;
            }
        }
        if (uplo != ACLSOLVER_FILL_MODE_LOWER && uplo != ACLSOLVER_FILL_MODE_UPPER)
        {
            return UPLO;
        }
        if (n < 0 || nrhs < 0)
        {
            return n < 0 ? ORDER : RHS_COUNT;
        }
        const int bad = CheckMatrices();
        if (bad != 0 || Empty())
        {
            return bad;
        }
        return PlanWorkspace();
    }

    int CheckMatrices()
    {
        complexData = typeA == ACLSOLVER_C_32F || typeA == ACLSOLVER_C_64F;
        if (!complexData && (Hermitian || (typeA != ACLSOLVER_R_32F && typeA != ACLSOLVER_R_64F)))
        {
            return TYPE_A;
        }
        const int64_t minLd = n > 0 ? n : 1;
        if (lda < minLd)
        {
            return LDA;
        }
        if (typeB != typeA)
        {
            return TYPE_B;
        }
        if (ldb < minLd)
        {
            return LDB;
        }
        return 0;
    }

    int PlanWorkspace()
    {
        useHost = typeA == ACLSOLVER_R_64F || typeA == ACLSOLVER_C_64F;
        elementBytes = (complexData ? 2U : 1U) * (useHost ? sizeof(double) : sizeof(float));
        constexpr size_t limit = PTRDIFF_MAX;
        if (static_cast<uint64_t>(lda) > limit / elementBytes / n)
        {
            return LDA;
        }
        if (static_cast<uint64_t>(ldb) > limit / elementBytes / nrhs)
        {
            return LDB;
        }
        aBytes = elementBytes * lda * n;
        bBytes = elementBytes * ldb * nrhs;
        pivotBytes = pivots == nullptr ? 0 : sizeof(int64_t) * n;
        if (useHost)
        {
            const size_t matrix = elementBytes * n * n;
            const size_t column = elementBytes * n;
            if (matrix > limit - column - pivotBytes)
            {
                return ORDER;
            }
            hostBytes = matrix + column + pivotBytes;
        }
        return 0;
    }

    static aclsolverStatus_t Error(int arg)
    {
        return arg == TYPE_A || arg == TYPE_B ? ACLSOLVER_STATUS_NOT_SUPPORTED : ACLSOLVER_STATUS_INVALID_VALUE;
    }

    aclsolverStatus_t Query(aclsolverHandle_t handle, size_t* device, size_t* host)
    {
        const auto status = CheckEnvironment(handle);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        const int bad = Plan();
        if (bad != 0)
        {
            return Error(bad);
        }
        if (device == host || !IsHost(device, alignof(size_t)) || !IsHost(host, alignof(size_t)))
        {
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        *device = 0;
        *host = hostBytes;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    int CheckBuffers(void* host, size_t bytes, int* info) const
    {
        if ((a != nullptr && Overlap(a, aBytes, info, sizeof(int))) ||
            (b != nullptr && Overlap(b, bBytes, info, sizeof(int))) ||
            (pivots != nullptr && Overlap(pivots, pivotBytes, info, sizeof(int))))
        {
            return INFO;
        }
        const size_t alignment = useHost ? alignof(double) : alignof(float);
        if (!DeviceSpan(a, aBytes, alignment))
        {
            return FACTORS;
        }
        if (pivots != nullptr &&
            (!DeviceSpan(pivots, pivotBytes, alignof(int64_t)) || Overlap(a, aBytes, pivots, pivotBytes)))
        {
            return PIVOTS;
        }
        if (!DeviceSpan(b, bBytes, alignment) || Overlap(a, aBytes, b, bBytes) ||
            (pivots != nullptr && Overlap(pivots, pivotBytes, b, bBytes)))
        {
            return RHS;
        }
        if (useHost && (!IsHost(host, alignof(double)) || hostBytes > UINTPTR_MAX - reinterpret_cast<uintptr_t>(host)))
        {
            return HOST_WORK;
        }
        return bytes < hostBytes ? HOST_BYTES : 0;
    }

    // Copy only the chosen triangle. Leading-dimension padding is never transferred.
    bool CopyFactors(unsigned char* target, bool upper) const
    {
        for (int64_t j = 0; j < n; ++j)
        {
            const int64_t first = upper ? 0 : j;
            const size_t bytes = elementBytes * (upper ? j + 1 : n - j);
            const auto* src = static_cast<const unsigned char*>(a) + elementBytes * (j * lda + first);
            if (aclrtMemcpy(target, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
            {
                return false;
            }
            target += bytes;
        }
        return true;
    }

    using PackLaunch = void (*)(void*, bool, bool, int64_t, const void*, int64_t, void*, int64_t, int64_t);

    enum class PackResult
    {
        SUCCESS,
        FAILED,
        UNSYNCHRONIZED
    };

    PackResult CopySlices(aclrtStream stream, PackLaunch pack, bool upper, void* device, unsigned char* host,
                          int64_t columns) const
    {
        for (int64_t first = 0; first < n; first += columns)
        {
            const int64_t count = std::min(columns, n - first);
            const int64_t lengths = upper ? 2 * first + count + 1 : 2 * (n - first) - count + 1;
            const size_t bytes = elementBytes * (count * lengths / 2);
            (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            pack(stream, upper, complexData, n, a, lda, device, first, count);
            const auto launchStatus = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
            if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
            {
                return PackResult::UNSYNCHRONIZED;
            }
            if (launchStatus != ACL_SUCCESS ||
                aclrtMemcpy(host, bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
            {
                return PackResult::FAILED;
            }
            host += bytes;
        }
        return PackResult::SUCCESS;
    }

    bool ReadFactors(aclrtStream stream, PackLaunch pack, bool upper, void* host) const
    {
        // Optional scratch is bounded and never changes the public workspace contract.
        constexpr size_t limit = 16U * 1024 * 1024;
        auto* target = static_cast<unsigned char*>(host);
        const size_t columnBytes = elementBytes * n;
        if (n < 32 || columnBytes == 0 || columnBytes > limit)
        {
            return CopyFactors(target, upper);
        }
        const size_t bytes = std::min(limit, columnBytes * (n + 1) / 2);
        void* device = nullptr;
        if (aclrtMalloc(&device, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return CopyFactors(target, upper);
        }
        const int64_t columns = bytes < limit ? n : static_cast<int64_t>(limit / columnBytes);
        const auto result = CopySlices(stream, pack, upper, device, target, columns);
        // Retry only to establish safe cleanup. Never free scratch still in use by the stream.
        if (result == PackResult::UNSYNCHRONIZED && aclrtSynchronizeStream(stream) != ACL_SUCCESS)
        {
            return false;
        }
        const auto released = aclrtFree(device);
        return result == PackResult::SUCCESS && released == ACL_SUCCESS;
    }

    bool TransferBatch(unsigned char* host, int64_t start, int64_t count, bool read) const
    {
        // Only tightly packed right-hand sides form one contiguous transfer.
        const int64_t step = ldb == n ? count : 1;
        const size_t bytes = elementBytes * n * step;
        for (int64_t j = 0; j < count; j += step)
        {
            auto* device = static_cast<unsigned char*>(b) + elementBytes * (start + j) * ldb;
            auto* buffer = host + elementBytes * j * n;
            const auto status = read ? aclrtMemcpy(buffer, bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST)
                                     : aclrtMemcpy(device, bytes, buffer, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
            if (status != ACL_SUCCESS)
            {
                return false;
            }
        }
        return true;
    }

    template <bool Complex>
    aclsolverStatus_t HostSolve(void* host, int* info, bool upper) const
    {
        auto* matrix = static_cast<unsigned char*>(host);
        const size_t columnBytes = elementBytes * n;
        // n*(n+1)/2 elements remain after packing. Keep pivots at their original offset.
        const int64_t capacity = std::min(HOST_BATCH, (n + 1) / 2);
        auto* batch = matrix + columnBytes * (n + 1 - capacity);
        auto* indices = pivots == nullptr ? nullptr : reinterpret_cast<int64_t*>(matrix + columnBytes * (n + 1));
        if (indices != nullptr &&
            aclrtMemcpy(indices, pivotBytes, pivots, pivotBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        const Column<double, Complex, Hermitian, const double*, double*, const int64_t*, PackedFactors<Complex>> rhs{
            {static_cast<const double*>(host), n, upper}, reinterpret_cast<double*>(batch), indices};
        if (indices != nullptr && !rhs.ValidPivots())
        {
            return WriteInfo(info, -PIVOTS, ACLSOLVER_STATUS_SUCCESS);
        }
        const unsigned int cores = nrhs < 8 ? 1 : std::thread::hardware_concurrency();
        HostTeam team(rhs, columnBytes / sizeof(double));
        for (int64_t j = 0; j < nrhs; j += capacity)
        {
            const int64_t count = std::min(capacity, nrhs - j);
            if (!TransferBatch(batch, j, count, true))
            {
                return ACLSOLVER_STATUS_EXECUTION_FAILED;
            }
            const unsigned int workers = HostWorkers(n, count, cores, Complex);
            team.Run(count, workers);
            if (!TransferBatch(batch, j, count, false))
            {
                return ACLSOLVER_STATUS_EXECUTION_FAILED;
            }
        }
        return WriteInfo(info, 0, ACLSOLVER_STATUS_SUCCESS);
    }

    template <class Launcher>
    aclsolverStatus_t Run(aclsolverHandle_t handle, void* host, size_t bytes, int* info, Launcher launch,
                          PackLaunch pack)
    {
        aclrtStream stream = nullptr;
        const auto status = GetExecutionStream(handle, info, stream);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        int bad = Plan();
        if (bad == 0 && !Empty())
        {
            bad = CheckBuffers(host, bytes, info);
        }
        if (bad == INFO)
        {
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        const bool upper = uplo == ACLSOLVER_FILL_MODE_UPPER;
        if (bad == 0 && !Empty() && !useHost)
        {
            (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            launch(stream, upper, complexData, n, nrhs, static_cast<const float*>(a), lda, pivots,
                   static_cast<float*>(b), ldb, info);
            return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ACLSOLVER_STATUS_SUCCESS
                                                                            : ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        // Blocking copies (including argument errors) must follow earlier work on this stream.
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        if (bad != 0)
        {
            return WriteInfo(info, -bad, Error(bad));
        }
        if (Empty())
        {
            return WriteInfo(info, 0, ACLSOLVER_STATUS_SUCCESS);
        }
        if (!ReadFactors(stream, pack, upper, host))
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        if constexpr (Hermitian)
        {
            return HostSolve<true>(host, info, upper);
        }
        return complexData ? HostSolve<true>(host, info, upper) : HostSolve<false>(host, info, upper);
    }
};
}  // namespace BunchKaufman
