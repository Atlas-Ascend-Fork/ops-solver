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

#include <cstdint>
#include <cstring>

#include "cann_ops_solver.h"

namespace FormQ
{
inline bool IsHost(const void* ptr, size_t alignment)
{
    // As in ComplexSolver::HostOutput, ordinary Host memory can be unknown to the runtime.
    aclrtPtrAttributes attributes{};
    return ptr != nullptr && alignment != 0 && reinterpret_cast<uintptr_t>(ptr) % alignment == 0 &&
           (aclrtPointerGetAttributes(ptr, &attributes) != ACL_SUCCESS ||
            attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE);
}

inline bool OnCurrentDevice(const void* ptr)
{
    aclrtPtrAttributes attributes{};
    int device = -1;
    return aclrtPointerGetAttributes(ptr, &attributes) == ACL_SUCCESS &&
           attributes.location.type == ACL_MEM_LOCATION_TYPE_DEVICE && aclrtGetDevice(&device) == ACL_SUCCESS &&
           static_cast<int>(attributes.location.id) == device;
}

inline bool DeviceSpan(const void* ptr, size_t bytes, size_t alignment)
{
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    if (ptr == nullptr || alignment == 0 || address % alignment != 0 || bytes > UINTPTR_MAX - address ||
        !OnCurrentDevice(ptr))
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

inline int RequiredElements(int n) { return n > 1 ? n - 1 : 0; }

// Return one-based argument indices excluding the handle, as reported by devInfo.
template <class T>
inline int CheckShape(aclsolverFillMode_t uplo, int n, int lda)
{
    if (uplo != ACLSOLVER_FILL_MODE_LOWER && uplo != ACLSOLVER_FILL_MODE_UPPER)
    {
        return 1;
    }
    if (n < 0)
    {
        return 2;
    }
    if (lda < 1 || lda < n || (n != 0 && static_cast<size_t>(lda) > PTRDIFF_MAX / sizeof(T) / n))
    {
        return 4;
    }
    return 0;
}

template <class T>
inline aclsolverStatus_t Query(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int lda, int* lwork)
{
    const auto status = CheckEnvironment(handle);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    if (CheckShape<T>(uplo, n, lda) != 0 || !IsHost(lwork, alignof(int)))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    *lwork = RequiredElements(n);
    return ACLSOLVER_STATUS_SUCCESS;
}

inline bool OverlapsInfo(const void* ptr, size_t bytes, const int* info)
{
    return ptr != nullptr && bytes != 0 && Overlap(ptr, bytes, info, sizeof(int));
}

template <class T>
inline int CheckVectorBuffers(int n, const T* a, size_t matrixBytes, const T* tau, const T* work, int lwork,
                              size_t workBytes)
{
    const size_t vectorBytes = RequiredElements(n) * sizeof(T);
    if (n > 1 && (!DeviceSpan(tau, vectorBytes, alignof(T)) || Overlap(a, matrixBytes, tau, vectorBytes)))
    {
        return 5;
    }
    if (lwork < RequiredElements(n))
    {
        return 7;
    }
    if (n > 1 && (!DeviceSpan(work, workBytes, alignof(T)) || Overlap(a, matrixBytes, work, workBytes) ||
                  Overlap(tau, vectorBytes, work, workBytes)))
    {
        return 6;
    }
    return 0;
}

template <class T>
inline int CheckBuffers(int n, T* a, int lda, const T* tau, T* work, int lwork, int* info)
{
    const size_t matrixBytes = static_cast<size_t>(lda) * n * sizeof(T);
    const size_t vectorBytes = RequiredElements(n) * sizeof(T);
    const size_t workBytes = n > 1 && lwork > 0 ? static_cast<size_t>(lwork) * sizeof(T) : 0;
    if (OverlapsInfo(a, matrixBytes, info) || OverlapsInfo(tau, vectorBytes, info) ||
        OverlapsInfo(work, workBytes, info))
    {
        return 8;
    }
    if (n > 0 && !DeviceSpan(a, matrixBytes, alignof(T)))
    {
        return 3;
    }
    return CheckVectorBuffers(n, a, matrixBytes, tau, work, lwork, workBytes);
}

inline aclsolverStatus_t WriteInfo(aclrtStream stream, int* info, int bad)
{
    // A previous operation on this stream may still be writing info.
    const int value = -bad;
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
        aclrtMemcpy(info, sizeof(value), &value, sizeof(value), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    return bad == 0 ? ACLSOLVER_STATUS_SUCCESS : ACLSOLVER_STATUS_INVALID_VALUE;
}

template <class T, class Launcher>
inline aclsolverStatus_t Run(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, T* a, int lda, const T* tau,
                             T* work, int lwork, int* info, Launcher launch)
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
    aclrtStream stream = nullptr;
    const auto streamStatus = aclsolverGetStream(handle, &stream);
    if (streamStatus != ACLSOLVER_STATUS_SUCCESS)
    {
        return streamStatus;
    }
    if (stream == nullptr)
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    int bad = CheckShape<T>(uplo, n, lda);
    if (bad == 0)
    {
        bad = CheckBuffers(n, a, lda, tau, work, lwork, info);
    }
    if (bad == 8)
    {
        // An aliased info cannot safely receive an argument error.
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    if (bad != 0 || n == 0)
    {
        return WriteInfo(stream, info, bad);
    }

    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    launch(stream, uplo == ACLSOLVER_FILL_MODE_UPPER, n, reinterpret_cast<float*>(a), lda,
           reinterpret_cast<const float*>(tau), reinterpret_cast<float*>(work), info);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ACLSOLVER_STATUS_SUCCESS
                                                                    : ACLSOLVER_STATUS_EXECUTION_FAILED;
}
}  // namespace FormQ
