/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cann_ops_solver.h"

#include <climits>
#include <cstring>

#include "../../utils/aclsolver_params.h"
#include "../kernel/xhetrf_factor.hpp"
#include "../kernel/xhetrf_launch.h"

namespace
{
struct Plan
{
    size_t elementBytes = 0;
    size_t deviceMatrixBytes = 0;
    size_t pivotBytes = 0;
    size_t matrixBytes = 0;
    size_t hostBytes = 0;
    bool useHost = false;
};

bool IsHost(const void* ptr, size_t alignment)
{
    // As in ComplexSolver::HostOutput, ordinary Host memory can be unknown to the runtime.
    aclrtPtrAttributes attributes{};
    return ptr != nullptr && alignment != 0 && reinterpret_cast<uintptr_t>(ptr) % alignment == 0 &&
           (aclrtPointerGetAttributes(ptr, &attributes) != ACL_SUCCESS ||
            attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE);
}

bool DeviceSpan(const void* ptr, size_t bytes, size_t alignment)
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

bool Overlap(const void* first, size_t firstBytes, const void* second, size_t secondBytes)
{
    const auto a = reinterpret_cast<uintptr_t>(first);
    const auto b = reinterpret_cast<uintptr_t>(second);
    return a <= b ? b - a < firstBytes : a - b < secondBytes;
}

aclsolverStatus_t CheckEnvironment(aclsolverHandle_t handle)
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

// Shared validators return a one-based argument index excluding the handle, or zero on success.
// Only Reject negates the index when reporting it through Device info.
int MakePlan(aclsolverParams_t params, aclsolverFillMode_t uplo, int64_t n, aclsolverDataType_t type, int64_t lda,
             bool pivoting, aclsolverDataType_t computeType, Plan& plan)
{
    if (!AclsolverParams::IsValid(params))
    {
        return 1;
    }
    if (uplo != ACLSOLVER_FILL_MODE_LOWER && uplo != ACLSOLVER_FILL_MODE_UPPER)
    {
        return 2;
    }
    // Every possible one-based singular index must fit the int info output.
    if (n < 0 || n > INT_MAX)
    {
        return 3;
    }
    if (type != ACLSOLVER_C_32F && type != ACLSOLVER_C_64F)
    {
        return 4;
    }
    if (lda < 1 || lda < n)
    {
        return 6;
    }
    if (computeType != type)
    {
        return 8;
    }
    plan.useHost = type == ACLSOLVER_C_64F;
    plan.elementBytes = 2U * (plan.useHost ? sizeof(double) : sizeof(float));
    const size_t order = static_cast<size_t>(n);
    const size_t maxBytes = static_cast<size_t>(PTRDIFF_MAX);
    if (order != 0 && static_cast<size_t>(lda) > maxBytes / plan.elementBytes / order)
    {
        return 6;
    }
    plan.deviceMatrixBytes = order * static_cast<size_t>(lda) * plan.elementBytes;
    plan.pivotBytes = pivoting ? order * sizeof(int64_t) : 0;
    if (plan.useHost)
    {
        plan.matrixBytes = order * order * plan.elementBytes;
        if (plan.matrixBytes > maxBytes - plan.pivotBytes)
        {
            return 3;
        }
        plan.hostBytes = plan.matrixBytes + plan.pivotBytes;
    }
    return 0;
}

int InvalidBuffer(const Plan& plan, const void* a, const int64_t* ipiv, const void* host, size_t hostBytes,
                  const int* info)
{
    if ((a != nullptr && Overlap(a, plan.deviceMatrixBytes, info, sizeof(int))) ||
        (ipiv != nullptr && Overlap(ipiv, plan.pivotBytes, info, sizeof(int))))
    {
        return 13;
    }
    if (!DeviceSpan(a, plan.deviceMatrixBytes, plan.useHost ? alignof(double) : alignof(float)))
    {
        return 5;
    }
    if (ipiv != nullptr && (!DeviceSpan(ipiv, plan.pivotBytes, alignof(int64_t)) ||
                            Overlap(a, plan.deviceMatrixBytes, ipiv, plan.pivotBytes)))
    {
        return 7;
    }
    if (plan.useHost && !IsHost(host, alignof(double)))
    {
        return 11;
    }
    return hostBytes < plan.hostBytes ? 12 : 0;
}

aclsolverStatus_t GetExecutionStream(aclsolverHandle_t handle, int* info, aclrtStream& stream)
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

aclsolverStatus_t WriteInfo(int* info, int value, aclsolverStatus_t status)
{
    return aclrtMemcpy(info, sizeof(value), &value, sizeof(value), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS
               ? status
               : ACLSOLVER_STATUS_EXECUTION_FAILED;
}

aclsolverStatus_t Reject(int argument, int* info = nullptr, aclrtStream stream = nullptr)
{
    const auto status =
        argument == 4 || argument == 8 ? ACLSOLVER_STATUS_NOT_SUPPORTED : ACLSOLVER_STATUS_INVALID_VALUE;
    if (info == nullptr)
    {
        return status;
    }
    // Earlier operations on this stream may still be writing the same Device info.
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    return WriteInfo(info, -argument, status);
}

struct HostFactor
{
    const Plan& plan;
    bool upper;
    int64_t n;
    int64_t lda;
    void* a;
    void* host;

    // Do not read or overwrite the unselected triangle or the leading-dimension padding.
    bool Transfer(bool toHost) const
    {
        for (int64_t col = 0; col < n; ++col)
        {
            const int64_t first = upper ? 0 : col;
            const size_t bytes = static_cast<size_t>(upper ? col + 1 : n - col) * plan.elementBytes;
            auto* deviceColumn = static_cast<unsigned char*>(a) + (col * lda + first) * plan.elementBytes;
            auto* hostColumn = static_cast<unsigned char*>(host) + (col * n + first) * plan.elementBytes;
            const aclError status =
                toHost ? aclrtMemcpy(hostColumn, bytes, deviceColumn, bytes, ACL_MEMCPY_DEVICE_TO_HOST)
                       : aclrtMemcpy(deviceColumn, bytes, hostColumn, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
            if (status != ACL_SUCCESS)
            {
                return false;
            }
        }
        return true;
    }

    aclsolverStatus_t Run(int64_t* ipiv, int* info) const
    {
        if (!Transfer(true))
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        auto* pivots = ipiv == nullptr
                           ? nullptr
                           : reinterpret_cast<int64_t*>(static_cast<unsigned char*>(host) + plan.matrixBytes);
        const Xhetrf::Triangle<double, double*> matrix{static_cast<double*>(host), n, n, upper};
        const int result = matrix.Factor(pivots, 0, 1);
        if (!Transfer(false) || (ipiv != nullptr && aclrtMemcpy(ipiv, plan.pivotBytes, pivots, plan.pivotBytes,
                                                                ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS))
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        return WriteInfo(info, result, ACLSOLVER_STATUS_SUCCESS);
    }
};
}  // namespace

extern "C" aclsolverStatus_t aclsolverDnXhetrf_bufferSize(aclsolverHandle_t handle, aclsolverParams_t params,
                                                          aclsolverFillMode_t uplo, int64_t n,
                                                          aclsolverDataType_t dataTypeA, const void* A, int64_t lda,
                                                          const int64_t* ipiv, aclsolverDataType_t computeType,
                                                          size_t* workspaceInBytesOnDevice,
                                                          size_t* workspaceInBytesOnHost)
{
    (void)A;
    const auto status = CheckEnvironment(handle);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    Plan plan{};
    const int bad = MakePlan(params, uplo, n, dataTypeA, lda, ipiv != nullptr, computeType, plan);
    if (bad != 0)
    {
        return Reject(bad);
    }
    if (!IsHost(workspaceInBytesOnDevice, alignof(size_t)))
    {
        return Reject(9);
    }
    if (workspaceInBytesOnDevice == workspaceInBytesOnHost || !IsHost(workspaceInBytesOnHost, alignof(size_t)))
    {
        return Reject(10);
    }
    *workspaceInBytesOnDevice = 0;
    *workspaceInBytesOnHost = plan.hostBytes;
    return ACLSOLVER_STATUS_SUCCESS;
}

extern "C" aclsolverStatus_t aclsolverDnXhetrf(aclsolverHandle_t handle, aclsolverParams_t params,
                                               aclsolverFillMode_t uplo, int64_t n, aclsolverDataType_t dataTypeA,
                                               void* A, int64_t lda, int64_t* ipiv, aclsolverDataType_t computeType,
                                               void* bufferOnDevice, size_t workspaceInBytesOnDevice,
                                               void* bufferOnHost, size_t workspaceInBytesOnHost, int* info)
{
    (void)bufferOnDevice;
    (void)workspaceInBytesOnDevice;
    aclrtStream stream = nullptr;
    const auto status = GetExecutionStream(handle, info, stream);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    Plan plan{};
    int bad = MakePlan(params, uplo, n, dataTypeA, lda, ipiv != nullptr, computeType, plan);
    if (bad == 0 && n != 0)
    {
        bad = InvalidBuffer(plan, A, ipiv, bufferOnHost, workspaceInBytesOnHost, info);
    }
    if (bad != 0)
    {
        // An aliased info is not a safe destination for an argument error.
        return Reject(bad, bad == 13 ? nullptr : info, stream);
    }
    const bool upper = uplo == ACLSOLVER_FILL_MODE_UPPER;
    if (n != 0 && !plan.useHost)
    {
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        Xhetrf::Launch(stream, upper, n, static_cast<float*>(A), lda, ipiv, info);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ACLSOLVER_STATUS_SUCCESS
                                                                        : ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    // Blocking copies must observe all work already submitted to this particular handle stream.
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    if (n == 0)
    {
        return WriteInfo(info, 0, ACLSOLVER_STATUS_SUCCESS);
    }
    const HostFactor factor{plan, upper, n, lda, A, bufferOnHost};
    return factor.Run(ipiv, info);
}
