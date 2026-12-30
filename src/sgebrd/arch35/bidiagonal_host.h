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
#include "cann_ops_solver.h"
#include "../../utils/gm_addr.h"
#include "../../sgesvda_strided_batched/arch35/gesvda_workspace.h"
#include <algorithm>
#include <vector>
#include <climits>
namespace BidiagonalHost
{
using Status = aclsolverStatus_t;
constexpr Status ok = ACLSOLVER_STATUS_SUCCESS, invalid = ACLSOLVER_STATUS_INVALID_VALUE;
inline GM_ADDR Address(const void* p) { return reinterpret_cast<GM_ADDR>(const_cast<void*>(p)); }
inline bool Device(const void* p)
{
    aclrtPtrAttributes a{};
    return p && aclrtPointerGetAttributes(p, &a) == ACL_SUCCESS && a.location.type == ACL_MEM_LOCATION_TYPE_DEVICE;
}
struct Span
{
    const void* ptr;
    uint64_t bytes;
};
inline bool Valid(std::initializer_list<Span> buffers)
{
    int device = -1;
    if (aclrtGetDevice(&device) != ACL_SUCCESS) return false;
    for (auto it = buffers.begin(); it != buffers.end(); ++it)
    {
        if (!it->bytes) continue;
        auto address = reinterpret_cast<uintptr_t>(it->ptr);
        aclrtPtrAttributes attr{};
        void* base = nullptr;
        size_t size = 0;
        if (!address || address % alignof(float) || it->bytes > UINTPTR_MAX - address ||
            aclrtPointerGetAttributes(it->ptr, &attr) != ACL_SUCCESS ||
            attr.location.type != ACL_MEM_LOCATION_TYPE_DEVICE || attr.location.id != device ||
            aclrtMemGetAddressRange(const_cast<void*>(it->ptr), &base, &size) != ACL_SUCCESS)
            return false;
        auto begin = reinterpret_cast<uintptr_t>(base);
        if (address < begin || address - begin > size || it->bytes > size - (address - begin)) return false;
        for (auto other = buffers.begin(); other != it; ++other)
        {
            auto start = reinterpret_cast<uintptr_t>(other->ptr);
            if (other->bytes && address < start + other->bytes && start < address + it->bytes) return false;
        }
    }
    return true;
}
inline Status LaunchStatus()
{
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ok : ACLSOLVER_STATUS_EXECUTION_FAILED;
}
template <class F>
Status Run(aclsolverHandle_t h, bool query, int* size, int count, int* info, F body)
{
    if (!h) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    if (query ? (!size || reinterpret_cast<uintptr_t>(size) % alignof(int) || Device(size)) : (count < 0 || !info))
        return invalid;
    try
    {
        auto status = body(false, nullptr);
        if (status != ok) return status;
        if (query)
        {
            return ok;
        }
        aclrtStream stream = nullptr;
        status = aclsolverGetStream(h, &stream);
        if (status != ok) return status;
        if (stream == nullptr) return invalid;
        return body(true, stream);
    }
    catch (Status error)
    {
        return error;
    }
    catch (const std::bad_alloc&)
    {
        return ACLSOLVER_STATUS_ALLOC_FAILED;
    }
    catch (...)
    {
        return ACLSOLVER_STATUS_INTERNAL_ERROR;
    }
}
template <class T>
void Copy(T* dst, const T* src, size_t len, aclrtMemcpyKind kind)
{
    if (len && aclrtMemcpy(dst, len * sizeof(T), src, len * sizeof(T), kind) != ACL_SUCCESS)
        throw ACLSOLVER_STATUS_EXECUTION_FAILED;
}
inline Status Finish(int* info, aclrtStream stream)
{
    if (!Valid({{info, sizeof(int)}})) return invalid;
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return ACLSOLVER_STATUS_EXECUTION_FAILED;
    int value = 0;
    Copy(info, &value, 1, ACL_MEMCPY_HOST_TO_DEVICE);
    return ok;
}
template <class T, class F>
Status Reduce(bool execute, int m, int n, T* a, int ld, float* d, float* e, T* q, T* p, int* info, aclrtStream stream,
              F launch)
{
    if (m < 0 || n < 0 || uint64_t(ld) * n > PTRDIFF_MAX / sizeof(T) || ld < std::max(1, m)) return invalid;
    if (!execute) return ok;
    int r = std::min(m, n);
    if (!r) return Finish(info, stream);
    if (!a || !d || (r > 1 && !e) || !q || !p) return invalid;
    if (!Valid({{a, (uint64_t(ld) * (n - 1) + m) * sizeof(T)},
                {d, r * sizeof(float)},
                {e, (r - 1) * sizeof(float)},
                {q, r * sizeof(T)},
                {p, r * sizeof(T)},
                {info, sizeof(int)}}))
        return invalid;
    launch(stream, Address(a), Address(d), Address(e), Address(q), Address(p), Address(info), m, n, ld);
    return LaunchStatus();
}
template <class T, class F>
Status Generate(bool execute, aclsolverSideMode_t side, int m, int n, int k, T* a, int ld, const T* tau, int* info,
                aclrtStream stream, F launch)
{
    bool left = side == ACLSOLVER_SIDE_LEFT;
    if ((!left && side != ACLSOLVER_SIDE_RIGHT) || m < 0 || n < 0 || k < 0 ||
        uint64_t(ld) * n > PTRDIFF_MAX / sizeof(T) || ld < std::max(1, m) ||
        (left ? (n > m || n < std::min(m, k)) : (m > n || m < std::min(n, k))))
        return invalid;
    if (!execute) return ok;
    if (!m || !n) return Finish(info, stream);
    if (!a || (k && !tau)) return invalid;
    if (!Valid({{a, (uint64_t(ld) * (n - 1) + m) * sizeof(T)},
                {tau, std::min({m, n, k}) * sizeof(T)},
                {info, sizeof(int)}}))
        return invalid;
    launch(stream, Address(a), Address(tau), Address(info), m, n, ld, k, !left);
    return LaunchStatus();
}
template <class T>
bool Layout(int ld, int rows, int cols, long long stride, int batches)
{
    return ld >= rows && stride >= 1LL * ld * cols && stride <= PTRDIFF_MAX / long(sizeof(T)) / std::max(1, batches);
}
template <class T>
bool ValidSvdLayout(aclsolverEigMode_t mode, int rank, int m, int n, int lda, long long sa, long long ss, int ldu,
                    long long su, int ldv, long long sv, int batches)
{
    if (mode != ACLSOLVER_EIG_MODE_VECTOR && mode != ACLSOLVER_EIG_MODE_NOVECTOR) return false;
    if (rank < 1 || rank > n || m < n || batches < 0) return false;
    if (!Layout<T>(lda, m, n, sa, batches) || !Layout<float>(rank, rank, 1, ss, batches)) return false;
    if (mode == ACLSOLVER_EIG_MODE_NOVECTOR) return true;
    return Layout<T>(ldu, m, rank, su, batches) && Layout<T>(ldv, n, rank, sv, batches);
}

template <class T>
bool ValidSvdPointers(const T* a, float* s, T* u, T* v, bool vectors, double* residual, T* work)
{
    if (!a || !s || !work || (vectors && (!u || !v))) return false;
    return reinterpret_cast<uintptr_t>(residual) % alignof(double) == 0 && !Device(residual);
}

template <class T, class F>
Status Svd(bool execute, aclsolverEigMode_t mode, int rank, int m, int n, const T* a, int lda, long long sa, float* s,
           long long ss, T* u, int ldu, long long su, T* v, int ldv, long long sv, int batches, double* residual,
           int* info, T* work, int capacity, int* query, aclrtStream stream, F launch)
{
    bool vectors = mode == ACLSOLVER_EIG_MODE_VECTOR;
    if (!ValidSvdLayout<T>(mode, rank, m, n, lda, sa, ss, ldu, su, ldv, sv, batches)) return invalid;

    constexpr int width = sizeof(T) / sizeof(float);
    int64_t matrices = (int64_t(m) + n) * n;
    int64_t required = batches ? matrices + (int64_t(n) + batches + width - 1) / width : 0;
    if (required > INT_MAX || (execute && capacity < required)) return invalid;
    const auto plan =
        GesvdaLayout::Make(batches ? matrices * width + n : 0, width, batches, query || !execute ? INT_MAX : capacity);
    required = batches ? (plan.errors + batches + width - 1) / width : 0;
    if (query) *query = static_cast<int>(required);
    if (!execute || !batches) return ok;
    if (!ValidSvdPointers(a, s, u, v, vectors, residual, work)) return invalid;
    if (!Valid({{a, (sa * (batches - 1) + int64_t(lda) * (n - 1) + m) * sizeof(T)},
                {s, (ss * (batches - 1) + rank) * sizeof(float)},
                {u, vectors ? (su * (batches - 1) + int64_t(ldu) * (rank - 1) + m) * sizeof(T) : 0},
                {v, vectors ? (sv * (batches - 1) + int64_t(ldv) * (rank - 1) + n) * sizeof(T) : 0},
                {work, required * sizeof(T)},
                {info, batches * sizeof(int)}}))
        return invalid;
    launch(stream, Address(a), Address(s), Address(u), Address(v), Address(work), Address(info), m, n, rank, lda, ldu,
           ldv, batches, vectors, residual != nullptr, sa, ss, su, sv, plan);
    if (LaunchStatus() != ok) return ACLSOLVER_STATUS_EXECUTION_FAILED;
    if (residual)
    {
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return ACLSOLVER_STATUS_EXECUTION_FAILED;
        std::vector<float> values(batches);
        Copy(values.data(), reinterpret_cast<float*>(work) + plan.errors, batches, ACL_MEMCPY_DEVICE_TO_HOST);
        std::copy(values.begin(), values.end(), residual);
    }
    return ok;
}
}  // namespace BidiagonalHost
