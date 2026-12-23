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
#include <climits>
#include <cstdint>
#include <map>
#include <new>
#include <vector>

#include "aclsolver_handle_internal.h"
#include "cann_ops_solver.h"

extern "C" void real_lu_fill_info_do(void *info, int count, int value, aclrtStream stream);
extern "C" void real_lu_factor_do(void *a, int m, int n, int lda, void *piv, void *info, aclrtStream stream);
extern "C" void real_lu_thin_factor_do(void *a, void *workspace, int m, int n, int lda, void *piv, void *info,
                                       aclrtStream stream);
extern "C" void real_lu_inverse_do(const void *a, const void *c, const void *piv, void *info, int n, int lda, int ldc,
                                   int batch, bool arrays, bool factor, aclrtStream stream);
extern "C" void real_lu_copy_do(const void *src, void *dst, const void *info, int n, int lda, aclrtStream stream);
extern "C" void real_lu_small_do(const void *a, void *c, const void *piv, void *info, int n, int batch, bool factor,
                                 bool identityPivots, aclrtStream stream);
extern "C" void real_lu_finite_do(const void *a, void *flags, int m, int n, int lda, int batch, bool arrays, int blocks,
                                  aclrtStream stream);
extern "C" int real_lu_vector_cores();
extern "C" int real_lu_cube_cores();
extern "C" int real_lu_blocked_factor_do(void *a, void *workspace, void *piv, void *info, int m, int n, int lda,
                                         aclrtStream stream);
extern "C" int real_lu_gemm_do(const void *a, const void *b, void *c, const void *info, int pitch, int rows,
                               int columns, int depth, int64_t matrixStride, int batch, int64_t offsetA,
                               int64_t offsetB, int64_t offsetC, bool transposeB, aclrtStream stream);
extern "C" int real_lu_blocked_inverse_do(const void *a, const void *c, const void *piv, void *info, void *workspace,
                                          int n, int lda, int ldc, int batch, bool arrays, bool identityPivots,
                                          aclrtStream stream);

namespace real_lu
{
inline aclrtStream Stream(aclsolverHandle_t handle) { return static_cast<_aclsolver_handle *>(handle)->stream; }
// handle 判空 + GetStream 返回值校验 + 空流判空（issue #810/#811，检视 #665）：显式走
// aclsolverGetStream 以区分"未绑定流"（INVALID_VALUE）与"流查询失败"（透传底层错误码），
// 对齐 sgetrs/cgeqrf 家族双段守卫口径；bufferSize 查询类入口不消费流，不接入本守卫。
// 消费流的入口统一调用本 helper 后再使用 Stream(handle)，供 kernel 下发使用。
inline aclsolverStatus_t GuardStream(aclsolverHandle_t handle, aclrtStream &stream)
{
    if (handle == nullptr)
    {
        return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    }
    const aclsolverStatus_t streamRet = aclsolverGetStream(handle, &stream);
    if (streamRet != ACLSOLVER_STATUS_SUCCESS)
    {
        return streamRet;
    }
    if (stream == nullptr)
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
inline bool Device(const void *pointer)
{
    if (pointer == nullptr)
    {
        return false;
    }
    aclrtPtrAttributes attr{};
    return aclrtPointerGetAttributes(pointer, &attr) == ACL_SUCCESS &&
           attr.location.type == ACL_MEM_LOCATION_TYPE_DEVICE;
}
inline aclsolverStatus_t Launched()
{
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ACLSOLVER_STATUS_SUCCESS
                                                                    : ACLSOLVER_STATUS_EXECUTION_FAILED;
}
inline aclsolverStatus_t Invalid(aclsolverHandle_t handle, int *info, int count, int argument)
{
    if (count > 0 && reinterpret_cast<uintptr_t>(info) % alignof(int) == 0 && Device(info))
    {
        void *base = nullptr;
        size_t length = 0;
        auto offset = reinterpret_cast<uintptr_t>(info);
        if (aclrtMemGetAddressRange(info, &base, &length) == ACL_SUCCESS && offset >= reinterpret_cast<uintptr_t>(base))
        {
            offset -= reinterpret_cast<uintptr_t>(base);
            if (offset <= length && static_cast<size_t>(count) * sizeof(int) <= length - offset)
            {
                real_lu_fill_info_do(info, count, -argument, Stream(handle));
            }
        }
    }
    return ACLSOLVER_STATUS_INVALID_VALUE;
}
inline bool Overlap(const void *a, size_t aBytes, const void *b, size_t bBytes)
{
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < aBytes : x - y < bBytes;
}
class Ranges
{
   public:
    bool Fits(const void *pointer, size_t bytes)
    {
        uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
        if (pointer == nullptr || bytes > UINTPTR_MAX - address)
        {
            return false;
        }
        auto upper = ranges.upper_bound(address);
        if (upper != ranges.begin())
        {
            auto previous = std::prev(upper);
            if (address < previous->second && bytes <= previous->second - address)
            {
                return true;
            }
        }
        void *base = nullptr;
        size_t length = 0;
        if (!Device(pointer) || aclrtMemGetAddressRange(const_cast<void *>(pointer), &base, &length) != ACL_SUCCESS)
        {
            return false;
        }
        uintptr_t first = reinterpret_cast<uintptr_t>(base);
        if (length > UINTPTR_MAX - first || address < first || bytes > first + length - address)
        {
            return false;
        }
        try
        {
            ranges[first] = first + length;
        }
        catch (const std::bad_alloc &)
        {
            // Memoization cache is best-effort; pointer range validity is already verified.
        }
        return true;
    }

   private:
    std::map<uintptr_t, uintptr_t> ranges;
};
inline bool InfoFits(int *info, int count)
{
    Ranges ranges;
    return reinterpret_cast<uintptr_t>(info) % alignof(int) == 0 &&
           ranges.Fits(info, static_cast<size_t>(count) * sizeof(int));
}
inline aclsolverStatus_t EmptyInfo(aclsolverHandle_t handle, int *info, int count)
{
    if (!InfoFits(info, count))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    real_lu_fill_info_do(info, count, 0, Stream(handle));
    return Launched();
}
struct ProtectedView
{
    const void *data;
    size_t bytes;
    int argument;
};
inline bool AlignedFits(Ranges &ranges, const void *pointer, size_t bytes, size_t alignment)
{
    return alignment != 0 && reinterpret_cast<uintptr_t>(pointer) % alignment == 0 && ranges.Fits(pointer, bytes);
}
inline aclsolverStatus_t CheckViewOverlaps(aclsolverHandle_t handle, int *info, int count,
                                           const ProtectedView (&views)[4])
{
    for (int i = 0; i < 4; ++i)
    {
        for (int j = i + 1; j < 4; ++j)
        {
            if (views[i].bytes && views[j].bytes &&
                Overlap(views[i].data, views[i].bytes, views[j].data, views[j].bytes))
            {
                if (j == 3)
                {
                    return ACLSOLVER_STATUS_INVALID_VALUE;
                }
                return Invalid(handle, info, count, views[j].argument);
            }
        }
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

#if defined(REAL_LU_REGISTER_LAYOUT_950)
inline bool FullLocalFits950(int m, int n)
{
    // Match real_lu_factor_kernel's matrix, scratch, pivot and two stubs.
    int64_t stride = (static_cast<int64_t>(m) + 63) / 64 * 64;
    int64_t steps = (static_cast<int64_t>(std::min(m, n)) + 7) / 8 * 8;
    int64_t bytes = (stride * (static_cast<int64_t>(n) + 1) + steps + 16) * sizeof(float);
    return bytes <= 237568;
}
#endif
// legacy 分块谓词：m > 8192 的入口放行口径（issue #1467）。中英文档/Host UT 桩/
// 设备 adapter 守卫三方均按本谓词描述（n >= 64）；950 tall 分支（n∈[8,64)）仅参与
// m <= 8192 的内部分发（LaunchFactor / FactorWorkspace），入口放行不含该分支——
// tall 形状尚无设备级数值覆盖，按文档契约在入口拒绝。
inline bool BlockedFactorLegacy(int m, int n)
{
    return m >= 64 && n >= 64 && ((static_cast<int64_t>(m) + 7) / 8 * 8) * n > 32768;
}
inline bool BlockedFactor(int m, int n)
{
#if defined(REAL_LU_REGISTER_LAYOUT_950)
    bool tall = m >= 64 && n >= 8 && n < 64 && ((static_cast<int64_t>(m) + 7) / 8 * 8) * n > 32768 &&
                !FullLocalFits950(m, n);
    return BlockedFactorLegacy(m, n) || tall;
#else
    return BlockedFactorLegacy(m, n);
#endif
}
// 分块链路各 kernel 的 m 线性常驻 UB 容量口径（issue #1493）：pack 核单份
// Align(pitch)（real_lu_pack_factor_kernel）；panel 核 column+scratch 两份
// AlignUp64(m) 加 pivot/result 固定项（real_lu_panel_kernel 的 FactorPanel，
// inLocal=true 时总占用即 host PanelWidth 的 panelBytes 公式，恒小于本式；
// inLocal=false 时本式即全部常驻占用）；unpack 核 plain 单份 Align(m)、
// 950 deferred（piv 非空时启用，real_lu_unpack_factor_kernel）三份 AlignUp64(m)
// 加 pivot/end 两份 Align(steps)——plain 占用恒小于 deferred 式，统一按 deferred
// 口径校验。每核 UB 预算：950 = 253952 - 16384（VF 栈，CMake REAL_LU_VF_STACK_BYTES）
// = 237568，与 real_lu_blocked_kernel.cpp 的 PANEL_950_LOCAL_BYTES 同口径；
// 其余 SoC = 192KiB，与仓内 C220 各 InitBufPool 口径一致。超限形状在
// bufferSize/exec 两入口同步拒绝，与文档 / Host UT 桩 / 设备 adapter 三方同口径。
inline bool BlockedCapacityFits(int m, int n)
{
#if defined(REAL_LU_REGISTER_LAYOUT_950)
    constexpr int64_t budget = 237568;
#else
    constexpr int64_t budget = 196608;
#endif
    const int64_t stride = (static_cast<int64_t>(m) + 63) / 64 * 64;
    const int64_t pitch = ((static_cast<int64_t>(m) + 127) / 128 * 128 + 128 + 7) / 8 * 8;
    if (pitch * static_cast<int64_t>(sizeof(float)) > budget ||
        (stride * 2) * static_cast<int64_t>(sizeof(float)) + 576 > budget)
    {
        return false;
    }
#if defined(REAL_LU_REGISTER_LAYOUT_950)
    const int64_t steps = std::min(static_cast<int64_t>(m), static_cast<int64_t>(n));
    const int64_t unpackBytes =
        (stride * 3 + (steps + 7) / 8 * 8 + ((steps + 7) / 8 + 7) / 8 * 8) * static_cast<int64_t>(sizeof(float));
#else
    // 非 950 走 real_lu_factor_subtract_kernel（negative==nullptr 路径）：columnCapacity =
    // min(32, floatsPerBuffer / Align8(m - width)) 须 ≥1（floatsPerBuffer=16384），首个
    // Update 处 stride 最大（此时 PanelWidth 退化为 8）→ Align8(m-8) ≤ 16384 → m ≤ 16392，
    // 否则 Subtract 返回 -1 使 exec 同步 EXECUTION_FAILED 而 bufferSize 仍报成功。
    if (m > 16392)
    {
        return false;
    }
    const int64_t unpackBytes = ((static_cast<int64_t>(m) + 7) / 8 * 8) * static_cast<int64_t>(sizeof(float));
#endif
    return unpackBytes <= budget;
}
inline bool ThinFactor(int m, int n) { return m <= 32 && n > 128 && n > m; }
inline int FactorWorkspace(int m, int n)
{
    int64_t size = ((static_cast<int64_t>(m) + 7) / 8 * 8) * n;
    if (BlockedFactor(m, n))
    {
        int64_t pitch = (static_cast<int64_t>(m) + 127) / 128 * 128 + 128;
        int64_t columns = (static_cast<int64_t>(n) + 127) / 128 * 128 + 128;
        size = 2 * pitch * columns + (static_cast<int64_t>(std::min(m, n)) + 7) / 8 * 8;
    }
    return size > INT_MAX ? -1 : static_cast<int>(size);
}
inline bool BlockedInverse(int n) { return n > 32; }
inline int InverseWorkspace(int n)
{
    int64_t size = static_cast<int64_t>(n) * n;
    if (BlockedInverse(n))
    {
        int64_t pitch = (static_cast<int64_t>(n) + 63) / 64 * 64;
        size = 5 * pitch * pitch + (pitch / 64 + 7) / 8 * 8;
    }
    return size > INT_MAX ? -1 : static_cast<int>(size);
}
inline int InverseBatchChunk(int n, int batch)
{
    if (n <= 0 || batch <= 0)
    {
        return 0;
    }
    constexpr size_t limit = 2UL * 1024 * 1024 * 1024;
    const int workspace = InverseWorkspace(n);
    if (workspace <= 0)
    {
        return 0;
    }
    size_t perMatrix = static_cast<size_t>(workspace) * sizeof(float);
    if (perMatrix == 0)
    {
        return 0;
    }
    return std::min<size_t>(batch, std::max<size_t>(1, limit / perMatrix));
}
inline aclsolverStatus_t ContextWorkspace(aclsolverHandle_t handle, _real_lu_workspace *&cache)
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
    // handle 非空已于函数首行 (L248) 校验并返回 ACLSOLVER_STATUS_HANDLE_IS_NULLPTR，此处可直接转换
    auto *internal = static_cast<_aclsolver_handle *>(handle);
    cache = nullptr;
    for (auto &slot : internal->realLuWorkspaces)
    {
        if (slot.context == context)
        {
            cache = &slot;
        }
    }
    if (cache == nullptr)
    {
        try
        {
            internal->realLuWorkspaces.push_back({context});
        }
        catch (const std::bad_alloc &)
        {
            return ACLSOLVER_STATUS_ALLOC_FAILED;
        }
        cache = &internal->realLuWorkspaces.back();
    }
    return RealLuDrainValidation(*cache);
}
class Metadata
{
   public:
    Metadata(aclsolverHandle_t handle, size_t bytes) : stream(handle != nullptr ? Stream(handle) : nullptr)
    {
        ready = ContextWorkspace(handle, cache);
        if (ready == ACLSOLVER_STATUS_SUCCESS)
        {
            status = aclrtMallocHost(&data, bytes);
        }
    }
    ~Metadata()
    {
        // 防御性判空：ContextWorkspace 失败时 cache 为空，析构失败分支不得写滞留槽
        // （issue #1196；当前构造不变量下不可达，仅消除异常路径的空指针写）。
        if (data != nullptr && aclrtFreeHost(data) != ACL_SUCCESS && cache != nullptr)
        {
            cache->validationHost = data;
        }
    }
    aclsolverStatus_t Sync(aclError copy, void *flags = nullptr)
    {
        // 防御性判空：cache 为空说明 ContextWorkspace 未成功，无滞留槽可写（issue #1193）。
        if (cache == nullptr)
        {
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        // A failed synchronization does not prove that an asynchronous copy
        // or the finite-check kernel has stopped accessing these buffers.
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
        {
            cache->validationStream = stream;
            cache->validationPending = true;
            cache->validationHost = data;
            cache->validationFlags = flags;
            data = nullptr;
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        if (flags != nullptr && aclrtFree(flags) != ACL_SUCCESS)
        {
            cache->validationFlags = flags;
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        return copy == ACL_SUCCESS ? ACLSOLVER_STATUS_SUCCESS : ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    Metadata(const Metadata &) = delete;
    Metadata &operator=(const Metadata &) = delete;
    void *data = nullptr;
    aclError status = ACL_SUCCESS;
    aclsolverStatus_t ready = ACLSOLVER_STATUS_SUCCESS;

   private:
    _real_lu_workspace *cache = nullptr;
    aclrtStream stream = nullptr;
};
inline aclsolverStatus_t ScratchBeforeValidation(aclsolverHandle_t handle, _real_lu_workspace *&cache)
{
    auto ready = ContextWorkspace(handle, cache);
    if (ready != ACLSOLVER_STATUS_SUCCESS)
    {
        return ready;
    }
    if (cache->untracked)
    {
        if (aclrtSynchronizeStream(cache->pendingStream) != ACL_SUCCESS)
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        cache->untracked = false;
        cache->recorded = false;
        cache->pendingStream = nullptr;
    }
    if (cache->recorded && aclrtStreamWaitEvent(Stream(handle), cache->completion) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
// Call only after the validation prefix synchronized the caller stream. Its
// preceding event wait also completed any earlier use in a different stream.
inline aclsolverStatus_t ScratchAfterValidation(_real_lu_workspace &cache, size_t bytes)
{
    if (cache.completion == nullptr && aclrtCreateEvent(&cache.completion) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    if (cache.data != nullptr && cache.capacity < bytes)
    {
        if (aclrtFree(cache.data) != ACL_SUCCESS)
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        cache.data = nullptr;
        cache.capacity = 0;
    }
    if (cache.data == nullptr)
    {
        if (aclrtMalloc(&cache.data, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return ACLSOLVER_STATUS_ALLOC_FAILED;
        }
        cache.capacity = bytes;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
inline aclsolverStatus_t ScratchFinished(aclsolverHandle_t handle, _real_lu_workspace &cache)
{
    if (aclrtRecordEvent(cache.completion, Stream(handle)) != ACL_SUCCESS)
    {
        cache.pendingStream = Stream(handle);
        cache.untracked = aclrtSynchronizeStream(cache.pendingStream) != ACL_SUCCESS;
        if (!cache.untracked)
        {
            cache.recorded = false;
            cache.pendingStream = nullptr;
        }
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    cache.recorded = true;
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace real_lu
