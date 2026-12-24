/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 复数 Cholesky 五接口（Cpotrf/Cpotri/Cpotrs/CpotrfBatched/CpotrsBatched）数据缓冲的
// 设备归属与容量校验（issue #1212）。仅 Host 侧使用：依赖 ACLRT 查询与 ComplexSolver
// 家族口径，不得被设备侧翻译单元包含（cholesky.h 会被 cholesky_device.h 引入）。

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <new>

#include "../complex_solver_host.h"
#include "../host_common.h"
#include "cholesky.h"

namespace Cholesky
{
// 列主序数据缓冲的逻辑足迹（列数 × leading dimension × 元素大小）：列数为 0 的缓冲不产生
// 设备访存、足迹按 0 跳过校验；leading dimension 非正与乘法溢出按 SIZE_MAX 饱和，交由
// DeviceSpan 拒绝（对齐 complex_qr Host Footprint 与实数 batched 家族 footprint 口径）。
inline uint64_t DataFootprint(uint64_t columns, int leading)
{
    if (columns == 0)
    {
        return 0;
    }
    if (leading <= 0)
    {
        return SIZE_MAX;
    }
    const uint64_t rows = static_cast<uint64_t>(leading);
    return columns > SIZE_MAX / sizeof(aclsolverFloatComplex) / rows ? SIZE_MAX
                                                                     : columns * rows * sizeof(aclsolverFloatComplex);
}

// 单矩阵数据缓冲设备归属与容量校验（issue #1212，对齐复数 QR CheckDataSpans 家族口径）：
// kernel 按设备地址语义访存数据缓冲，Host 指针或容量不足须在 kernel 下发前拒绝。pointer
// 为空或足迹为 0 的视图不产生访存、直接放行；失败返回 DeviceSpan 原码（INVALID_VALUE /
// INTERNAL_ERROR），由调用方在下发前透传。
inline aclsolverStatus_t CheckDataSpan(const void* pointer, uint64_t bytes, const char* op, int argument)
{
    if (!pointer || bytes == 0)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    return ComplexSolver::DeviceSpan(pointer, bytes, alignof(aclsolverFloatComplex), op, argument);
}

// Cpotrf/Cpotri 单矩阵入口的 A/work 统一校验（issue #1212，对齐复数 QR CheckDataSpans 家族口径）：
// A 按列主序足迹 n×lda，work 按 bufferSize 查询值字节计（inverse 取 InverseWorkspace、分解取
// FactorWorkspace，与 kernel 实际访存一致）；任一失败返回原码，全过返回 SUCCESS。独立成函数
// 保持入口圈复杂度增量在阈值内（同 !201 整改口径）。
inline aclsolverStatus_t CheckSingleMatrixSpans(const void* a, int n, int lda, const void* work, bool inverse)
{
    const char* op = inverse ? "aclsolverCpotri" : "aclsolverCpotrf";
    auto spanA = CheckDataSpan(a, DataFootprint(n, lda), op, 3);
    if (spanA != ACLSOLVER_STATUS_SUCCESS)
    {
        return spanA;
    }
    auto workBytes =
        static_cast<uint64_t>(inverse ? InverseWorkspace(n) : FactorWorkspace(n)) * sizeof(aclsolverFloatComplex);
    return CheckDataSpan(work, workBytes, op, 5);
}

// 批量入口 info 表设备范围守卫（issue #1212 收敛入口函数规模）：Finish 预写 info[0]，
// batch>0 时后续 Factor/Solve 路径按 batch 全量写 info，故 count 按 max(batch,1) 计；
// info 为空放行（由后续 Finish/入参校验兜底），失败返回 DeviceSpan 原码（对齐实数
// spotrfBatched 的 CheckInfoSpan 与复数单矩阵 #670 口径）。
inline aclsolverStatus_t CheckInfoTableSpan(int* info, int batch, const char* op, int argument)
{
    if (!info)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    return ComplexSolver::DeviceSpan(info, static_cast<uint64_t>(batch > 0 ? batch : 1) * sizeof(int), alignof(int), op,
                                     argument);
}

// 批量指针数组视图（issue #1212）：array 为指针表本身，argument 为指针表归参序号（与各入口
// FactorArg/SolveArg 的编号一致），footprint 为元素矩阵逻辑足迹字节数（DataFootprint 口径；
// 0 表示该视图缺省、跳过容量层）。
struct BatchedPointerView
{
    const void* array;
    int argument;
    uint64_t footprint;
};

// 指针表下载（issue #1212，对齐 ReadPointerArrays 口径）：缓冲先清零防部分下载失败时
// 残留值参与比对；仅在至少一次异步拷贝成功入队后同步 stream，若同步失败则置空 *slots
// 滞留仍在途 D2H DMA 的 pinned Host 缓冲以防 UAF（对齐 #958 口径）；失败属执行层
// 故障返回 EXECUTION_FAILED，成功经 slots 带回下载结果。
inline aclsolverStatus_t DownloadPointerArrays(const BatchedPointerView* views, size_t viewCount, int batch,
                                               aclrtStream stream, const char* op, uint64_t** slots)
{
    const size_t pointerBytes = static_cast<size_t>(batch) * sizeof(uint64_t);
    if (aclrtMallocHost(reinterpret_cast<void**>(slots), pointerBytes * viewCount) != ACL_SUCCESS)
    {
        OP_LOGE(op, "pointer metadata allocation failed");
        return ACLSOLVER_STATUS_ALLOC_FAILED;
    }
    std::fill_n(*slots, pointerBytes * viewCount / sizeof(uint64_t), 0U);
    aclError copy = ACL_SUCCESS;
    bool enqueued = false;
    for (size_t v = 0; copy == ACL_SUCCESS && v < viewCount; ++v)
    {
        copy = aclrtMemcpyAsync(*slots + static_cast<size_t>(v) * batch, pointerBytes, views[v].array, pointerBytes,
                                ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (copy == ACL_SUCCESS)
        {
            enqueued = true;
        }
    }
    const aclError sync = enqueued ? aclrtSynchronizeStream(stream) : ACL_SUCCESS;
    if (copy != ACL_SUCCESS || sync != ACL_SUCCESS)
    {
        OP_LOGE(op, "pointer metadata copy/sync failed: %d/%d", copy, sync);
        if (enqueued && sync != ACL_SUCCESS)
        {
            *slots = nullptr;
        }
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

// 非空槽容量层校验（issue #1212，对齐复数 LU MatrixAllocation 家族口径）：按逻辑足迹校验
// 元素矩阵的设备归属与容量；空槽维持现状放行（Device 侧按 info 负值语义逐矩阵回写）；
// 矩阵足迹重叠校验后续对齐 #1181 全量口径，本轮不做。元数据缓存分配失败由调用方按
// ALLOC_FAILED 归类。
inline aclsolverStatus_t CheckPointerSlotCapacities(const uint64_t* slots, const BatchedPointerView* views,
                                                    size_t viewCount, int batch, const char* op)
{
    std::map<uintptr_t, size_t> allocations;
    for (size_t v = 0; v < viewCount; ++v)
    {
        if (views[v].footprint == 0)
        {
            continue;
        }
        const uint64_t* view = slots + static_cast<size_t>(v) * batch;
        for (int i = 0; i < batch; ++i)
        {
            if (view[i] != 0)
            {
                auto status =
                    ComplexSolver::MatrixAllocation(view[i], views[v].footprint, allocations, op, views[v].argument);
                if (status != ACLSOLVER_STATUS_SUCCESS)
                {
                    return status;
                }
            }
        }
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

// 批量指针数组防御校验（issue #1212，对齐实数 batched 家族 CheckBatchedArrays 与复数 LU
// ReadPointerArrays/MatrixAllocation 家族口径）：先按 batch*8 字节校验指针表本身的设备归属
// 与容量（kernel 把指针表当 uint64_t 设备地址表读取），再下载全部元素，对非空槽按逻辑足迹
// 做容量层校验。校验失败原码透传（Host 指针/容量不足为 INVALID_VALUE），不再下发 kernel。
inline aclsolverStatus_t CheckBatchedArraySpans(const BatchedPointerView* views, size_t viewCount, int batch,
                                                aclrtStream stream, const char* op)
{
    for (size_t v = 0; v < viewCount; ++v)
    {
        auto span = ComplexSolver::DeviceSpan(views[v].array, static_cast<uint64_t>(batch) * sizeof(uint64_t),
                                              alignof(uint64_t), op, views[v].argument);
        if (span != ACLSOLVER_STATUS_SUCCESS)
        {
            return span;
        }
    }
    uint64_t* slots = nullptr;
    auto status = DownloadPointerArrays(views, viewCount, batch, stream, op, &slots);
    if (status == ACLSOLVER_STATUS_SUCCESS)
    {
        try
        {
            status = CheckPointerSlotCapacities(slots, views, viewCount, batch, op);
        }
        catch (const std::bad_alloc&)
        {
            OP_LOGE(op, "matrix metadata allocation failed");
            status = ACLSOLVER_STATUS_ALLOC_FAILED;
        }
    }
    if (slots != nullptr && aclrtFreeHost(slots) != ACL_SUCCESS)
    {
        // 释放失败只记日志、不覆盖已确定的业务错误码（issue #310 口径）。
        OP_LOGE(op, "pointer metadata release failed");
    }
    return status;
}

// 批量入口守卫统一入口（issue #1212）：先取流（守卫口径与 AcquireScratch 一致：未绑定流
// 拒绝、GetStream 失败透传，错误话术对齐 cpotrf 单矩阵），再对指针表视图做设备归属与容量
// 校验（kernel 下发前拒绝，失败原码透传）。封装为单一入口压缩两个批量入口函数规模，并
// 避免同构守卫块重复（CodeCheck 重复代码口径）。
inline aclsolverStatus_t CheckBatchedSpans(aclsolverHandle_t handle, aclrtStream& stream,
                                           const BatchedPointerView* views, size_t viewCount, int batch, const char* op)
{
    auto status = ResolveEntryStream(handle, stream);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return ReportError(status, status == ACLSOLVER_STATUS_INVALID_VALUE ? "Cholesky handle has no bound stream"
                                                                            : "cannot obtain Cholesky stream");
    }
    return CheckBatchedArraySpans(views, viewCount, batch, stream, op);
}
}  // namespace Cholesky
