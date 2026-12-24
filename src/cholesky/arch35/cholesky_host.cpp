/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include "../../utils/aclsolver_handle_internal.h"
#include "../../utils/cholesky/cholesky.h"
#include "../../utils/complex_solver_host.h"
#include "../../utils/host_common.h"
#include "cann_ops_solver.h"
#include "cholesky_internal.h"
#include "tiling/platform/platform_ascendc.h"

namespace Cholesky
{
// Return 0 when the platform manager is not initialized; callers reject the call
// through their existing numBlocks <= 0 paths. Same defensive style as
// cholesky_kernels.cpp and complex_qr_platform.cpp (issue #324).
unsigned CubeCores()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    return platform ? platform->GetCoreNumAic() : 0;
}
unsigned VectorCores()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    return platform ? platform->GetCoreNumAiv() : 0;
}
namespace
{
using Handle = _aclsolver_handle;
int Pitch(int n) { return (n + 15) / 16 * 16; }
// 空流守卫（issue #897，对齐 real_lu::GuardStream 双段口径，!665 沉淀范式）：GetStream
// 失败透传底层错误码；未绑定流的 handle 静默改跑默认流会破坏调用方流语义，入口即拒绝。
aclsolverStatus_t GuardStream(aclsolverHandle_t handle, aclrtStream &stream)
{
    if (handle == nullptr) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    const aclsolverStatus_t streamRet = aclsolverGetStream(handle, &stream);
    if (streamRet != ACLSOLVER_STATUS_SUCCESS) return streamRet;
    if (stream == nullptr) return ACLSOLVER_STATUS_INVALID_VALUE;
    return ACLSOLVER_STATUS_SUCCESS;
}
int Required(int n, bool inverse)
{
    return n == 0 || (!inverse && n <= PANEL) ? 0 : 127 + (inverse ? 3 : 2) * Pitch(n) * Pitch(n);
}
bool ValidUplo(int uplo) { return uplo == 0 || uplo == 1; }
int MatrixError(int u, int n, const void *a, int ld, bool used)
{
    if (!ValidUplo(u)) return 1;
    if (n < 0 || n > 4096) return 2;
    if (used && !a) return 3;
    // ld 超上界与下界共用错误码 4：kernel 内 DataCopyExtParams 行间隙以 uint16 字节计数
    // 承载，ld 超出 MAX_LEADING_DIMENSION 时 (ld - 列宽) * 4 回绕、行地址错乱（issue #1657，
    // 口径同 spotrf/cpotrf 910B 守卫）。
    if (ld < std::max(1, n) || ld > MAX_LEADING_DIMENSION) return 4;
    return 0;
}
// Runtime retains a thread error until the caller clears it. Do not hide it or
// synchronize here: callers still check device execution with stream synchronization.
aclsolverStatus_t LaunchStatus()
{
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ACLSOLVER_STATUS_SUCCESS
                                                                    : ACLSOLVER_STATUS_EXECUTION_FAILED;
}
aclsolverStatus_t Error(Handle *h, int *info, int index, int count = 1)
{
    if (info && count > 0)
    {
        SetInfo(info, -index, count, h->stream);
        if (LaunchStatus() != ACLSOLVER_STATUS_SUCCESS) return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    return ACLSOLVER_STATUS_INVALID_VALUE;
}
float *Align(float *w) { return reinterpret_cast<float *>((reinterpret_cast<uintptr_t>(w) + 511) & ~uintptr_t(511)); }
struct Buffer
{
    float *allocation = nullptr;
    float *ptr = nullptr;
    size_t bytes = 0;
    aclrtEvent event = nullptr;
    bool leased = false;
    bool recorded = false;
    bool quarantined = false;
    aclrtStream stream = nullptr;
    ~Buffer()
    {
        // The block is released only after completion of its pending work is
        // proven: freeing in-flight memory would corrupt the device. Quarantined
        // blocks (whose event was never recorded) rely on stream sync; recorded
        // blocks check event sync first and fall back to stream sync. When
        // neither sync succeeds the runtime is in an error state and the block
        // is intentionally left behind - a bounded leak is safer than a UAF
        // (issue #325).
        if (quarantined && aclrtSynchronizeStream(stream) != ACL_SUCCESS)
        {
            return;
        }
        if (recorded && aclrtSynchronizeEvent(event) != ACL_SUCCESS && aclrtSynchronizeStream(stream) != ACL_SUCCESS)
        {
            return;
        }
        if (event) aclrtDestroyEvent(event);
        if (allocation) aclrtFree(allocation);
    }
};
struct Pool
{
    std::vector<std::unique_ptr<Buffer>> buffers;
};
void ReleasePool(void *p) { delete static_cast<Pool *>(p); }
bool Completed(const Buffer &b)
{
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    return !b.recorded ||
           (aclrtQueryEventStatus(b.event, &status) == ACL_SUCCESS && status == ACL_EVENT_RECORDED_STATUS_COMPLETE);
}
bool Reusable(const Buffer &b, size_t bytes, aclrtStream stream)
{
    if (b.leased || b.quarantined || b.bytes < bytes) return false;
    // Pending work on the same stream is ordered before the next use.
    return b.stream == stream || Completed(b);
}
Buffer *Acquire(Handle *h, size_t bytes)
{
    if (!h->solverScratch)
    {
        h->solverScratch = new (std::nothrow) Pool;
        if (!h->solverScratch) return nullptr;
        h->releaseScratch = ReleasePool;
    }
    auto *pool = static_cast<Pool *>(h->solverScratch);
    for (auto &b : pool->buffers)
    {
        if (!Reusable(*b, bytes, h->stream)) continue;
        b->leased = true;
        return b.get();
    }
    auto b = std::unique_ptr<Buffer>(new (std::nothrow) Buffer);
    if (!b) return nullptr;
    if (bytes > SIZE_MAX - 511 ||
        aclrtMalloc((void **)&b->allocation, bytes + 511, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtCreateEvent(&b->event) != ACL_SUCCESS)
        return nullptr;
    b->ptr = Align(b->allocation);
    b->bytes = bytes;
    b->leased = true;
    auto *result = b.get();
    try
    {
        pool->buffers.push_back(std::move(b));
    }
    catch (const std::bad_alloc &)
    {
        return nullptr;
    }
    // Commit the growth before retiring old capacity. A failed malloc/event/vector
    // allocation leaves every reusable cached block available for the next call.
    for (auto it = pool->buffers.begin(); it != pool->buffers.end();)
    {
        auto &old = *it;
        if (!old->leased && !old->quarantined && old->bytes < bytes && Completed(*old))
            it = pool->buffers.erase(it);
        else
            ++it;
    }
    return result;
}
aclsolverStatus_t Finish(Handle *h, Buffer *b)
{
    const auto launch = LaunchStatus();
    aclError err = aclrtRecordEvent(b->event, h->stream);
    bool quarantined = err != ACL_SUCCESS && aclrtSynchronizeStream(h->stream) != ACL_SUCCESS;
    b->stream = h->stream;
    b->quarantined = quarantined;
    b->recorded = err == ACL_SUCCESS;
    b->leased = false;
    return err == ACL_SUCCESS ? launch : ACLSOLVER_STATUS_EXECUTION_FAILED;
}

void Factor(MatrixBatch a, float *w, int *info, aclrtStream stream)
{
    if (a.n <= PANEL)
    {
        SmallFactor(a, info, stream);
        return;
    }
    if (a.n <= 128)
    {
        int productPitch = Pitch(a.n - PANEL);
        MediumFactorStage(a, w, productPitch, false, info, stream);
        MediumGram(a, w, productPitch, info, stream);
        MediumFactorStage(a, w, productPitch, true, info, stream);
        return;
    }
    if (a.array)
    {
        int productRows = Pitch(a.n);
        for (int start = 0; start < a.n; start += PANEL)
        {
            if (start) LeftGram(a, w, productRows, start, info, stream);
            LeftFactorStage(a, w, productRows, start, info, stream);
        }
        return;
    }
    int pitch = Pitch(a.n);
    float *product = w + int64_t(a.count) * pitch * pitch;
    Pack(a, w, pitch, info, stream);
    for (int k = 0; k < a.n; k += PANEL)
    {
        int width = std::min(PANEL, a.n - k);
        Panel(w, pitch, a.n, k, a.count, info, stream);
        if (k + width == a.n) break;
        PanelSolve(w, pitch, a.n, k, a.count, info, stream);
        Gram(w, product, pitch, a.n, k, width, a.count, info, CubeCores(), stream);
        Update(w, product, pitch, a.n, k + width, a.count, info, stream);
    }
    Unpack(a, w, pitch, info, stream);
}
aclsolverStatus_t Query(aclsolverHandle_t handle, int u, int n, float *a, int ld, int *lw, bool inverse)
{
    if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    // 查询不读 A（Required 只依赖 n，与 cgetri #671 及 sgeqrf 等 bufferSize 入口口径一致），允许传 nullptr：
    // 调用方常在分配 A 之前先查 workspace 尺寸，强制非空会让两段式用法失败（issue #1248）。
    if (MatrixError(u, n, a, ld, false) || !QRHostOutput(lw)) return ACLSOLVER_STATUS_INVALID_VALUE;
    *lw = Required(n, inverse);
    return ACLSOLVER_STATUS_SUCCESS;
}
// infoArray 按 count 全量写（info[0..count)）的 batched 入口与单矩阵入口（issue #690，
// 对齐 cpotrf/#670 复数单矩阵口径）都在任何 info 回写下发前校验设备范围，防止
// info 为 Host 指针或分配小于 count*sizeof(int) 时的设备越界写（issue #367，对齐
// complex batched 家族的 DeviceSpan 口径）。校验失败不发 kernel、不回写 info，返回
// 待上抛状态；count<=0 直接通过。
aclsolverStatus_t CheckInfoSpan(const int *info, int count, const char *op, int argument)
{
    if (count <= 0)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    return ComplexSolver::DeviceSpan(info, static_cast<uint64_t>(count) * sizeof(int), alignof(int), op, argument);
}
// 单矩阵入口统一 info 设备范围守卫（issue #690）：info 为空直接通过，否则按 count=1 校验
// 设备范围，失败时返回待上抛状态且不下发任何设备写。提取为独立函数保持入口圈复杂度增量
// 在阈值内（同 !201 BatchedErrorCount 整改口径）。
aclsolverStatus_t GuardInfoSpan(const int *info, const char *op, int argument)
{
    if (!info) return ACLSOLVER_STATUS_SUCCESS;
    return CheckInfoSpan(info, 1, op, argument);
}
// 单矩阵数据缓冲视图与设备归属/容量校验（对齐 cpotrf/cpotrs #1212 及本文件 batched #1181 口径）：
// kernel 按设备地址语义访存 A/Workspace/B，Host 指针或容量不足须在下发前拒绝并经 Error() 回写
// 对应负参数序号，不再进入 kernel。空指针或零字节视图不产生访存、直接放行。
struct SingleDataView
{
    const void* ptr;
    uint64_t bytes;
    int argument;
};
aclsolverStatus_t CheckSingleDataSpans(const char* op, Handle* h, int* info, const SingleDataView* views, size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        if (!views[i].ptr || views[i].bytes == 0) continue;
        auto span = ComplexSolver::DeviceSpan(views[i].ptr, views[i].bytes, alignof(float), op, views[i].argument);
        if (span == ACLSOLVER_STATUS_INVALID_VALUE) return Error(h, info, views[i].argument);
        if (span != ACLSOLVER_STATUS_SUCCESS) return span;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
// 执行入口入参校验错误码（1..4 见 MatrixError；5=workspace 缺失、6=lwork 不足、
// 7=info 缺失）。独立成函数保持 Compute 圈复杂度在阈值内（同 !201 BatchedErrorCount
// 整改口径），校验顺序与错误码语义保持不变；首段错误码非零时立即透传，
// 与原实现的 !error 短路语义一致。
int ComputeError(int u, int n, const float *a, int ld, const float *w, int lw, const int *info, bool inverse)
{
    int error = MatrixError(u, n, a, ld, n > 0);
    if (error != 0) return error;
    if (n > 0 && n <= 4096 && (Required(n, inverse) || lw > 0) && !w) return 5;
    if (lw < 0 || lw < Required(n, inverse)) return 6;
    if (!info) return 7;
    return 0;
}
aclsolverStatus_t Compute(aclsolverHandle_t handle, int u, int n, float *a, int ld, float *w, int lw, int *info,
                          bool inverse)
{
    if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    aclrtStream stream = nullptr;
    const aclsolverStatus_t guard = GuardStream(handle, stream);
    if (guard != ACLSOLVER_STATUS_SUCCESS) return guard;
    auto *h = static_cast<Handle *>(handle);
    // 入口清线程陈旧错误（issue #1580）：上一次调用遗留的线程级错误不得经 Peek 误判本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    int error = ComputeError(u, n, a, ld, w, lw, info, inverse);
    // info 回写前校验设备范围（issue #690，对齐 cpotrf/#670 复数单矩阵口径）：Error()/
    // SetInfo 的 InfoKernel 按设备地址语义写 info，Host 指针或容量不足会产生设备侧越界
    // 写；校验失败直接返回，不下发设备写。空问题与正常路径的回写同被此校验覆盖。
    const char* op = inverse ? "aclsolverSpotri" : "aclsolverSpotrf";
    auto span = GuardInfoSpan(info, op, 7);
    if (span != ACLSOLVER_STATUS_SUCCESS) return span;
    if (error) return Error(h, info, error);
    if (!n)
    {
        SetInfo(info, 0, 1, stream);
        return LaunchStatus();
    }
    const SingleDataView views[] = {
        {a, static_cast<uint64_t>(ld) * static_cast<uint64_t>(n) * sizeof(float), 3},
        {w, static_cast<uint64_t>(Required(n, inverse)) * sizeof(float), 5},
    };
    auto dataSpan = CheckSingleDataSpans(op, h, info, views, 2);
    if (dataSpan != ACLSOLVER_STATUS_SUCCESS) return dataSpan;
    MatrixBatch batch{a, nullptr, n, ld, u, 0, 1};
    if (inverse)
        Invert(batch, Align(w), Pitch(n), info, stream);
    else
        Factor(batch, w ? Align(w) : nullptr, info, stream);
    return LaunchStatus();
}
// batched 入口校验失败时 Error() 的 info 回写条数：count>0 按批量全量、count<0 视为
// 首条、0 不回写。提取为独立函数保持入口圈复杂度在阈值内（!201 codecheck 整改）。
int BatchedErrorCount(int count) { return count > 0 ? count : count < 0 ? 1 : 0; }
// batched 执行入口入参校验错误码（1..4 见 MatrixError；5=info 缺失、6=count<0）。
// 独立成函数保持 aclsolverSpotrfBatched 圈复杂度在阈值内（同 !201 整改口径）；
// 首段错误码非零时立即透传，与原实现的 !error 短路语义一致。
int BatchedError(int u, int n, const float *const *a, int ld, const int *info, int count)
{
    int error = MatrixError(u, n, a, ld, n > 0 && count > 0);
    if (error != 0) return error;
    if (count > 0 && !info) return 5;
    if (count < 0) return 6;
    return 0;
}
// 批量指针数组视图（issue #1181）：array 为 Device 指针数组本身，argument 为元素矩阵
// 的归参序号（与各入口 MatrixError/ArgError 的编号一致），footprint 为元素矩阵的
// 逻辑足迹字节数（ld*nrhs 列数×行距口径，对齐 sgels/ccgels 家族），readOnly 标记
// 只读输入视图（同向读-读重叠不构成竞态）。
struct BatchedArrayView
{
    const void *array;
    int argument;
    uint64_t footprint;
    bool readOnly;
};
struct BatchedInterval
{
    uintptr_t begin;
    uintptr_t end;
    size_t view;
};
// 收集非空指针槽位的逻辑足迹区间；任一槽位上界加法发生 uintptr_t 回绕时置 *bad 并返回 false。
bool CollectIntervals(const uint64_t *slots, int count, const BatchedArrayView *views, size_t viewCount,
                      std::vector<BatchedInterval> &intervals, int *bad)
{
    for (size_t v = 0; v < viewCount; ++v)
    {
        for (int i = 0; i < count; ++i)
        {
            if (slots[v * count + i] == 0) continue;
            auto begin = static_cast<uintptr_t>(slots[v * count + i]);
            if (views[v].footprint > std::numeric_limits<uintptr_t>::max() - begin)
            {
                *bad = views[v].argument;
                return false;
            }
            intervals.push_back({begin, begin + views[v].footprint, v});
        }
    }
    return true;
}
// 非空槽逻辑足迹重叠比对（issue #1181，对齐实数 batched 家族 CheckIntervals 的全区间
// 口径与 CheckRanges 的排序线性扫描复杂度）：nullptr 空槽维持现状放行（Device 侧仍按
// info=-3/-4/-6 语义逐矩阵回写）；区间按 begin 排序后线性扫掠，读-读同向重叠不构成
// 竞态放行，读写/写写重叠拒绝，归参取后一区间（扫掠序）的视图 argument，无重叠返回 0。
// 排序扫掠保证大批量（count 无上限）下复杂度 O(n log n)，不退化为平方级 Host 阻塞。
aclsolverStatus_t OverlapBadSlot(const uint64_t *slots, int count, const BatchedArrayView *views, size_t viewCount,
                                 int *bad)
{
    *bad = 0;
    std::vector<BatchedInterval> intervals;
    try
    {
        intervals.reserve(static_cast<size_t>(count) * viewCount);
    }
    catch (const std::bad_alloc &)
    {
        return ACLSOLVER_STATUS_ALLOC_FAILED;
    }
    if (!CollectIntervals(slots, count, views, viewCount, intervals, bad))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    std::sort(intervals.begin(), intervals.end(), [](const BatchedInterval &x, const BatchedInterval &y)
              { return x.begin < y.begin || (x.begin == y.begin && x.view < y.view); });
    uintptr_t readEnd = 0;
    uintptr_t writeEnd = 0;
    for (const auto &span : intervals)
    {
        if (views[span.view].readOnly)
        {
            if (span.begin < writeEnd)
            {
                *bad = views[span.view].argument;
                return ACLSOLVER_STATUS_INVALID_VALUE;
            }
            readEnd = std::max(readEnd, span.end);
        }
        else
        {
            if (span.begin < readEnd || span.begin < writeEnd)
            {
                *bad = views[span.view].argument;
                return ACLSOLVER_STATUS_INVALID_VALUE;
            }
            writeEnd = std::max(writeEnd, span.end);
        }
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
// 批量指针数组防御校验（issue #1181，对齐 ComplexSolver::ReadPointerArrays + ValidateMatrices
// 与 real_lu ArrayValidation 家族口径）：先按 count*8 字节校验数组本身的设备归属与容量，
// 再下载全部元素（缓冲先清零，部分下载失败时残留值不得参与比对），对非空槽按排序扫掠
// 比对逻辑足迹重叠。归参失败经 Error() 按 count 全量回写 info 并返回 INVALID_VALUE，
// 不再进入 kernel；元素下载/同步失败属执行层故障（对齐 ReadPointerArrays 的 #672 口径）
// 返回 EXECUTION_FAILED 且不回写 info。
aclsolverStatus_t CheckBatchedArrays(const char *op, Handle *h, int *info, int count, const BatchedArrayView *views,
                                     size_t viewCount)
{
    for (size_t v = 0; v < viewCount; ++v)
    {
        auto span = ComplexSolver::DeviceSpan(views[v].array, static_cast<uint64_t>(count) * sizeof(uint64_t),
                                              alignof(uint64_t), op, views[v].argument);
        if (span == ACLSOLVER_STATUS_INVALID_VALUE)
        {
            return Error(h, info, views[v].argument, BatchedErrorCount(count));
        }
        if (span != ACLSOLVER_STATUS_SUCCESS) return span;
    }
    const size_t pointerBytes = static_cast<size_t>(count) * sizeof(uint64_t);
    void *host = nullptr;
    if (aclrtMallocHost(&host, pointerBytes * viewCount) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_ALLOC_FAILED;
    }
    auto *slots = static_cast<uint64_t *>(host);
    std::fill_n(slots, pointerBytes * viewCount / sizeof(uint64_t), 0U);
    aclError copy = ACL_SUCCESS;
    bool enqueued = false;
    for (size_t v = 0; copy == ACL_SUCCESS && v < viewCount; ++v)
    {
        copy = aclrtMemcpyAsync(slots + v * count, pointerBytes, views[v].array, pointerBytes,
                                ACL_MEMCPY_DEVICE_TO_HOST, h->stream);
        if (copy == ACL_SUCCESS)
        {
            enqueued = true;
        }
    }
    aclError sync = enqueued ? aclrtSynchronizeStream(h->stream) : ACL_SUCCESS;
    if (copy != ACL_SUCCESS || sync != ACL_SUCCESS)
    {
        OP_LOGE(op, "pointer metadata copy/sync failed: %d/%d", copy, sync);
        if (!enqueued || sync == ACL_SUCCESS)
        {
            aclrtFreeHost(host);
        }
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    int bad = 0;
    auto overlap = OverlapBadSlot(slots, count, views, viewCount, &bad);
    aclrtFreeHost(host);
    if (overlap == ACLSOLVER_STATUS_INVALID_VALUE && bad != 0)
    {
        OP_LOGE(op, "batch matrix footprint of argument %d overlaps another matrix", bad);
        return Error(h, info, bad, BatchedErrorCount(count));
    }
    return overlap;
}
}  // namespace
}  // namespace Cholesky

extern "C"
{
    aclsolverStatus_t aclsolverSpotrf_bufferSize(aclsolverHandle_t h, aclsolverFillMode_t u, int n, float *a, int ld,
                                                 int *lw)
    {
        return Cholesky::Query(h, u, n, a, ld, lw, false);
    }
    aclsolverStatus_t aclsolverSpotri_bufferSize(aclsolverHandle_t h, aclsolverFillMode_t u, int n, float *a, int ld,
                                                 int *lw)
    {
        return Cholesky::Query(h, u, n, a, ld, lw, true);
    }
    aclsolverStatus_t aclsolverSpotrf(aclsolverHandle_t h, aclsolverFillMode_t u, int n, float *a, int ld, float *w,
                                      int lw, int *info)
    {
        return Cholesky::Compute(h, u, n, a, ld, w, lw, info, false);
    }
    aclsolverStatus_t aclsolverSpotri(aclsolverHandle_t h, aclsolverFillMode_t u, int n, float *a, int ld, float *w,
                                      int lw, int *info)
    {
        return Cholesky::Compute(h, u, n, a, ld, w, lw, info, true);
    }

    aclsolverStatus_t aclsolverSpotrfBatched(aclsolverHandle_t handle, aclsolverFillMode_t u, int n, float *a[], int ld,
                                             int *info, int count)
    {
        using namespace Cholesky;
        if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
        aclrtStream stream = nullptr;
        const aclsolverStatus_t guard = GuardStream(handle, stream);
        if (guard != ACLSOLVER_STATUS_SUCCESS) return guard;
        auto *h = static_cast<_aclsolver_handle *>(handle);
        int error = BatchedError(u, n, a, ld, info, count);
        // 入口清线程陈旧错误（issue #1580）：上一次调用遗留的线程级错误不得经 Peek 误判本次下发。
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        // infoArray 设备范围校验前置到任何 info 回写之前（issue #493）：非法参数错误路径
        // 经 Error()/BatchedErrorCount 同样按 count 全量回写 info，若 info 分配小于
        // count*sizeof(int) 会造成设备越界写；info 为空时 Error() 本身不写，无需校验。
        // 校验条数取 BatchedErrorCount(count)，与 Error() 的实际回写条数严格一致：
        // count>0 按批量全量校验；count<0 只写 info[0] 也按单槽校验（issue #1333，对齐
        // CheckInfoTableSpan 的 max(count,1) 家族口径与单矩阵入口的无条件 GuardInfoSpan，
        // 消除校验放行而 Error() 仍设备写 info[0] 的脱节）；count==0 无回写不校验。
        if (info)
        {
            auto span = CheckInfoSpan(info, BatchedErrorCount(count), "aclsolverSpotrfBatched", 5);
            if (span != ACLSOLVER_STATUS_SUCCESS) return span;
        }
        if (error) return Error(h, info, error, BatchedErrorCount(count));
        if (!n || !count)
        {
            if (count) SetInfo(info, 0, count, stream);
            return count ? LaunchStatus() : ACLSOLVER_STATUS_SUCCESS;
        }
        // 指针数组防御校验（issue #1181，对齐 ComplexSolver::ReadPointerArrays/ValidateMatrices
        // 与 real_lu ArrayValidation 家族口径）：Host 指针数组/容量不足在此拒绝，矩阵足迹
        // 重叠（分解为就地写，重叠即多核并发写竞态）显式拒绝；空槽维持现状放行，Device 侧
        // 仍按 info=-3 语义逐矩阵回写。校验失败不再进入 kernel。
        const BatchedArrayView views[] = {{a, 3, static_cast<uint64_t>(ld) * n * sizeof(float), false}};
        auto arrays = CheckBatchedArrays("aclsolverSpotrfBatched", h, info, count, views, 1);
        if (arrays != ACLSOLVER_STATUS_SUCCESS) return arrays;
        MatrixBatch batch{nullptr, a, n, ld, int(u), 0, count};
        if (n <= PANEL)
        {
            SmallFactor(batch, info, stream);
            return LaunchStatus();
        }
        size_t one = n <= 128 ? size_t(Pitch(n - PANEL)) * Pitch(n - PANEL) * sizeof(float)
                              : size_t(Pitch(n)) * PANEL * sizeof(float);
        size_t freeBytes = 0, totalBytes = 0;
        if (aclrtGetMemInfo(ACL_HBM_MEM, &freeBytes, &totalBytes) != ACL_SUCCESS)
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        size_t budget = std::min<size_t>(size_t(8) << 30, freeBytes / 8);
        int wave = std::min<size_t>(std::min(count, 4096), std::max<size_t>(1, budget / one));
        Buffer *buffer = Acquire(h, one * wave);
        if (!buffer) return ACLSOLVER_STATUS_ALLOC_FAILED;
        for (int64_t first = 0; first < count; first += wave)
        {
            batch.first = int(first);
            batch.count = std::min(wave, count - int(first));
            Factor(batch, buffer->ptr, info + first, stream);
        }
        return Finish(h, buffer);
    }

    // 单矩阵与 batched 共用的参数 1~2 首段校验：uplo 合法性、n 范围；错误码语义一致。
    static int SpotrsHeadArgError(aclsolverFillMode_t u, int n)
    {
        if (!Cholesky::ValidUplo(u))
        {
            return 1;
        }
        if (n < 0 || n > 4096)
        {
            return 2;
        }
        return 0;
    }

    // 单矩阵与 batched 共用的参数 6~8 尾段校验：requireB 时拒绝空 B、ldb 下界、空 info；
    // 两入口该段校验次序与错误码语义逐项一致，收敛为单一实现。
    static int SpotrsTailArgError(bool requireB, const void *b, int n, int ldb, const int *info)
    {
        if (requireB && !b)
        {
            return 6;
        }
        // ldb 上界口径同 MatrixError（issue #1657）：行间隙 uint16 计数承载，超界回绕。
        if (ldb < std::max(1, n) || ldb > Cholesky::MAX_LEADING_DIMENSION)
        {
            return 7;
        }
        if (!info)
        {
            return 8;
        }
        return 0;
    }

    // 单矩阵 spotrs 参数大校验：校验次序与错误码 1~8 逐项对应原 ternary 链语义。
    static int SpotrsArgError(aclsolverFillMode_t u, int n, int nrhs, const float *a, int lda, const float *b, int ldb,
                              const int *info)
    {
        int head = SpotrsHeadArgError(u, n);
        if (head)
        {
            return head;
        }
        if (nrhs < 0 || nrhs > 128)
        {
            return 3;
        }
        if (n && nrhs && !a)
        {
            return 4;
        }
        // lda 上界口径同 MatrixError（issue #1657）：行间隙 uint16 计数承载，超界回绕。
        if (lda < std::max(1, n) || lda > Cholesky::MAX_LEADING_DIMENSION)
        {
            return 5;
        }
        return SpotrsTailArgError(n && nrhs, b, n, ldb, info);
    }

    aclsolverStatus_t aclsolverSpotrs(aclsolverHandle_t handle, aclsolverFillMode_t u, int n, int nrhs, const float *a,
                                      int lda, float *b, int ldb, int *info)
    {
        using namespace Cholesky;
        if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
        aclrtStream stream = nullptr;
        const aclsolverStatus_t guard = GuardStream(handle, stream);
        if (guard != ACLSOLVER_STATUS_SUCCESS) return guard;
        auto *h = static_cast<_aclsolver_handle *>(handle);
        int error = SpotrsArgError(u, n, nrhs, a, lda, b, ldb, info);
        // 入口清线程陈旧错误（issue #1580）：上一次调用遗留的线程级错误不得经 Peek 误判本次下发。
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        // info 回写前校验设备范围（issue #690，对齐 batched 入口 CheckInfoSpan 口径）：
        // Error()/SetInfo 的 InfoKernel 按设备地址语义写 info，Host 指针或容量不足会
        // 产生设备侧越界写；校验失败直接返回，不下发设备写。
        auto span = GuardInfoSpan(info, "aclsolverSpotrs", 8);
        if (span != ACLSOLVER_STATUS_SUCCESS) return span;
        if (error) return Error(h, info, error);
        if (n && nrhs)
        {
            const SingleDataView views[] = {
                {a, static_cast<uint64_t>(lda) * static_cast<uint64_t>(n) * sizeof(float), 4},
                {b, static_cast<uint64_t>(ldb) * static_cast<uint64_t>(nrhs) * sizeof(float), 6},
            };
            auto dataSpan = CheckSingleDataSpans("aclsolverSpotrs", h, info, views, 2);
            if (dataSpan != ACLSOLVER_STATUS_SUCCESS) return dataSpan;
        }
        SetInfo(info, 0, 1, stream);
        if (n > 128 && nrhs > 1)
        {
            int pitch = Pitch(n);
            Buffer *buffer = Acquire(h, size_t(pitch) * nrhs * sizeof(float));
            if (!buffer) return ACLSOLVER_STATUS_ALLOC_FAILED;
            Solve({const_cast<float *>(a), nullptr, n, lda, int(u), 0, 1}, {b, nullptr, n, ldb, 0, 0, 1}, nrhs, info,
                  stream, buffer->ptr, pitch);
            return Finish(h, buffer);
        }
        if (n && nrhs)
            Solve({const_cast<float *>(a), nullptr, n, lda, int(u), 0, 1}, {b, nullptr, n, ldb, 0, 0, 1}, nrhs, info,
                  stream);
        return LaunchStatus();
    }

    static int SpotrsBatchedArgError(aclsolverFillMode_t u, int n, int nrhs, float *a[], int lda, float *b[], int ldb,
                                     const int *info, int count, bool used)
    {
        int head = SpotrsHeadArgError(u, n);
        if (head)
        {
            return head;
        }
        if (nrhs < 0 || (used && nrhs != 1))
        {
            return 3;
        }
        if (used && !a)
        {
            return 4;
        }
        // lda 上界口径同 MatrixError（issue #1657）：行间隙 uint16 计数承载，超界回绕。
        if (lda < std::max(1, n) || lda > Cholesky::MAX_LEADING_DIMENSION)
        {
            return 5;
        }
        int tail = SpotrsTailArgError(used, b, n, ldb, info);
        if (tail)
        {
            return tail;
        }
        if (count < 0)
        {
            return 9;
        }
        return 0;
    }

    static aclsolverStatus_t GuardEmptyBatchedInfo(int *info, int count, aclrtStream stream)
    {
        if (count <= 0)
        {
            return Cholesky::LaunchStatus();
        }
        auto span = Cholesky::CheckInfoSpan(info, 1, "aclsolverSpotrsBatched", 8);
        if (span != ACLSOLVER_STATUS_SUCCESS)
        {
            return span;
        }
        Cholesky::SetInfo(info, 0, 1, stream);
        return Cholesky::LaunchStatus();
    }

    aclsolverStatus_t aclsolverSpotrsBatched(aclsolverHandle_t handle, aclsolverFillMode_t u, int n, int nrhs,
                                             float *a[], int lda, float *b[], int ldb, int *info, int count)
    {
        using namespace Cholesky;
        if (!handle) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
        aclrtStream stream = nullptr;
        const aclsolverStatus_t guard = GuardStream(handle, stream);
        if (guard != ACLSOLVER_STATUS_SUCCESS) return guard;
        auto *h = static_cast<_aclsolver_handle *>(handle);
        bool used = n > 0 && count > 0;
        // 入口清线程陈旧错误（issue #1580）：上一次调用遗留的线程级错误不得经 Peek 误判本次下发。
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        int error = SpotrsBatchedArgError(u, n, nrhs, a, lda, b, ldb, info, count, used);
        if (error)
        {
            // 非法参数错误路径同样按 count 全量回写 info[0..count)（issue #681，对齐
            // aclsolverSpotrfBatched 的 Error()/BatchedErrorCount 口径），回写前先做设备
            // 范围校验防止越界写。info 为空时 Error() 本身不写，无需校验；校验条数取
            // BatchedErrorCount(count)，与 Error() 的实际回写条数严格一致：count<0 只写
            // info[0] 也按单槽校验（issue #1333，对齐 CheckInfoTableSpan 的 max(count,1)
            // 家族口径，消除校验放行而 Error() 仍设备写 info[0] 的脱节）；count==0
            // 无回写不校验。
            if (info)
            {
                auto span = CheckInfoSpan(info, BatchedErrorCount(count), "aclsolverSpotrsBatched", 8);
                if (span != ACLSOLVER_STATUS_SUCCESS) return span;
            }
            return Error(h, info, error, BatchedErrorCount(count));
        }
        if (used)
        {
            // infoArray 在 used 路径按 count 全量写（SetSolveInfo / Solve），补设备范围
            // 校验防止越界写（issue #367）；空矩阵路径只写 info[0]，维持现状不校验。
            auto span = ComplexSolver::DeviceSpan(info, static_cast<uint64_t>(count) * sizeof(int), alignof(int),
                                                  "aclsolverSpotrsBatched", 8);
            if (span != ACLSOLVER_STATUS_SUCCESS) return span;
            // 指针数组防御校验（issue #1181，口径同 aclsolverSpotrfBatched）：a/b 数组
            // 本身与元素矩阵足迹校验；a 为只读输入，同向（a 内部槽位）重叠按实数 batched
            // 家族 CheckIntervals 的读-读放行口径不拒绝，a-b 与 b-b 重叠（读写/写写竞态）
            // 显式拒绝；空槽维持现状放行（Device 侧按 info=-4/-6 语义回写）。B 足迹按
            // 列数×行距（ldb*nrhs，本入口 nrhs 恒为 1）与 a 的 ld*n 口径区分。
            const BatchedArrayView views[] = {{a, 4, static_cast<uint64_t>(lda) * n * sizeof(float), true},
                                              {b, 6, static_cast<uint64_t>(ldb) * nrhs * sizeof(float), false}};
            auto arrays = CheckBatchedArrays("aclsolverSpotrsBatched", h, info, count, views, 2);
            if (arrays != ACLSOLVER_STATUS_SUCCESS) return arrays;
            SetSolveInfo(info, a, b, count, stream);
        }
        else
        {
            // count > 0 的空矩阵路径仅回写 info[0]，下发前同样做设备范围校验；count == 0 时不写 info。
            return GuardEmptyBatchedInfo(info, count, stream);
        }
        if (used) Solve({nullptr, a, n, lda, int(u), 0, count}, {nullptr, b, n, ldb, 0, 0, count}, 1, info, stream);
        return LaunchStatus();
    }
}
