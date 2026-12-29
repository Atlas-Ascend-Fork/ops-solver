/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "tiling/platform/platform_ascendc.h"
#include "simt_api/asc_simt.h"
#include "../kernel/sorgtr_launch.h"

#define OPS_SOLVER_FORM_Q_SIMT
#include "../../utils/form_q/kernel.hpp"

namespace Sorgtr
{
namespace
{
using FormQ::THREADS;
using FormQ::WARP;
constexpr int UPDATE_THREADS = WARP * COLUMNS_PER_BLOCK;
constexpr int CACHE_ROWS = 4096;
constexpr bool COMPLEX_DATA = false;
constexpr int COMPONENTS = COMPLEX_DATA ? 2 : 1;
using V = FormQ::Value<COMPLEX_DATA>;
using Reflector = FormQ::Reflector<COMPLEX_DATA>;
static_assert(PANEL_COLUMNS <= WARP, "Panel shift must be smaller than a warp");
static_assert(PANEL_COLUMNS * WARP <= THREADS, "One warp is needed per panel column");

struct Panel
{
    __gm__ float* a;
    __gm__ const float* tau;
    int64_t n;
    int64_t lda;
    bool upper;
    int first;
    int last;

    __simt_callee__ inline int64_t Pivot(int64_t width) const { return upper ? width - 1 : n - width; }

    __simt_callee__ inline Reflector Step(int64_t width) const
    {
        const int64_t pivot = Pivot(width);
        return {upper ? 0 : pivot, width, pivot, V::Read(tau, upper ? pivot : pivot - 1)};
    }

    __simt_callee__ inline int64_t Source(const Reflector& h) const { return upper ? h.pivot + 1 : h.pivot - 1; }
};

// The first/last element is implicitly one. The stored sub/superdiagonal belongs to the tridiagonal matrix.
struct VectorView
{
    __gm__ const float* data;
    int64_t unit;

    __simt_callee__ inline V Read(int64_t i) const { return i == unit ? V{1, 0} : V::Read(data, i); }
};

// One warp owns a column through the entire sequence of reflectors, including the dot product and update.
template <class Pointer>
__simt_callee__ inline void Transform(Pointer q, const VectorView& v, const Reflector& h, int lane, int shift = 0)
{
    // As a lower panel grows, keep each physical row on its original lane, including the GM path.
    const int first = (lane + WARP - shift) % WARP;
    V dot{0, 0};
    for (int64_t i = first; i < h.width; i += WARP)
    {
        dot = dot + v.Read(i).Conj() * V::Read(q, i);
    }
    // Rotate the partial sums back to the original reduction order before the warp shuffle.
    if (shift != 0)
    {
        const int source = (lane + shift) % WARP;
        dot.re = asc_shfl(dot.re, source);
        if constexpr (COMPLEX_DATA)
        {
            dot.im = asc_shfl(dot.im, source);
        }
    }
    const V factor = h.t * dot.Sum();
    for (int64_t i = first; i < h.width; i += WARP)
    {
        const V value = V::Read(q, i) - v.Read(i) * factor;
        value.Write(q, i);
    }
}

template <class Pointer>
__simt_callee__ inline void ApplyPanel(const Panel& p, Pointer column, int lane)
{
    for (int width = p.first; width <= p.last; ++width)
    {
        const Reflector h = p.Step(width);
        if (h.Active())
        {
            const VectorView v{p.a + COMPONENTS * (p.Source(h) * p.lda + h.start), h.pivot - h.start};
            const int offset = p.upper ? 0 : p.last - width;
            Transform(column + COMPONENTS * offset, v, h, lane, offset);
        }
    }
}

__simt_callee__ inline void UpdateColumn(const Panel& p, int64_t rank, __ubuf__ float* cache, int lane)
{
    const int64_t start = p.upper ? 0 : p.n - p.last;
    __gm__ float* column = p.a + COMPONENTS * (p.Pivot(rank) * p.lda + start);
    if (p.last > CACHE_ROWS)
    {
        ApplyPanel(p, column, lane);
        return;
    }
    for (int i = lane; i < p.last; i += WARP)
    {
        V::Read(column, i).Write(cache, i);
    }
    ApplyPanel(p, cache, lane);
    for (int i = lane; i < p.last; i += WARP)
    {
        V::Read(cache, i).Write(column, i);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(UPDATE_THREADS) void UpdateVf(__gm__ float* a, __gm__ const float* tau, int n,
                                                                  int lda, bool upper, int first, int last)
{
    const Panel panel{a, tau, n, lda, upper, first, last};
    __ubuf__ float cache[COLUMNS_PER_BLOCK * CACHE_ROWS * COMPONENTS];
    const int warp = threadIdx.x / WARP;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * COLUMNS_PER_BLOCK;
    const int64_t column = 1 + blockIdx.x + static_cast<int64_t>(warp) * gridDim.x;
    for (int64_t rank = column; rank < first; rank += stride)
    {
        UpdateColumn(panel, rank, cache + warp * CACHE_ROWS * COMPONENTS, threadIdx.x % WARP);
    }
}

__global__ __aicore__ void SorgtrUpdateKernel(__gm__ float* a, __gm__ const float* tau, int n, int lda, bool upper,
                                              int first, int last)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<UpdateVf>(dim3{UPDATE_THREADS, 1, 1}, a, tau, n, lda, upper, first, last);
}

// Only these new columns overlap the panel's packed reflectors. Consume each vector before reusing its source.
__simt_callee__ inline void FormPanel(const Panel& p, __gm__ float* work, int tid)
{
    const int64_t rank = static_cast<int64_t>(p.first) + tid / WARP;
    for (int width = p.first; width <= p.last; ++width)
    {
        const Reflector h = p.Step(width);
        if (h.Active())
        {
            h.Load(p.a, work, p.lda, p.Source(h), tid);
        }
        FormQ::Barrier();
        h.WritePivot(p.a, work, p.n, p.lda, tid);
        if (h.Active() && rank < width)
        {
            __gm__ float* column = p.a + COMPONENTS * (p.Pivot(rank) * p.lda + h.start);
            Transform(column, {work, h.pivot - h.start}, h, tid % WARP);
        }
        FormQ::Barrier();
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) void PanelVf(__gm__ float* a, __gm__ const float* tau, __gm__ float* work,
                                                          __gm__ int* info, int n, int lda, bool upper, int first,
                                                          int last)
{
    FormPanel({a, tau, n, lda, upper, first, last}, work, threadIdx.x);
    if (last == n - 1)
    {
        FormQ::WriteFixedColumn<COMPLEX_DATA>(a, n, lda, upper, threadIdx.x);
        if (threadIdx.x == 0)
        {
            *info = 0;
        }
    }
}

__global__ __aicore__ void SorgtrPanelKernel(__gm__ float* a, __gm__ const float* tau, __gm__ float* work,
                                             __gm__ int* info, int n, int lda, bool upper, int first, int last)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<PanelVf>(dim3{THREADS, 1, 1}, a, tau, work, info, n, lda, upper, first, last);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) void GenerateVf(__gm__ float* a, __gm__ const float* tau,
                                                             __gm__ float* work, __gm__ int* info, int n, int lda,
                                                             bool upper)
{
    FormQ::Generate<false>(a, tau, work, n, lda, upper, threadIdx.x);
    if (threadIdx.x == 0)
    {
        *info = 0;
    }
}

__global__ __aicore__ void SorgtrKernel(__gm__ float* a, __gm__ const float* tau, __gm__ float* work, __gm__ int* info,
                                        int n, int lda, bool upper)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<GenerateVf>(dim3{THREADS, 1, 1}, a, tau, work, info, n, lda, upper);
}
}  // namespace

void Launch(void* stream, bool upper, int n, float* a, int lda, const float* tau, float* work, int* info)
{
    if (!UsePanels(n))
    {
        SorgtrKernel<<<1, nullptr, stream>>>(a, tau, work, info, n, lda, upper);
        return;
    }
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    const uint32_t cores = platform ? platform->GetCoreNumAiv() : 0;
    for (int first = 1; first < n;)
    {
        const int last = first - 1 + PanelWidth(n - first);
        const uint32_t blocks = UpdateBlocks(first - 1, cores);
        if (blocks != 0)
        {
            SorgtrUpdateKernel<<<blocks, nullptr, stream>>>(a, tau, n, lda, upper, first, last);
        }
        // Same-stream ordering protects the packed panel until all column readers finish.
        SorgtrPanelKernel<<<1, nullptr, stream>>>(a, tau, work, info, n, lda, upper, first, last);
        first = last + 1;
    }
}
}  // namespace Sorgtr
