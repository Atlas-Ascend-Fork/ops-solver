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

#include "cheevj_tiling_data.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/math_functions.h"

namespace Cheevj
{
namespace
{
constexpr int WARP = 32;

template <AscendC::HardEvent EVENT>
__aicore__ inline void SyncPipes(int id = EVENT_ID0)
{
    AscendC::SetFlag<EVENT>(id);
    AscendC::WaitFlag<EVENT>(id);
}

enum Action : int
{
    SWEEP,
    CONVERGED,
    NONFINITE
};

// The first AIV broadcasts only the stopping decision and the common matrix scale.
struct Step
{
    int action;
    float scale;
};

struct State
{
    Scaled limit;
    float offScale;
    float offSum;
    int action;
    float scale;
};

struct BlockScratch
{
    State state;
    Step step;
    float partial[THREADS / WARP];
};

struct Norms
{
    float offScale;
    float offSum;
    float diagScale;
    float diagSum;
};

// Between sweeps each AIV publishes a partial norm in the first rotation buffer.
static_assert(THREADS * sizeof(Norms) <= 4 * PANEL * PANEL * sizeof(float));

// Compare squared norms without FP64 or overflowing the FP32 range. For a
// normalized fraction the product's leading bit is at bit 126 or 127.
__simt_callee__ inline Scaled Multiply(Scaled x, Scaled y)
{
    const uint64_t high = __umul64hi(x.fraction, y.fraction);
    if (high == 0) return {};
    const int exponent = x.exponent + y.exponent;
    if (high >> 63) return {high, exponent};
    const uint64_t low = x.fraction * y.fraction;
    return {(high << 1) | (low >> 63), exponent - 1};
}

__simt_callee__ inline Scaled Add(Scaled a, Scaled b)
{
    if (!a.fraction) return b;
    if (!b.fraction) return a;
    const Scaled larger = a.exponent >= b.exponent ? a : b;
    const Scaled smaller = a.exponent >= b.exponent ? b : a;
    const int gap = larger.exponent - smaller.exponent;
    if (gap >= 64) return larger;
    const uint64_t sum = larger.fraction + (smaller.fraction >> gap);
    if (sum >= larger.fraction) return {sum, larger.exponent};
    return {(sum >> 1) | (uint64_t{1} << 63), larger.exponent + 1};
}

__simt_callee__ inline Scaled SquaredNorm(float scale, float sum)
{
    if (sum == 0.0f) return {};
    int scaleExp, sumExp;
    // Squaring a 24-bit significand may leave two leading zeros in the product.
    const uint64_t a = static_cast<uint32_t>(frexpf(scale, &scaleExp) * 0x1p24f);
    const uint64_t b = static_cast<uint32_t>(frexpf(sum, &sumExp) * 0x1p24f);
    const uint64_t square = (a * a) << 16;
    const int shift = (square >> 63) ? 0 : 1;
    return Multiply({square << shift, 2 * scaleExp - shift}, {b << 40, sumExp});
}

__simt_callee__ inline bool Converged(Scaled residual, Scaled limit)
{
    if (residual.fraction == 0) return true;
    if (limit.fraction == 0) return false;
    if (residual.exponent != limit.exponent) return residual.exponent < limit.exponent;
    return residual.fraction <= limit.fraction;
}

__simt_callee__ inline void Decide(LaunchParams shape, int sweeps, Norms norms, __ubuf__ State* state)
{
    state->offScale = norms.offScale;
    state->offSum = norms.offSum;
    if (sweeps == 0) state->scale = 1.0f;
    if (!isfinite(norms.offScale) || !isfinite(norms.offSum) || !isfinite(norms.diagSum) ||
        !isfinite(norms.diagScale / state->scale))
    {
        state->action = NONFINITE;
        return;
    }
    const Scaled residual = SquaredNorm(norms.offScale, norms.offSum);
    if (sweeps == 0)
    {
        const Scaled diagonal = SquaredNorm(norms.diagScale, norms.diagSum);
        const Scaled threshold = Multiply(Add(diagonal, residual), shape.toleranceSquared);
        state->limit.fraction = threshold.fraction;
        state->limit.exponent = threshold.exponent;
    }
    state->action = Converged(residual, {state->limit.fraction, state->limit.exponent}) ? CONVERGED : SWEEP;
    if (sweeps || state->action != SWEEP) return;
    // Scale the matrix and its squared stopping threshold by corresponding powers of two.
    const float peak = fmaxf(norms.offScale, norms.diagScale);
    const int shift = peak > 0x1p96f ? -64 : (peak < 0x1p-64f ? 96 : 0);
    state->scale = ldexpf(1.0f, shift);
    state->limit.exponent += 2 * shift;
}

// Reduce each warp first, then broadcast the reduction of the warp results to all threads.
template <bool MAXIMUM>
__simt_callee__ inline float Reduce(float value, __ubuf__ float* partial)
{
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    value = MAXIMUM ? asc_reduce_max(value) : asc_reduce_add(value);
    if (lane == 0) partial[warp] = value;
    asc_syncthreads();
    value = lane < THREADS / WARP ? partial[lane] : 0.0f;
    asc_syncthreads();
    return MAXIMUM ? asc_reduce_max(value) : asc_reduce_add(value);
}

__simt_callee__ inline float Read(__gm__ float* p) { return asc_ldcg(p); }
__simt_callee__ inline float Read(__ubuf__ float* p) { return *p; }

// The diagonal is real. Off-diagonal entries contribute both components
// to the Frobenius norm, independently of the magnitude of the diagonal.
template <typename Pointer>
__simt_callee__ inline Norms Measure(LaunchParams shape, Pointer matrix, __ubuf__ float* partial)
{
    const int m = shape.order;
    const uint32_t plane = m * m;
    const uint32_t start = shape.worker * THREADS + threadIdx.x;
    const uint32_t stride = shape.workers * THREADS;
    float off = 0.0f;
    float diag = 0.0f;
    for (uint32_t k = start; k < plane; k += stride)
    {
        const float x = fabsf(Read(matrix + k));
        if (k % (m + 1) == 0)
            diag = fmaxf(diag, x);
        else
            off = fmaxf(off, fmaxf(x, fabsf(Read(matrix + plane + k))));
    }
    const float offScale = fmaxf(Reduce<true>(off, partial), 0x1p-126f);
    const float diagScale = fmaxf(Reduce<true>(diag, partial), 0x1p-126f);
    float diagSum = 0.0f;
    float offSum = 0.0f;
    for (uint32_t k = start; k < plane; k += stride)
    {
        if (k % (m + 1) == 0)
        {
            const float x = Read(matrix + k) / diagScale;
            diagSum = fmaf(x, x, diagSum);
        }
        else
        {
            const float x = Read(matrix + k) / offScale;
            const float y = Read(matrix + plane + k) / offScale;
            offSum = fmaf(y, y, fmaf(x, x, offSum));
        }
    }
    offSum = Reduce<false>(offSum, partial);
    diagSum = Reduce<false>(diagSum, partial);
    return {offScale, offSum, diagScale, diagSum};
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void MeasureVF(LaunchParams shape, __gm__ float* matrix,
                                                                 __ubuf__ BlockScratch* local)
{
    asc_threadfence();
    const auto norms = Measure(shape, matrix, local->partial);
    if (!threadIdx.x)
    {
        auto* dst = matrix + shape.rotationOffset + 4 * shape.worker;
        asc_stcg(dst, norms.offScale);
        asc_stcg(dst + 1, norms.offSum);
        asc_stcg(dst + 2, norms.diagScale);
        asc_stcg(dst + 3, norms.diagSum);
    }
    asc_threadfence();
}

__simt_callee__ inline void Combine(float& scale, float& sum, __ubuf__ float* partial)
{
    const float maximum = Reduce<true>(scale, partial);
    const float ratio = scale / maximum;
    sum = Reduce<false>(sum * ratio * ratio, partial);
    scale = maximum;
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void DecideVF(LaunchParams shape, __gm__ float* rotations, int sweeps,
                                                                __ubuf__ BlockScratch* local)
{
    asc_threadfence();
    Norms total{};
    if (threadIdx.x < shape.workers)
    {
        auto* src = rotations + 4 * threadIdx.x;
        total = {asc_ldcg(src), asc_ldcg(src + 1), asc_ldcg(src + 2), asc_ldcg(src + 3)};
    }
    Combine(total.offScale, total.offSum, local->partial);
    Combine(total.diagScale, total.diagSum, local->partial);
    if (!threadIdx.x)
    {
        Decide(shape, sweeps, total, &local->state);
        auto* decision = reinterpret_cast<__gm__ Step*>(rotations);
        asc_stcg(&decision->action, local->state.action);
        asc_stcg(&decision->scale, local->state.scale);
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(WARP) void ReadStepVF(__gm__ Step* step, __ubuf__ Step* local)
{
    asc_threadfence();
    if (threadIdx.x == 0)
    {
        local->action = asc_ldcg(&step->action);
        local->scale = asc_ldcg(&step->scale);
    }
}

__aicore__ inline int ReadAction(__gm__ float* rotations)
{
    using namespace AscendC;
    GlobalTensor<int> action;
    action.SetGlobalBuffer(&reinterpret_cast<__gm__ Step*>(rotations)->action);
    DataCacheCleanAndInvalid<int, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(action);
    return action.GetValue(0);
}

// Each group publishes its decision in its own rotation buffer. Finished groups
// retain that decision while the remaining groups keep sweeping.
__aicore__ inline bool CheckConvergence(LaunchParams shape, __gm__ float* work, __gm__ float* base, int groups,
                                        int sweeps, bool assigned, __ubuf__ BlockScratch* local, Step& step)
{
    using namespace AscendC;
    auto* rotations = work + shape.rotationOffset;
    if ASCEND_IS_AIV
    {
        const bool measure = assigned && step.action == SWEEP;
        if (measure) asc_vf_call<MeasureVF>(dim3(THREADS), shape, work, local);
        SyncAll();
        if (measure && shape.worker == 0) asc_vf_call<DecideVF>(dim3(THREADS), shape, rotations, sweeps, local);
    }
    SyncAll<false>();
    auto* decision = reinterpret_cast<__gm__ Step*>(rotations);
    if ASCEND_IS_AIV
    {
        asc_vf_call<ReadStepVF>(dim3(WARP), decision, &local->step);
        SyncPipes<HardEvent::V_S>();
        step = {local->step.action, local->step.scale};
    }
    if ASCEND_IS_AIC
    {
        step.action = ReadAction(rotations);
    }
    bool anyActive = step.action == SWEEP;
    if (!anyActive && groups > 1)
    {
        for (int group = 0; group < groups; ++group)
        {
            if (ReadAction(base + 2LL * group * shape.workStride + shape.rotationOffset) == SWEEP)
            {
                anyActive = true;
                break;
            }
        }
    }
    // All cores must finish reading decisions before any panel overwrites them.
    SyncAll<false>();
    return anyActive;
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void ScaleVF(LaunchParams shape, __gm__ float* work, float scale)
{
    const uint32_t plane = shape.order * shape.order;
    for (uint32_t k = shape.worker * THREADS + threadIdx.x; k < plane; k += shape.workers * THREADS)
    {
        asc_stcg(work + k, asc_ldcg(work + k) * scale);
        asc_stcg(work + plane + k, asc_ldcg(work + plane + k) * scale);
    }
    asc_threadfence();
}

// Stable ranks map repeated eigenvalues to distinct output columns.
template <typename Pointer>
__simt_callee__ inline int Rank(Pointer matrix, int n, int m, int col, float value)
{
    int before = 0;
    for (int k = threadIdx.x % WARP; k < n; k += WARP)
    {
        const float other = Read(matrix + k * (m + 1));
        before += other < value || (other == value && k < col);
    }
    return asc_reduce_add(before);
}

// Normalize each output column after the repeated FP32 block products.
template <typename Pointer>
__simt_callee__ inline float ColumnScale(Pointer column, int n, int m)
{
    if (m <= PANEL) return 1.0f;
    float normSq = 0.0f;
    for (int row = threadIdx.x % WARP; row < n; row += WARP)
    {
        const float x = Read(column + row);
        normSq = fmaf(x, x, normSq);
        const float y = Read(column + m * m + row);
        normSq = fmaf(y, y, normSq);
    }
    return 1.0f / sqrtf(asc_reduce_add(normSq));
}

// Final residual, eigenvalue ordering and eigenvector output.
template <typename Pointer>
__simt_callee__ inline void Finish(LaunchParams shape, Pointer matrix, Pointer vectors, __gm__ float* work,
                                   __gm__ float* a, __gm__ float* w, __gm__ int* info, __ubuf__ State* state,
                                   int sweeps, Step step)
{
    if (shape.worker == 0 && threadIdx.x == 0)
    {
        auto* result = reinterpret_cast<__gm__ Result*>(work + shape.rotationOffset);
        asc_stcg(&result->offScale, state->offScale);
        asc_stcg(&result->offSum, state->offSum);
        asc_stcg(&result->scale, step.scale);
        asc_stcg(&result->sweeps, sweeps);
        asc_stcg(info, step.action == CONVERGED ? 0 : shape.n + 1);
    }
    if (step.action == NONFINITE) return;
    const int m = shape.order;
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    for (int col = shape.worker * (THREADS / WARP) + warp; col < shape.n; col += shape.workers * (THREADS / WARP))
    {
        const float value = Read(matrix + col * (m + 1));
        const int dest = shape.sortEig ? Rank(matrix, shape.n, m, col, value) : col;
        if (lane == 0) w[dest] = value / step.scale;
        if (shape.vectors)
        {
            auto* column = vectors + col * m;
            const float factor = ColumnScale(column, shape.n, m);
            for (int row = lane; row < shape.n; row += WARP)
            {
                const int64_t index = (int64_t(dest) * shape.lda + row) * 2;
                a[index] = factor * Read(column + row);
                a[index + 1] = factor * Read(column + m * m + row);
            }
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void FinishVF(LaunchParams shape, __gm__ float* work, __gm__ float* a,
                                                                __gm__ float* w, __gm__ int* info,
                                                                __ubuf__ State* state, int sweeps, Step step)
{
    auto* vectors = work + shape.order * shape.order * 2U;
    Finish(shape, work, vectors, work, a, w, info, state, sweeps, step);
}

}  // namespace
}  // namespace Cheevj
