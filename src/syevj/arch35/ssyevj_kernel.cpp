/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ssyevj_kernel.h"
#include "ssyevj_cube.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/math_functions.h"

namespace Syevj
{
namespace
{
__simt_callee__ inline float Input(LaunchParams shape, const __gm__ float* a, int row, int col)
{
    if (row >= shape.n || col >= shape.n) return 0.0f;
    const bool reflect = shape.upper ? row > col : row < col;
    return a[reflect ? int64_t(row) * shape.lda + col : int64_t(col) * shape.lda + row];
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void InitializeVF(LaunchParams shape, const __gm__ float* a,
                                                                    __gm__ float* work)
{
    const int m = shape.order;
    for (uint32_t k = blockIdx.x * THREADS + threadIdx.x; k < m * m; k += shape.vectorCores * THREADS)
    {
        const int row = k % m;
        const int col = k / m;
        asc_stcg(work + k, Input(shape, a, row, col));
        if (k < m) asc_stcg(work + shape.rotationOffset - m + k, 0.0f);
        if (shape.vectors) asc_stcg(work + m * m + k, row == col ? 1.0f : 0.0f);
    }
    asc_threadfence();
}

// Convergence checks and scaled Frobenius norms.
// Compare squared norms without FP64 instructions or forming an FP32 norm
// that may overflow. Keep the leading bit of each nonzero fraction at bit 63.
__simt_callee__ inline Scaled Multiply(Scaled a, Scaled b)
{
    const uint64_t high = __umul64hi(a.fraction, b.fraction);
    if (!high) return {};
    const int shift = __clz(static_cast<long long>(high));
    // Retain the bits carried in from the low word, including when the tolerance is exactly one.
    const uint64_t carry = shift ? (a.fraction * b.fraction) >> (64 - shift) : 0;
    return {(high << shift) | carry, a.exponent + b.exponent - shift};
}

__simt_callee__ inline Scaled Add(Scaled a, Scaled b)
{
    if (!a.fraction) return b;
    if (!b.fraction) return a;
    if (a.exponent < b.exponent)
    {
        const Scaled tmp = a;
        a = b;
        b = tmp;
    }
    const int shift = a.exponent - b.exponent;
    const uint64_t sum = a.fraction + (shift < 64 ? b.fraction >> shift : 0);
    if (sum < a.fraction) return {(uint64_t{1} << 63) | (sum >> 1), a.exponent + 1};
    return {sum, a.exponent};
}

__simt_callee__ inline Scaled SquaredNorm(float scale, float sum)
{
    if (sum == 0.0f) return {};
    int scaleExp, sumExp;
    const uint64_t a = static_cast<uint32_t>(frexpf(scale, &scaleExp) * 0x1p24f);
    const uint64_t b = static_cast<uint32_t>(frexpf(sum, &sumExp) * 0x1p24f);
    // a*a and b have 48 and 24 fractional bits respectively.
    return Multiply({(a * a) << 16, 2 * scaleExp}, {b << 40, sumExp});
}

__simt_callee__ inline bool Converged(Scaled residual, Scaled limit)
{
    if (!residual.fraction || !limit.fraction) return !residual.fraction;
    return residual.exponent == limit.exponent ? residual.fraction <= limit.fraction
                                               : residual.exponent < limit.exponent;
}

enum Action : int
{
    SWEEP,
    CONVERGED,
    NONFINITE
};

// Block zero owns the stopping threshold and final norm.
struct State
{
    Scaled limit;
    float scale;
    float offScale;
    float offSum;
    int action;
};

struct Step
{
    int action;
    float scale;
};

struct BlockScratch
{
    float partial[THREADS / WARP];
    State state;
    Step step;
};

static_assert(sizeof(Step) <= sizeof(Result), "The broadcast must fit in the result area");

struct Norms
{
    float offScale;
    float offSum;
    float diagScale;
    float diagSum;
};

static_assert(THREADS * sizeof(Norms) <= PANEL * PANEL * sizeof(float),
              "The partial norms must fit in one rotation panel");

__simt_callee__ inline void Decide(LaunchParams shape, int sweeps, Norms norms, __ubuf__ State* state)
{
    const float offScale = norms.offScale;
    const float offSum = norms.offSum;
    const float diagScale = norms.diagScale;
    const float diagSum = norms.diagSum;
    state->offScale = offScale;
    state->offSum = offSum;
    if (sweeps == 0) state->scale = 1.0f;
    int action = NONFINITE;
    if (isfinite(offScale) && isfinite(offSum) && isfinite(diagSum) && isfinite(diagScale / state->scale))
    {
        const Scaled residual = SquaredNorm(offScale, offSum);
        if (sweeps == 0)
        {
            const Scaled original = Add(residual, SquaredNorm(diagScale, diagSum));
            const Scaled limit = Multiply(original, shape.toleranceSquared);
            state->limit.fraction = limit.fraction;
            state->limit.exponent = limit.exponent;
        }
        const Scaled limit{state->limit.fraction, state->limit.exponent};
        action = Converged(residual, limit) ? CONVERGED : SWEEP;
        if (sweeps == 0 && action == SWEEP)
        {
            // Apply the same power of two to the matrix and the stopping threshold.
            const float peak = fmaxf(offScale, diagScale);
            const int shift = peak > 0x1p96f ? -64 : (peak < 0x1p-64f ? 96 : 0);
            state->scale = ldexpf(1.0f, shift);
            state->limit.exponent += 2 * shift;
        }
    }
    state->action = action;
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

template <typename Pointer>
__simt_callee__ inline Norms Measure(LaunchParams shape, Pointer matrix, __ubuf__ float* partial)
{
    const int m = shape.order;
    const uint32_t first = blockIdx.x * THREADS + threadIdx.x;
    const uint32_t stride = shape.vectorCores * THREADS;
    float diagonal = 0.0f;
    float off = 0.0f;
    for (uint32_t k = first; k < m * m; k += stride)
    {
        const float magnitude = fabsf(Read(matrix + k));
        if (k % (m + 1) == 0)
            diagonal = fmaxf(diagonal, magnitude);
        else
            off = fmaxf(off, magnitude);
    }
    // Scale the two sums independently, so a small residual survives even with a large diagonal.
    const float offScale = fmaxf(Reduce<true>(off, partial), 0x1p-126f);
    const float diagScale = fmaxf(Reduce<true>(diagonal, partial), 0x1p-126f);
    float offSum = 0.0f;
    float diagSum = 0.0f;
    for (uint32_t k = first; k < m * m; k += stride)
    {
        if (k % (m + 1) != 0)
        {
            const float x = Read(matrix + k) / offScale;
            offSum = fmaf(x, x, offSum);
        }
        else
        {
            const float x = Read(matrix + k) / diagScale;
            diagSum = fmaf(x, x, diagSum);
        }
    }
    offSum = Reduce<false>(offSum, partial);
    diagSum = Reduce<false>(diagSum, partial);
    return {offScale, offSum, diagScale, diagSum};
}

// Rotation storage is free between sweeps. Each AIV publishes a pair of scaled sums there.
__simt_vf__ __aicore__ __launch_bounds__(THREADS) void MeasureVF(LaunchParams shape, __gm__ float* work,
                                                                 __ubuf__ BlockScratch* local)
{
    asc_threadfence();
    const Norms norms = Measure(shape, work, local->partial);
    if (threadIdx.x == 0)
    {
        auto* dst = reinterpret_cast<__gm__ Norms*>(work + shape.rotationOffset) + blockIdx.x;
        asc_stcg(&dst->offScale, norms.offScale);
        asc_stcg(&dst->offSum, norms.offSum);
        asc_stcg(&dst->diagScale, norms.diagScale);
        asc_stcg(&dst->diagSum, norms.diagSum);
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

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void DecideVF(LaunchParams shape, __gm__ float* work, int sweeps,
                                                                __ubuf__ BlockScratch* local)
{
    asc_threadfence();
    Norms norms{};
    if (threadIdx.x < shape.vectorCores)
    {
        auto* src = reinterpret_cast<__gm__ Norms*>(work + shape.rotationOffset) + threadIdx.x;
        norms = {asc_ldcg(&src->offScale), asc_ldcg(&src->offSum), asc_ldcg(&src->diagScale), asc_ldcg(&src->diagSum)};
    }
    Combine(norms.offScale, norms.offSum, local->partial);
    Combine(norms.diagScale, norms.diagSum, local->partial);
    if (threadIdx.x == 0)
    {
        Decide(shape, sweeps, norms, &local->state);
        auto* step = reinterpret_cast<__gm__ Step*>(work + shape.rotationOffset);
        asc_stcg(&step->action, local->state.action);
        asc_stcg(&step->scale, local->state.scale);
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

// Local Jacobi rotations for both the small and blocked kernels.
struct Rotation
{
    float sine;
    float halfTangent;
};

// Accumulate the many small eigenvalue corrections lost when rounded to the current diagonal.
__simt_callee__ inline void AddDiagonal(__ubuf__ float* diagonal, __ubuf__ float* low, float value, float increment)
{
    const float sum = value + increment;
    const float part = sum - value;
    *low = (value - (sum - part)) + (increment - part);
    *diagonal = sum;
}

__simt_callee__ inline Rotation Diagonalize(__ubuf__ float* matrix, __ubuf__ float* low, int m, Pair pair)
{
    const int p = pair.p;
    const int q = pair.q;
    const float b = matrix[q * m + p];
    if (b == 0.0f) return {0.0f, 0.0f};

    const float x = matrix[p * (m + 1)];
    const float y = matrix[q * (m + 1)];
    const float xLow = low[p];
    const float yLow = low[q];
    // Compute the small root of b*t*t + (y-x)*t - b = 0 without squaring unscaled values.
    const float h = ((y - x) + (yLow - xLow)) * 0.5f;
    const float scale = fmaxf(fmaxf(fabsf(h), fabsf(b)), 0x1p-126f);
    const float d = h / scale;
    const float z = b / scale;
    const float radius = sqrtf(fmaf(d, d, z * z));
    const float tangent = z / (d < 0.0f ? d - radius : d + radius);
    const float length = sqrtf(fmaf(tangent, tangent, 1.0f));
    AddDiagonal(matrix + p * (m + 1), low + p, x, fmaf(-tangent, b, xLow));
    AddDiagonal(matrix + q * (m + 1), low + q, y, fmaf(tangent, b, yLow));
    matrix[q * m + p] = 0.0f;
    matrix[p * m + q] = 0.0f;
    return {tangent / length, tangent / (1.0f + length)};
}

// The half-angle form retains the cosine correction for rotations close to identity.
__simt_callee__ inline void Rotate(float& x, float& y, Rotation r)
{
    const float old = x;
    x = fmaf(-r.sine, fmaf(r.halfTangent, old, y), old);
    y = fmaf(r.sine, fmaf(-r.halfTangent, y, old), y);
}

// The same UB panel holds a complete small problem, or the two diagonal tiles and
// their coupling. In the latter case vectors accumulates the local transformation J.
struct Panel
{
    float matrix[PANEL * PANEL];
    float vectors[PANEL * PANEL];
    float low[PANEL];
    Rotation rotations[TILE];
};

__simt_callee__ inline void UpdateTile(__ubuf__ float* matrix, int m, Pair rows, Pair cols, Rotation left,
                                       Rotation right)
{
    float a = matrix[cols.p * m + rows.p];
    float b = matrix[cols.q * m + rows.p];
    float c = matrix[cols.p * m + rows.q];
    float d = matrix[cols.q * m + rows.q];
    Rotate(a, b, right);
    Rotate(c, d, right);
    Rotate(a, c, left);
    Rotate(b, d, left);
    // One owner writes both triangles so that they agree bit for bit.
    matrix[cols.p * m + rows.p] = matrix[rows.p * m + cols.p] = a;
    matrix[cols.q * m + rows.p] = matrix[rows.p * m + cols.q] = b;
    matrix[cols.p * m + rows.q] = matrix[rows.q * m + cols.p] = c;
    matrix[cols.q * m + rows.q] = matrix[rows.q * m + cols.q] = d;
}

// The first stage visits all within-tile pairs as well as the first set of
// cross-tile pairs. Subsequent stages need only the TILE cyclic diagonals.
__simt_callee__ inline Pair LocalPair(int m, bool full, int round, int i)
{
    return full ? Pivot(m, round, i) : Pair{i, TILE + (i + round) % TILE};
}

__simt_callee__ inline void LocalSweep(__ubuf__ Panel* panel, int m, bool full, bool vectors)
{
    const int i = threadIdx.x % TILE;
    const int j = threadIdx.x / TILE;
    const int pairs = m / 2;
    for (int round = 0; round < (full ? m - 1 : TILE); ++round)
    {
        if (j == 0 && i < pairs)
        {
            const auto r = Diagonalize(panel->matrix, panel->low, m, LocalPair(m, full, round, i));
            panel->rotations[i].sine = r.sine;
            panel->rotations[i].halfTangent = r.halfTangent;
        }
        asc_syncthreads();
        if (i < pairs && j < pairs)
        {
            const Pair cols = LocalPair(m, full, round, j);
            const Rotation right{panel->rotations[j].sine, panel->rotations[j].halfTangent};
            if (i < j)
            {
                const Rotation left{panel->rotations[i].sine, panel->rotations[i].halfTangent};
                UpdateTile(panel->matrix, m, LocalPair(m, full, round, i), cols, left, right);
            }
            if (vectors)
            {
                for (int row = i; row < m; row += pairs)
                {
                    float x = panel->vectors[cols.p * m + row];
                    float y = panel->vectors[cols.q * m + row];
                    Rotate(x, y, right);
                    panel->vectors[cols.p * m + row] = x;
                    panel->vectors[cols.q * m + row] = y;
                }
            }
        }
        asc_syncthreads();
    }
}

__simt_callee__ inline int GlobalIndex(Pair tiles, int k) { return (k < TILE ? tiles.p : tiles.q) * TILE + k % TILE; }

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void PanelVF(LaunchParams shape, __gm__ float* work, int stage,
                                                               __ubuf__ Panel* panel)
{
    asc_threadfence();
    const int m = shape.order;
    auto* low = work + shape.rotationOffset - m;
    for (int pair = blockIdx.x; pair < m / PANEL; pair += shape.vectorCores)
    {
        const Pair tiles = Pivot(m / TILE, stage, pair);
        for (int k = threadIdx.x; k < PANEL * PANEL; k += THREADS)
        {
            const int row = k % PANEL;
            const int col = k / PANEL;
            panel->matrix[k] = asc_ldcg(work + GlobalIndex(tiles, col) * m + GlobalIndex(tiles, row));
            panel->vectors[k] = row == col ? 1.0f : 0.0f;
        }
        if (threadIdx.x < PANEL) panel->low[threadIdx.x] = asc_ldcg(low + GlobalIndex(tiles, threadIdx.x));
        asc_syncthreads();
        LocalSweep(panel, PANEL, stage == 0, true);
        auto* rotation = work + shape.rotationOffset + pair * PANEL * PANEL;
        for (int k = threadIdx.x; k < PANEL * PANEL; k += THREADS)
        {
            const int row = GlobalIndex(tiles, k % PANEL);
            const int col = GlobalIndex(tiles, k / PANEL);
            asc_stcg(work + col * m + row, panel->matrix[k]);
            asc_stcg(rotation + k, panel->vectors[k]);
        }
        if (threadIdx.x < PANEL) asc_stcg(low + GlobalIndex(tiles, threadIdx.x), panel->low[threadIdx.x]);
        asc_syncthreads();
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void ScaleVF(LaunchParams shape, __gm__ float* work, float scale)
{
    const int m = shape.order;
    for (uint32_t k = blockIdx.x * THREADS + threadIdx.x; k < m * m; k += shape.vectorCores * THREADS)
        asc_stcg(work + k, asc_ldcg(work + k) * scale);
    asc_threadfence();
}

// Synchronize the AIV and AIC workers between panel rotations and block updates.
__aicore__ inline Step CheckConvergence(LaunchParams shape, __gm__ float* work, int sweeps,
                                        __ubuf__ BlockScratch* local)
{
    using namespace AscendC;
    if ASCEND_IS_AIV
    {
        asc_vf_call<MeasureVF>(dim3(THREADS), shape, work, local);
        SyncAll();
        if (GetBlockIdx() == 0) asc_vf_call<DecideVF>(dim3(THREADS), shape, work, sweeps, local);
    }
    SyncAll<false>();
    auto* step = reinterpret_cast<__gm__ Step*>(work + shape.rotationOffset);
    Step next{};
    if ASCEND_IS_AIV
    {
        asc_vf_call<ReadStepVF>(dim3(WARP), step, &local->step);
        SyncPipes<HardEvent::V_S>();
        next = {local->step.action, local->step.scale};
    }
    if ASCEND_IS_AIC
    {
        GlobalTensor<int> decision;
        decision.SetGlobalBuffer(&step->action);
        DataCacheCleanAndInvalid<int, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(decision);
        next.action = decision.GetValue(0);
    }
    // All cores must consume the decision before the rotation array can be reused.
    SyncAll<false>();
    return next;
}

__aicore__ inline void Sweep(LaunchParams shape, __gm__ float* work, float scale, __ubuf__ Panel* panel)
{
    if ASCEND_IS_AIV
    {
        if (scale != 1.0f)
        {
            asc_vf_call<ScaleVF>(dim3(THREADS), shape, work, scale);
            AscendC::SyncAll();
        }
    }
    // Each stage partitions A into disjoint diagonal panels for the AIVs.
    // AICs then apply the same rotations to the remaining blocks and to Q.
    for (int stage = 0; stage < shape.order / TILE - 1; ++stage)
    {
        if ASCEND_IS_AIV
        {
            asc_vf_call<PanelVF>(dim3(THREADS), shape, work, stage, panel);
        }
        AscendC::SyncAll<false>();
        if ASCEND_IS_AIC
        {
            ApplyCube(shape, work, stage);
        }
        AscendC::SyncAll<false>();
    }
}

// Final residual, eigenvalue ordering and eigenvector output.
template <typename Pointer>
__simt_callee__ inline void Finish(LaunchParams shape, Pointer matrix, Pointer vectors, __gm__ float* work,
                                   __gm__ float* a, __gm__ float* w, __gm__ int* info, __ubuf__ State* state,
                                   int sweeps, Step step)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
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
    for (int col = blockIdx.x * (THREADS / WARP) + warp; col < shape.n; col += shape.vectorCores * (THREADS / WARP))
    {
        const float value = Read(matrix + col * (m + 1));
        // Stable ranks ensure repeated eigenvalues map to distinct output columns.
        int before = 0;
        for (int k = lane; k < shape.n; k += WARP)
        {
            const float other = Read(matrix + k * (m + 1));
            before += other < value || (other == value && k < col);
        }
        const int dest = asc_reduce_add(before);
        if (lane == 0) w[dest] = value / step.scale;
        if (shape.vectors)
        {
            // Normalize each output column after the repeated FP32 block products.
            float factor = 1.0f;
            if (m > PANEL)
            {
                float normSq = 0.0f;
                for (int row = lane; row < shape.n; row += WARP)
                {
                    const float x = Read(vectors + col * m + row);
                    normSq = fmaf(x, x, normSq);
                }
                factor = 1.0f / sqrtf(asc_reduce_add(normSq));
            }
            for (int row = lane; row < shape.n; row += WARP)
                a[int64_t(dest) * shape.lda + row] = factor * Read(vectors + col * m + row);
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void FinishVF(LaunchParams shape, __gm__ float* work, __gm__ float* a,
                                                                __gm__ float* w, __gm__ int* info,
                                                                __ubuf__ State* state, int sweeps, Step step)
{
    Finish(shape, work, work + shape.order * shape.order, work, a, w, info, state, sweeps, step);
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void SmallInitVF(LaunchParams shape, __gm__ float* a,
                                                                   __ubuf__ Panel* panel)
{
    const int m = shape.order;
    for (int k = threadIdx.x; k < m * m; k += THREADS)
    {
        panel->matrix[k] = Input(shape, a, k % m, k / m);
        if (shape.vectors) panel->vectors[k] = k % m == k / m ? 1.0f : 0.0f;
    }
    if (threadIdx.x < m) panel->low[threadIdx.x] = 0.0f;
    asc_syncthreads();
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void SmallMeasureVF(LaunchParams shape, __ubuf__ Panel* panel,
                                                                      int sweeps, __ubuf__ BlockScratch* local)
{
    const Norms norms = Measure(shape, panel->matrix, local->partial);
    if (threadIdx.x == 0) Decide(shape, sweeps, norms, &local->state);
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void SmallSweepVF(LaunchParams shape, __ubuf__ Panel* panel,
                                                                    float scale)
{
    const int m = shape.order;
    if (scale != 1.0f)
    {
        for (int k = threadIdx.x; k < m * m; k += THREADS) panel->matrix[k] *= scale;
        asc_syncthreads();
    }
    LocalSweep(panel, m, true, shape.vectors);
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void SmallFinishVF(LaunchParams shape, __gm__ float* a,
                                                                     __gm__ float* w, __gm__ float* work,
                                                                     __gm__ int* info, __ubuf__ Panel* panel,
                                                                     __ubuf__ State* state, int sweeps)
{
    const Step step{state->action, state->scale};
    Finish(shape, panel->matrix, panel->vectors, work, a, w, info, state, sweeps, step);
}

// Kernel entry points and host launch dispatch.
__global__ __aicore__ __vector__ void SmallKernel(LaunchParams shape, __gm__ float* a, __gm__ float* w,
                                                  __gm__ float* work, __gm__ int* info)
{
    AscendC::InitSocState();
    alignas(32) __ubuf__ uint8_t state[sizeof(BlockScratch)];
    alignas(32) __ubuf__ uint8_t panels[sizeof(Panel)];
    auto* local = reinterpret_cast<__ubuf__ BlockScratch*>(state);
    auto* panel = reinterpret_cast<__ubuf__ Panel*>(panels);
    asc_vf_call<SmallInitVF>(dim3(THREADS), shape, a, panel);
    int sweeps = 0;
    while (true)
    {
        asc_vf_call<SmallMeasureVF>(dim3(THREADS), shape, panel, sweeps, local);
        SyncPipes<AscendC::HardEvent::V_S>();
        if (local->state.action != SWEEP || sweeps == shape.maxSweeps) break;
        asc_vf_call<SmallSweepVF>(dim3(THREADS), shape, panel, sweeps == 0 ? local->state.scale : 1.0f);
        ++sweeps;
    }
    asc_vf_call<SmallFinishVF>(dim3(THREADS), shape, a, w, work, info, panel, &local->state, sweeps);
}

__global__ __mix__(1, 2) void SyevjKernel(LaunchParams shape, __gm__ float* a, __gm__ float* w, __gm__ float* work,
                                          __gm__ int* info)
{
    AscendC::InitSocState();
    alignas(32) __ubuf__ uint8_t state[sizeof(BlockScratch)];
    alignas(32) __ubuf__ uint8_t panels[sizeof(Panel)];
    auto* local = reinterpret_cast<__ubuf__ BlockScratch*>(state);
    auto* panel = reinterpret_cast<__ubuf__ Panel*>(panels);
    if ASCEND_IS_AIC
    {
        AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    }
    if ASCEND_IS_AIV
    {
        asc_vf_call<InitializeVF>(dim3(THREADS), shape, a, work);
        AscendC::SyncAll();
    }
    int sweeps = 0;
    Step step = CheckConvergence(shape, work, sweeps, local);
    while (step.action == SWEEP && sweeps < shape.maxSweeps)
    {
        Sweep(shape, work, sweeps == 0 ? step.scale : 1.0f, panel);
        ++sweeps;
        step = CheckConvergence(shape, work, sweeps, local);
    }
    if ASCEND_IS_AIV
    {
        asc_vf_call<FinishVF>(dim3(THREADS), shape, work, a, w, info, &local->state, sweeps, step);
    }
}
}  // namespace

void Launch(LaunchParams shape, float* a, float* w, float* work, int* info, uint32_t blocks, void* stream)
{
    if (shape.n <= PANEL)
        SmallKernel<<<1, nullptr, stream>>>(shape, a, w, work, info);
    else
        SyevjKernel<<<blocks, nullptr, stream>>>(shape, a, w, work, info);
}
}  // namespace Syevj
