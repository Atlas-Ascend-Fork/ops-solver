/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cheevj_tiling_data.h"
#include "cheevj_cube.h"

namespace Cheevj
{
namespace
{
struct MatrixView
{
    __gm__ float* a;
    __gm__ float* w;
    __gm__ float* work;
    __gm__ int* info;
};

// A and work cross the API as complex elements. Only the device view uses float offsets.
__aicore__ inline MatrixView MatrixAt(LaunchParams shape, MatrixView base, int64_t index, int64_t slot)
{
    return {base.a + 2 * index * shape.lda * shape.n, base.w + index * shape.n, base.work + 2 * slot * shape.workStride,
            base.info + index};
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void ScalarsVF(LaunchParams shape, __gm__ float* a, __gm__ float* w,
                                                                 __gm__ int* info, int block, int blocks)
{
    for (int64_t k = block * THREADS + threadIdx.x; k < shape.batchSize; k += blocks * THREADS)
    {
        auto* scalar = a + 2 * k * shape.lda;
        const float value = scalar[0];
        if (!isfinite(value))
        {
            info[k] = shape.n + 1;
            continue;
        }
        info[k] = 0;
        w[k] = value;
        if (shape.vectors)
        {
            scalar[0] = 1.0f;
            scalar[1] = 0.0f;
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void SmallInitVF(LaunchParams shape, const __gm__ float* a,
                                                                   __ubuf__ LocalPanel* panel)
{
    const int m = shape.order;
    for (int k = threadIdx.x; k < m * m; k += THREADS)
    {
        Store(panel->matrix, m, k, Input(shape, a, k % m, k / m));
        if (shape.vectors) Store(panel->vectors, m, k, {k % m == k / m ? 1.0f : 0.0f, 0.0f});
    }
    if (threadIdx.x < m) panel->low[threadIdx.x] = 0.0f;
    asc_syncthreads();
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void SmallMeasureVF(LaunchParams shape, __ubuf__ LocalPanel* panel,
                                                                      int sweeps, __ubuf__ BlockScratch* local)
{
    const Norms norms = Measure(shape, panel->matrix, local->partial);
    if (threadIdx.x == 0) Decide(shape, sweeps, norms, &local->state);
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void SmallSweepVF(LaunchParams shape, __ubuf__ LocalPanel* panel,
                                                                    float scale)
{
    const int m = shape.order;
    if (scale != 1.0f)
    {
        for (int k = threadIdx.x; k < 2 * m * m; k += THREADS) panel->matrix[k] *= scale;
        asc_syncthreads();
    }
    LocalSweep(panel, m, true, shape.vectors);
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void SmallFinishVF(LaunchParams shape, __gm__ float* a,
                                                                     __gm__ float* w, __gm__ float* work,
                                                                     __gm__ int* info, __ubuf__ LocalPanel* panel,
                                                                     __ubuf__ State* state, int sweeps)
{
    const Step step{state->action, state->scale};
    Finish(shape, panel->matrix, panel->vectors, work, a, w, info, state, sweeps, step);
}

__global__ __aicore__ __vector__ void CheevjSmallKernel(LaunchParams shape, __gm__ float* a, __gm__ float* w,
                                                        __gm__ float* work, __gm__ int* info)
{
    AscendC::InitSocState();
    if (!shape.workStride)
    {
        asc_vf_call<ScalarsVF>(dim3(THREADS), shape, a, w, info, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
        return;
    }
    alignas(32) __ubuf__ uint8_t state[sizeof(BlockScratch)];
    alignas(32) __ubuf__ uint8_t panels[sizeof(LocalPanel)];
    auto* local = reinterpret_cast<__ubuf__ BlockScratch*>(state);
    auto* panel = reinterpret_cast<__ubuf__ LocalPanel*>(panels);
    // One AIV owns a matrix in UB. Its rank within that matrix is always zero.
    for (int64_t k = AscendC::GetBlockIdx(); k < shape.batchSize; k += AscendC::GetBlockNum())
    {
        const auto view = MatrixAt(shape, {a, w, work, info}, k, k);
        asc_vf_call<SmallInitVF>(dim3(THREADS), shape, view.a, panel);
        int sweeps = 0;
        while (true)
        {
            asc_vf_call<SmallMeasureVF>(dim3(THREADS), shape, panel, sweeps, local);
            SyncPipes<AscendC::HardEvent::V_S>();
            if (local->state.action != SWEEP || sweeps == shape.maxSweeps) break;
            asc_vf_call<SmallSweepVF>(dim3(THREADS), shape, panel, sweeps == 0 ? local->state.scale : 1.0f);
            ++sweeps;
        }
        asc_vf_call<SmallFinishVF>(dim3(THREADS), shape, view.a, view.w, view.work, view.info, panel, &local->state,
                                   sweeps);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void InitializeVF(LaunchParams shape, const __gm__ float* a,
                                                                    __gm__ float* work)
{
    const int m = shape.order;
    const uint32_t plane = m * m;
    for (uint32_t k = shape.worker * THREADS + threadIdx.x; k < plane; k += shape.workers * THREADS)
    {
        const Complex z = Input(shape, a, k % m, k / m);
        asc_stcg(work + k, z.real);
        asc_stcg(work + plane + k, z.imag);
        if (k < m) asc_stcg(work + shape.rotationOffset - m + k, 0.0f);
        if (shape.vectors)
        {
            asc_stcg(work + 2 * plane + k, k % m == k / m ? 1.0f : 0.0f);
            asc_stcg(work + 3 * plane + k, 0.0f);
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(THREADS) void PanelVF(LaunchParams shape, __gm__ float* work, int stage,
                                                               __ubuf__ LocalPanel* panel)
{
    asc_threadfence();
    const int m = shape.order;
    auto* low = work + shape.rotationOffset - m;
    for (int pair = shape.worker; pair < m / PANEL; pair += shape.workers)
    {
        const Pair tiles = Pivot(m / TILE, stage, pair);
        for (int k = threadIdx.x; k < AREA; k += THREADS)
        {
            const int row = k % PANEL;
            const int col = k / PANEL;
            const int index = GlobalIndex(tiles, col) * m + GlobalIndex(tiles, row);
            panel->matrix[k] = asc_ldcg(work + index);
            panel->matrix[AREA + k] = asc_ldcg(work + m * m + index);
            panel->vectors[k] = row == col ? 1.0f : 0.0f;
            panel->vectors[AREA + k] = 0.0f;
        }
        if (threadIdx.x < PANEL) panel->low[threadIdx.x] = asc_ldcg(low + GlobalIndex(tiles, threadIdx.x));
        asc_syncthreads();
        // Make the pivot schedule constant throughout each SIMT loop.
        if (stage == 0)
            LocalSweep(panel, PANEL, true, true);
        else
            LocalSweep(panel, PANEL, false, true);
        auto* rotation = work + shape.rotationOffset + pair * 4 * AREA;
        for (int k = threadIdx.x; k < AREA; k += THREADS)
        {
            const int index = GlobalIndex(tiles, k / PANEL) * m + GlobalIndex(tiles, k % PANEL);
            asc_stcg(work + index, panel->matrix[k]);
            asc_stcg(work + m * m + index, panel->matrix[AREA + k]);
            const Complex j = Load(panel->vectors, PANEL, k);
            asc_stcg(rotation + k, j.real);
            asc_stcg(rotation + AREA + k, j.imag);
            asc_stcg(rotation + 2 * AREA + k, -j.imag);
            asc_stcg(rotation + 3 * AREA + k, -j.real);
        }
        if (threadIdx.x < PANEL) asc_stcg(low + GlobalIndex(tiles, threadIdx.x), panel->low[threadIdx.x]);
        asc_syncthreads();
    }
    asc_threadfence();
}

// AICs and AIVs are distributed independently. A short tail can leave surplus
// workers, which follow group zero's barriers without touching its matrix.
__aicore__ inline int AssignGroup(LaunchParams& shape, JacobiBatch::WavePlan wave)
{
    auto workers = wave.cube;
    if ASCEND_IS_AIV
    {
        workers = wave.vector;
    }
    const int index = AscendC::GetBlockIdx();
    const int wide = workers.perGroup + 1;
    const int split = workers.extraGroups * wide;
    const int group = index < split ? index / wide : (index - workers.extraGroups) / workers.perGroup;
    const int begin = group * workers.perGroup + (group < workers.extraGroups ? group : workers.extraGroups);
    shape.worker = index - begin;
    shape.workers = workers.perGroup + (group < workers.extraGroups);
    return group;
}

__aicore__ inline void Sweep(LaunchParams shape, __gm__ float* work, bool active, __ubuf__ LocalPanel* panel)
{
    for (int stage = 0; stage < shape.order / TILE - 1; ++stage)
    {
        if ASCEND_IS_AIV
        {
            if (active && shape.worker < shape.order / PANEL)
                asc_vf_call<PanelVF>(dim3(THREADS), shape, work, stage, panel);
        }
        AscendC::SyncAll<false>();
        if ASCEND_IS_AIC
        {
            if (active) ApplyCube(shape, work, stage);
        }
        AscendC::SyncAll<false>();
    }
}

__aicore__ inline void SolveWave(LaunchParams shape, JacobiBatch::WavePlan wave, MatrixView base,
                                 __ubuf__ BlockScratch* local, __ubuf__ LocalPanel* panel)
{
    const int group = AssignGroup(shape, wave);
    const bool assigned = group < wave.groups;
    const auto view = assigned ? MatrixAt(shape, base, group, group) : base;
    if ASCEND_IS_AIV
    {
        if (assigned) asc_vf_call<InitializeVF>(dim3(THREADS), shape, view.a, view.work);
        AscendC::SyncAll();
    }

    Step step{SWEEP, 1.0f};
    int sweeps = 0;
    for (int round = 0;; ++round)
    {
        // Include the convergence test immediately after the last allowed sweep.
        if (!CheckConvergence(shape, view.work, base.work, wave.groups, sweeps, assigned, local, step) ||
            round == shape.maxSweeps)
            break;
        const bool active = assigned && step.action == SWEEP;
        if ASCEND_IS_AIV
        {
            // Scaling varies by matrix. Every AIV must still reach the same barrier.
            if (round == 0 && (wave.groups > 1 || step.scale != 1.0f))
            {
                if (active && step.scale != 1.0f) asc_vf_call<ScaleVF>(dim3(THREADS), shape, view.work, step.scale);
                AscendC::SyncAll();
            }
        }
        Sweep(shape, view.work, active, panel);
        if (active) ++sweeps;
    }
    if ASCEND_IS_AIV
    {
        if (assigned)
            asc_vf_call<FinishVF>(dim3(THREADS), shape, view.work, view.a, view.w, view.info, &local->state, sweeps,
                                  step);
    }
}

__global__ __mix__(1, 2) void CheevjKernel(LaunchParams shape, __gm__ float* a, __gm__ float* w, __gm__ float* work,
                                           __gm__ int* info, JacobiBatch::MixedPlan mixed)
{
    AscendC::InitSocState();
    alignas(32) __ubuf__ uint8_t state[sizeof(BlockScratch)];
    alignas(32) __ubuf__ uint8_t panels[sizeof(LocalPanel)];
    auto* local = reinterpret_cast<__ubuf__ BlockScratch*>(state);
    auto* panel = reinterpret_cast<__ubuf__ LocalPanel*>(panels);
    if ASCEND_IS_AIC
    {
        AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    }
    const int capacity = mixed.full.groups;
    for (int64_t first = 0; first < shape.batchSize; first += capacity)
    {
        const auto wave = shape.batchSize - first < capacity ? mixed.tail : mixed.full;
        // Wait for the previous FinishVF before overwriting its matrices in a reused workspace.
        if (shape.reuseWorkspace && first != 0) AscendC::SyncAll();
        const auto base = MatrixAt(shape, {a, w, work, info}, first, shape.reuseWorkspace ? 0 : first);
        SolveWave(shape, wave, base, local, panel);
    }
}
}  // namespace

void Launch(LaunchParams shape, aclsolverFloatComplex* a, float* w, aclsolverFloatComplex* work, int* info,
            uint32_t blocks, JacobiBatch::MixedPlan mixed, void* stream)
{
    auto* matrix = reinterpret_cast<float*>(a);
    auto* scratch = reinterpret_cast<float*>(work);
    if (shape.n <= PANEL)
        CheevjSmallKernel<<<blocks, nullptr, stream>>>(shape, matrix, w, scratch, info);
    else
        CheevjKernel<<<blocks, nullptr, stream>>>(shape, matrix, w, scratch, info, mixed);
}
}  // namespace Cheevj
