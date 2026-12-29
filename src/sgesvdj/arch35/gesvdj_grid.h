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
#include "gesvdj_parallel.h"

namespace GesvdjParallel
{
// Each stage touches disjoint column pairs. Bypass private caches so the
// next stage can consume a column produced by any other core.
template <bool C>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void Stage(__gm__ const float* a, __gm__ float* b, __gm__ float* right,
                                                           __ubuf__ float* scratch, int rows, int cols, int lda,
                                                           bool swap, bool vectors, int stage, int blocks, float stop)
{
    Columns<C, __gm__ float*, true> data{b, rows}, basis{right, cols};
    if (stage != -2) data.inverseScale = scratch[cols + 2 * Warps + 1];
    int worker = blockIdx.x * Threads + threadIdx.x;
    if (stage == -2)
    {
        float factor = InputScale<false, C>(a, rows, cols, lda, swap, scratch);
        for (int64_t k = worker; k < int64_t(rows) * cols; k += blocks * Threads)
        {
            int i = k % rows, j = k / rows;
            Z x = Read<C>(a, swap ? int64_t(i) * lda + j : int64_t(j) * lda + i);
            data.Set(j, i, Scale(swap ? Conj(x) : x, factor));
        }
        if (vectors)
            for (int k = worker; k < cols * cols; k += blocks * Threads)
                basis.Set(k / cols, k % cols, {k % cols == k / cols ? 1.f : 0.f, 0});
    }
    else if (stage == -1)
    {
        data.Measure(scratch, cols, stop);
    }
    else
    {
        int ring = cols + (cols & 1) - 1;
        for (int k = worker / 32; k <= ring / 2; k += blocks * Warps)
        {
            int p = k == 0 ? ring : (stage + k) % ring;
            int q = (stage + ring - k) % ring;
            if (p < cols) data.Rotate(p, q, basis, vectors, stage == 0 ? scratch : nullptr);
        }
    }
    asc_threadfence();
}

template <bool C>
__aicore__ inline void Grid(__gm__ const float* a, __gm__ float* b, __gm__ float* right, __ubuf__ float* scratch,
                            int rows, int cols, int lda, bool swap, bool vectors, float tolerance, int limit)
{
    int blocks = AscendC::GetBlockNum(), sweeps = 0, stage = -2;
    for (;;)
    {
        asc_vf_call<Stage<C>>(dim3{Threads, 1, 1}, a, b, right, scratch, rows, cols, lda, swap, vectors, stage, blocks,
                              sweeps < limit ? tolerance : FLT_MAX);
        AscendC::SyncAll();
        if (stage == -1)
        {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            if (!(scratch[cols] > tolerance) || sweeps >= limit) break;
            ++sweeps;
        }
        if (++stage == cols + (cols & 1) - 1) stage = -1;
    }
    reinterpret_cast<__ubuf__ int*>(scratch + cols + 2 * Warps)[0] = sweeps;
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
}
}  // namespace GesvdjParallel
