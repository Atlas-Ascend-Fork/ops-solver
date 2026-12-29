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
template <bool C>
using Panel = Columns<C, __ubuf__ float*>;

// Form the upper triangle of (A D^-1)^H (A D^-1), where D holds
// column norms. Never square the input scale in FP32.
template <bool C, class Ptr>
__simt_callee__ inline void Gram(Columns<C, Ptr> data, Panel<C> r, __ubuf__ float* norms)
{
    int n = r.rows;
    for (int k = threadIdx.x / 32; k < n * n; k += Warps)
    {
        int i = k % n, j = k / n;
        Z value = i < j ? data.Dot(i, j, norms[i], norms[j]) : Z{i == j ? 1.f : 0.f, 0};
        if (threadIdx.x % 32 == 0) r.Set(j, i, value);
    }
    asc_syncthreads();
}

// Cholesky QR only supplies a preconditioner. Reject small pivots and
// poorly separated scales before using the triangular factor.
template <bool C>
__simt_callee__ inline bool Compress(Panel<C> r, __ubuf__ float* norms)
{
    int n = r.rows;
    for (int k = 0; k < n; ++k)
    {
        float pivot = r.Get(k, k).r;
        if (!(pivot > 0.25f)) return false;
        float d = sqrtf(pivot);
        asc_syncthreads();
        int j = k + threadIdx.x;
        if (j < n) r.Set(j, k, j == k ? Z{d, 0} : Div(r.Get(j, k), d));
        asc_syncthreads();
        for (int t = threadIdx.x; t < n * n; t += Threads)
        {
            int row = t % n, col = t / n;
            if (row > k && row <= col)
            {
                Z delta = Mul(Conj(r.Get(row, k)), r.Get(col, k));
                r.Set(col, row, Add(r.Get(col, row), Scale(delta, -1)));
            }
        }
        asc_syncthreads();
    }
    for (int t = threadIdx.x; t < n * n; t += Threads) r.Set(t / n, t % n, Scale(r.Get(t / n, t % n), norms[t / n]));
    asc_syncthreads();
    return true;
}

__simt_callee__ inline bool Balanced(__ubuf__ float* norms, int n)
{
    float low = FLT_MAX, high = 0;
    for (int i = 0; i < n; ++i)
    {
        low = fminf(low, norms[i]);
        high = fmaxf(high, norms[i]);
    }
    return low > FLT_MIN && high < FLT_MAX / 16 && low > 0.1f * high;
}

// Apply the compressed right basis to the original input. Adjacent lanes
// compute adjacent rows and reuse each input element across two columns.
template <bool C, class Ptr>
__simt_callee__ inline void Multiply(__gm__ const float* a, int lda, bool swap, Panel<C> v, Columns<C, Ptr> data)
{
    int n = v.rows;
    for (int64_t t = threadIdx.x; t < int64_t(data.rows) * (n / 2); t += Threads)
    {
        int i = t % data.rows, j = 2 * (t / data.rows);
        Z y = {0, 0}, z = {0, 0};
        for (int k = 0; k < n; ++k)
        {
            Z x = Read<C>(a, swap ? int64_t(i) * lda + k : int64_t(k) * lda + i);
            if (swap) x = Conj(x);
            y = Add(y, Mul(x, v.Get(j, k)));
            z = Add(z, Mul(x, v.Get(j + 1, k)));
        }
        data.Set(j, i, y);
        data.Set(j + 1, i, z);
    }
    asc_syncthreads();
}

template <bool C, class Ptr>
__simt_callee__ inline int Precondition(Columns<C, Ptr> data, Panel<C> r, Panel<C> v, __ubuf__ float* scratch,
                                        float tolerance, int limit)
{
    int n = r.rows;
    if (!(scratch[n] > tolerance) || !Balanced(scratch, n)) return 0;
    Gram(data, r, scratch);
    if (!Compress(r, scratch)) return 0;
    for (int k = threadIdx.x; k < n * n; k += Threads) v.Set(k / n, k % n, {k % n == k / n ? 1.f : 0.f, 0});
    asc_syncthreads();
    // Reserve sweeps for verification on the original matrix.
    for (int s = 0; s < limit - 2; ++s)
    {
        r.Measure(scratch, n, tolerance, false);
        if (!(scratch[n] > tolerance)) return scratch[n] >= 0 && Balanced(scratch, n) ? s : 0;
        r.Sweep(v, true, scratch);
    }
    return 0;
}

template <bool C>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void Tall(__gm__ const float* a, __gm__ float* b, __gm__ float* right,
                                                          __ubuf__ float* tile, __ubuf__ float* scratch, int rows,
                                                          int cols, int lda, bool swap, bool vectors, float tolerance,
                                                          int limit)
{
    Columns<C, __gm__ float*> data{b, rows}, basis{right, cols};
    Panel<C> r{tile, cols}, v{tile + cols * cols * (C ? 2 : 1), cols};
    float factor = InputScale<false, C>(a, rows, cols, lda, swap, scratch);
    data.inverseScale = 1.f / factor;
    for (int64_t k = threadIdx.x; k < int64_t(rows) * cols; k += Threads)
    {
        int i = k % rows, j = k / rows;
        Z x = Read<C>(a, swap ? int64_t(i) * lda + j : int64_t(j) * lda + i);
        data.Set(j, i, Scale(swap ? Conj(x) : x, factor));
    }
    asc_syncthreads();
    data.Measure(scratch, cols, tolerance, false);
    int sweeps = factor > 1.f ? 0 : Precondition(data, r, v, scratch, tolerance, limit);
    asc_syncthreads();
    if (sweeps) Multiply(a, lda, swap, v, data);
    if (vectors)
    {
        for (int k = threadIdx.x; k < cols * cols; k += Threads)
            basis.Set(k / cols, k % cols, sweeps ? v.Get(k / cols, k % cols) : Z{k % cols == k / cols ? 1.f : 0.f, 0});
    }
    asc_syncthreads();
    // Always verify convergence and recover singular values on A V.
    for (;;)
    {
        data.Measure(scratch, cols, sweeps < limit ? tolerance : FLT_MAX);
        if (!(scratch[cols] > tolerance) || sweeps >= limit) break;
        data.Sweep(basis, vectors, scratch);
        ++sweeps;
    }
    if (!threadIdx.x) reinterpret_cast<__ubuf__ int*>(scratch + cols + 2 * Warps)[0] = sweeps;
}
}  // namespace GesvdjParallel
