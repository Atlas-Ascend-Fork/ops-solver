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
// Each warp applies H = I - tau v v^H to one column. The diagonal stores
// tau and the leading entry of v is implicitly one.
template <bool C, class Ptr, class Out>
__simt_callee__ inline void Reflect(Columns<C, Ptr> b, int src, int j, Columns<C, Out> dst, int col)
{
    int lane = threadIdx.x % 32;
    Z sum = {0, 0};
    for (int i = j + lane; i < b.rows; i += 32)
    {
        Z v = i == j ? Z{1, 0} : b.Get(src, i);
        sum = Add(sum, Mul(Conj(v), dst.Get(col, i)));
    }
    Z coeff = Scale({Reduce<false>(sum.r), Reduce<false>(sum.i)}, -b.Get(src, j).r);
    for (int i = j + lane; i < b.rows; i += 32)
    {
        Z v = i == j ? Z{1, 0} : b.Get(src, i);
        dst.Set(col, i, Add(dst.Get(col, i), Mul(v, coeff)));
    }
}

template <bool C, class Ptr>
__simt_callee__ inline Z Householder(Columns<C, Ptr> b, int src, int j)
{
    int lane = threadIdx.x % 32;
    Z first = b.Get(src, j);
    float mag = Length(first.r, first.i);
    Z phase = mag > 0 ? Div(first, mag) : Z{1, 0};
    float sum = 0;
    for (int i = j + lane; i < b.rows; i += 32)
    {
        Z z = b.Get(src, i);
        sum += z.r * z.r + z.i * z.i;
    }
    float norm = sqrtf(Reduce<false>(sum));
    if (norm > 0)
    {
        for (int i = j + 1 + lane; i < b.rows; i += 32) b.Set(src, i, Div(Mul(b.Get(src, i), Conj(phase)), mag + norm));
    }
    if (!lane) b.Set(src, j, {norm > 0 ? 1 + mag / norm : 0, 0});
    return Scale(phase, -norm);
}

template <bool Solo, bool C, class Ptr>
__simt_callee__ inline void Complete(Columns<C, Ptr> b, __ubuf__ int* live, int rank, __ubuf__ int* holes, int cols,
                                     int count, __gm__ float* left, int ld)
{
    int warp = Group<Solo>::Warp(), warps = Group<Solo>::Size() / 32;
    for (int j = 0; j < rank; ++j)
    {
        if (!warp) Householder(b, live[j], j);
        Group<Solo>::Sync();
        for (int k = j + 1 + warp; k < rank; k += warps) Reflect(b, live[j], j, b, live[k]);
        Group<Solo>::Sync();
    }
    Columns<C, __gm__ float*> out{left, ld};
    for (int k = rank + warp; k < count; k += warps)
    {
        int col = k < cols ? holes[k - rank] : k;
        for (int i = Group<Solo>::Id() % 32; i < b.rows; i += 32) out.Set(col, i, {i == k ? 1.f : 0.f, 0});
        for (int j = rank - 1; j >= 0; --j) Reflect(b, live[j], j, out, col);
    }
}

template <bool Solo, bool C, class Ptr>
__simt_callee__ inline void Scatter(Ptr b, Ptr right, __ubuf__ float* norms, __ubuf__ int* index, __gm__ float* s,
                                    __gm__ float* left, __gm__ float* outRight, __gm__ int* info, int rows, int cols,
                                    int count, int ld, int ldr, bool sort, bool vectors, float tolerance)
{
    if (!Group<Solo>::Id()) *info = norms[cols] >= 0 && norms[cols] <= tolerance ? 0 : cols + 1;
    for (int j = Group<Solo>::Id(); j < cols; j += Group<Solo>::Size())
    {
        int pos = j;
        // Invalid norms do not define a permutation. Keep source indices in bounds.
        if (sort && norms[cols] >= 0)
        {
            pos = 0;
            for (int i = 0; i < cols; ++i) pos += norms[i] > norms[j] || (norms[i] == norms[j] && i < j);
        }
        index[pos] = j;
        s[pos] = norms[j] * norms[cols + 2 * Warps + 1];
    }
    if (!Group<Solo>::Id()) norms[cols + Warps] *= norms[cols + 2 * Warps + 1];
    if (!vectors || !(norms[cols] >= 0)) return;
    Group<Solo>::Sync();
    Columns<C, Ptr> data{b, rows};
    for (int64_t k = Group<Solo>::Id(); k < int64_t(rows) * cols; k += Group<Solo>::Size())
    {
        int i = k % rows, j = k / rows, src = index[j];
        if (i < cols) Write<C>(outRight, int64_t(j) * ldr + i, Read<C>(right, src * cols + i));
        if (norms[src] > 0)
        {
            Z z = Div(data.Get(src, i), norms[src]);
            Write<C>(left, int64_t(j) * ld + i, z);
            data.Set(src, i, z);
        }
    }
    Group<Solo>::Sync();
    // Compact the live source columns in place. Preserve unsorted output holes.
    auto* holes = index + cols;
    if (!Group<Solo>::Id())
    {
        int rank = 0;
        for (int j = 0; j < cols; ++j)
        {
            if (norms[index[j]] > 0)
                index[rank++] = index[j];
            else
                holes[j - rank] = j;
        }
        index[2 * cols] = rank;
    }
    Group<Solo>::Sync();
    int rank = index[2 * cols];
    if (rank < count) Complete<Solo>(data, index, rank, holes, cols, count, left, ld);
}
template <bool C, class Ptr>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void Finish(Ptr b, Ptr right, __ubuf__ float* norms,
                                                            __ubuf__ int* index, __gm__ float* s, __gm__ float* left,
                                                            __gm__ float* outRight, __gm__ int* info, int rows,
                                                            int cols, int count, int ld, int ldr, bool sort,
                                                            bool vectors, float tolerance)
{
    Scatter<false, C>(b, right, norms, index, s, left, outRight, info, rows, cols, count, ld, ldr, sort, vectors,
                      tolerance);
}

// One warp owns a complete factorization. The maximum input is 8 by 4
// (or its adjoint), with a private right basis, norms and permutation.
template <bool C>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void Tiny(__gm__ float* a, __gm__ float* s, __gm__ float* u,
                                                          __gm__ float* v, __gm__ int* info, __ubuf__ float* tile,
                                                          int m, int n, int lda, int ldu, int ldv, int limit,
                                                          float tolerance, bool sort, bool vectors, int batch)
{
    bool swap = m < n;
    int rows = swap ? n : m, cols = swap ? m : n;
    int warp = threadIdx.x / 32;
    auto* b = tile + warp * 160;
    auto* right = b + 64;
    auto* scratch = right + 32;
    auto* index = reinterpret_cast<__ubuf__ int*>(scratch + 48);
    constexpr int width = C ? 2 : 1;
    for (int64_t k = blockIdx.x * Warps + warp; k < batch; k += Warps * MaxBlocks)
    {
        Iterate<true, C>(a + k * lda * n * width, b, right, scratch, rows, cols, lda, swap, vectors, tolerance, limit,
                         false, true);
        auto* left = vectors ? u + k * ldu * m * width : nullptr;
        auto* out = vectors ? v + k * ldv * n * width : nullptr;
        Scatter<true, C>(b, right, scratch, index, s + k * cols, swap ? out : left, swap ? left : out, info + k, rows,
                         cols, rows, swap ? ldv : ldu, swap ? ldu : ldv, sort, vectors, tolerance);
    }
}
}  // namespace GesvdjParallel
