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
#include <cfloat>
#include <cstdint>
#include "simt_api/asc_simt.h"

namespace GesvdjParallel
{
constexpr int Warps = 16;
constexpr int Threads = 32 * Warps;
constexpr int MaxColumns = 1024;
constexpr int MaxBlocks = 32;
// Scratch holds column norms, one peak and residual per warp, and a sweep counter.
constexpr int ScratchFloats = MaxColumns + 2 * Warps + 1;

struct Z
{
    float r, i;
};
__simt_callee__ inline Z Add(Z a, Z b) { return {a.r + b.r, a.i + b.i}; }
__simt_callee__ inline Z Mul(Z a, Z b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
__simt_callee__ inline Z Scale(Z a, float t) { return {a.r * t, a.i * t}; }
__simt_callee__ inline Z Div(Z a, float t)
{
    if (t == 0.0f) return {0.0f, 0.0f};
    return {a.r / t, a.i / t};
}
__simt_callee__ inline Z Conj(Z a) { return {a.r, -a.i}; }
__simt_callee__ inline float Length(float x, float y)
{
    float a = fmaxf(fabsf(x), fabsf(y));
    if (a == 0 || a > FLT_MAX) return a;
    x /= a;
    y /= a;
    return a * sqrtf(x * x + y * y);
}

template <bool Max>
__simt_callee__ inline float Reduce(float x)
{
    for (int step = 16; step; step /= 2)
    {
        float v = asc_shfl_down(x, step);
        x = Max ? fmaxf(x, v) : x + v;
    }
    return asc_shfl(x, 0);
}

template <bool C, class Ptr>
__simt_callee__ inline Z Read(Ptr p, int64_t k)
{
    if constexpr (C) return {p[2 * k], p[2 * k + 1]};
    return {p[k], 0};
}

template <bool C, class Ptr>
__simt_callee__ inline void Write(Ptr p, int64_t k, Z x)
{
    p[k * (C ? 2 : 1)] = x.r;
    if constexpr (C) p[2 * k + 1] = x.i;
}

// One warp owns a column pair. All lanes use the same scaled Gram
// matrix so even columns at opposite ends of the FP32 range survive.
template <bool C, class Ptr>
struct Columns
{
    Ptr data;
    int rows;
    __simt_callee__ inline Z Get(int j, int i) const { return Read<C>(data, int64_t(j) * rows + i); }
    __simt_callee__ inline void Set(int j, int i, Z x) const { Write<C>(data, int64_t(j) * rows + i, x); }
    __simt_callee__ inline float Norm(int j) const
    {
        float scale = 0;
        for (int i = threadIdx.x % 32; i < rows; i += 32)
        {
            Z x = Get(j, i);
            scale = (!(fabsf(x.r) <= FLT_MAX && fabsf(x.i) <= FLT_MAX)) ? __builtin_inff()
                                                                        : fmaxf(scale, fmaxf(fabsf(x.r), fabsf(x.i)));
        }
        scale = Reduce<true>(scale);
        if (scale == 0 || scale > FLT_MAX) return scale;
        float sum = 0;
        for (int i = threadIdx.x % 32; i < rows; i += 32)
        {
            Z x = Div(Get(j, i), scale);
            sum += x.r * x.r + x.i * x.i;
        }
        return scale * sqrtf(Reduce<false>(sum));
    }
    __simt_callee__ inline Z Dot(int p, int q, float a, float b) const
    {
        Z sum = {0, 0};
        for (int i = threadIdx.x % 32; i < rows; i += 32)
            sum = Add(sum, Mul(Conj(Div(Get(p, i), a)), Div(Get(q, i), b)));
        return {Reduce<false>(sum.r), Reduce<false>(sum.i)};
    }
    __simt_callee__ inline void Apply(int p, int q, float c, float s, Z phase) const
    {
        for (int i = threadIdx.x % 32; i < rows; i += 32)
        {
            Z x = Get(p, i), y = Get(q, i);
            Set(p, i, Add(Scale(x, c), Mul(Scale(phase, s), y)));
            Set(q, i, Add(Scale(x, -s), Mul(Scale(phase, c), y)));
        }
    }
    __simt_callee__ inline void Rotate(int p, int q, Columns right, bool vectors) const
    {
        float a = Norm(p), b = Norm(q);
        if (!(a > 0 && b > 0)) return;
        Z dot = Dot(p, q, a, b);
        float rho = Length(dot.r, dot.i), scale = fmaxf(a, b);
        if (scale == 0.0f) return;
        float x = a / scale, y = b / scale;
        if (rho > 0 && (x < FLT_MIN || y < FLT_MIN))
        {
            int small = a < b ? p : q, large = a < b ? q : p;
            Z coeff = Scale(a < b ? Conj(dot) : dot, -fminf(a, b));
            for (int i = threadIdx.x % 32; i < rows; i += 32)
                Set(small, i, Add(Get(small, i), Mul(Div(Get(large, i), scale), coeff)));
            return;
        }
        float coupling = rho * x * y;
        if (!(coupling > 0)) return;
        float delta = 0.5f * (x - y) * (x + y);
        float t = (delta >= 0 ? coupling : -coupling) / (fabsf(delta) + Length(delta, coupling));
        float c = 1.0f / sqrtf(1 + t * t);
        Z phase = Div(Conj(dot), rho);
        Apply(p, q, c, t * c, phase);
        if (vectors) right.Apply(p, q, c, t * c, phase);
    }
    __simt_callee__ inline void Sweep(Columns right, bool vectors) const
    {
        // Fix the last participant and rotate the other indices. An odd
        // number of columns uses a dummy participant with no memory access.
        int cols = right.rows, ring = cols + (cols & 1) - 1;
        for (int r = 0; r < ring; ++r)
        {
            for (int k = threadIdx.x / 32; k <= ring / 2; k += Warps)
            {
                int p = k == 0 ? ring : (r + k) % ring;
                int q = (r + ring - k) % ring;
                if (p < cols) Rotate(p, q, right, vectors);
            }
            asc_syncthreads();
        }
    }

    // Measure after a full sweep, never between dependent rounds. Accumulate
    // the residual as a scaled hypotenuse to avoid squaring large norms.
    __simt_callee__ inline void Measure(__ubuf__ float* scratch, int cols) const
    {
        int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        for (int j = warp; j < cols; j += Warps)
        {
            float v = Norm(j);
            if (lane == 0) scratch[j] = v;
        }
        asc_syncthreads();
        float peak = 0, residual = 0;
        for (int p = 0; p < cols; ++p)
        {
            float a = scratch[p];
            if (!(a <= FLT_MAX))
            {
                peak = -1;
                residual = FLT_MAX;
                break;
            }
            if (a == 0) continue;
            for (int q = p + 1 + warp; q < cols; q += Warps)
            {
                float b = scratch[q];
                if (!(b > 0 && b <= FLT_MAX)) continue;
                Z dot = Dot(p, q, a, b);
                float rho = Length(dot.r, dot.i);
                peak = fmaxf(peak, rho);
                residual = Length(residual, Length(rho * a, rho * b));
            }
        }
        auto* partial = scratch + cols;
        if (lane == 0)
        {
            partial[warp] = peak;
            partial[Warps + warp] = residual;
        }
        asc_syncthreads();
        if (threadIdx.x == 0)
        {
            for (int j = 1; j < Warps; ++j)
            {
                partial[0] = fmaxf(partial[0], partial[j]);
                partial[Warps] = Length(partial[Warps], partial[Warps + j]);
            }
        }
        asc_syncthreads();
    }
};

template <bool C, class Ptr>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void Jacobi(__gm__ const float* a, Ptr b, Ptr right,
                                                            __ubuf__ float* scratch, int rows, int cols, int lda,
                                                            bool swapped, bool vectors, float tolerance, int limit)
{
    Columns<C, Ptr> data{b, rows}, basis{right, cols};
    for (int64_t k = threadIdx.x; k < int64_t(rows) * cols; k += Threads)
    {
        int i = k % rows, j = k / rows;
        Z x = Read<C>(a, swapped ? int64_t(i) * lda + j : int64_t(j) * lda + i);
        Write<C>(b, k, swapped ? Conj(x) : x);
    }
    if (vectors)
        for (int k = threadIdx.x; k < cols * cols; k += Threads)
            Write<C>(right, k, {k % cols == k / cols ? 1.0f : 0.0f, 0});
    asc_syncthreads();
    int sweeps = 0;
    while (true)
    {
        data.Measure(scratch, cols);
        if (!(scratch[cols] > tolerance) || sweeps >= limit) break;
        data.Sweep(basis, vectors);
        ++sweeps;
    }
    if (threadIdx.x == 0) reinterpret_cast<__ubuf__ int*>(scratch + cols + 2 * Warps)[0] = sweeps;
}
}  // namespace GesvdjParallel
