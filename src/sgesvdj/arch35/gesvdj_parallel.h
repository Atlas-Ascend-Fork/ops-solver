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
// Scratch holds column norms, one peak and residual per warp, a sweep counter and inverse input scale.
constexpr int ScratchFloats = MaxColumns + 2 * Warps + 2;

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
    // Cancellation during a sweep may create a new subnormal divisor.
    // Lift both components too: a normal complex magnitude may have two
    // subnormal components, both of which must survive phase normalization.
    if (fabsf(t) < 0x1p-96f)
    {
        a = Scale(a, 0x1p24f);
        t *= 0x1p24f;
    }
    return {a.r / t, a.i / t};
}
__simt_callee__ inline Z Conj(Z a) { return {a.r, -a.i}; }
__simt_callee__ inline float Length(float x, float y)
{
    float a = fmaxf(fabsf(x), fabsf(y));
    if (a == 0 || a > FLT_MAX) return a;
    Z z = Div({x, y}, a);
    return a * sqrtf(z.r * z.r + z.i * z.i);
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

// Independent tiny matrices share a block but never a barrier.
template <bool Solo>
struct Group
{
    __simt_callee__ static inline int Id() { return Solo ? threadIdx.x % 32 : threadIdx.x; }
    __simt_callee__ static inline int Size() { return Solo ? 32 : blockDim.x; }
    __simt_callee__ static inline int Warp() { return Id() / 32; }
    __simt_callee__ static inline void Sync()
    {
        if constexpr (!Solo) asc_syncthreads();
    }
};

// Scale all columns together, preserving their relative magnitudes. The
// smallest FP32 input becomes normal and the largest retains headroom for
// the column norms. Each grid worker must choose the same scale.
template <bool Solo, bool C>
__simt_callee__ inline float InputScale(__gm__ const float* a, int rows, int cols, int lda, bool swap,
                                        __ubuf__ float* scratch)
{
    float peak = 0, small = 0;
    for (int64_t k = Group<Solo>::Id(); k < int64_t(rows) * cols; k += Group<Solo>::Size())
    {
        int height = swap ? cols : rows;
        Z x = Read<C>(a, (k / height) * lda + k % height);
        peak = fmaxf(peak, fmaxf(fabsf(x.r), fabsf(x.i)));
        if ((x.r != 0 && fabsf(x.r) < 0x1p-96f) || (x.i != 0 && fabsf(x.i) < 0x1p-96f)) small = 1;
    }
    peak = Reduce<true>(peak);
    small = Reduce<true>(small);
    if constexpr (!Solo)
    {
        int w = threadIdx.x / 32;
        if (threadIdx.x % 32 == 0)
        {
            scratch[w] = peak;
            scratch[Warps + w] = small;
        }
        asc_syncthreads();
        int lane = threadIdx.x % 32;
        peak = Reduce<true>(lane < blockDim.x / 32 ? scratch[lane] : 0);
        small = Reduce<true>(lane < blockDim.x / 32 ? scratch[Warps + lane] : 0);
        asc_syncthreads();
    }
    bool lift = small > 0 && peak < 0x1p48f;
    if (!Group<Solo>::Id()) scratch[cols + 2 * Warps + 1] = lift ? 0x1p-48f : 1.f;
    return lift ? 0x1p48f : 1.f;
}

// One warp owns a column pair. All lanes use the same scaled Gram
// matrix so even columns at opposite ends of the FP32 range survive.
template <bool C, class Ptr, bool Global = false>
struct Columns
{
    Ptr data;
    int rows;
    float inverseScale = 1.f;
    __simt_callee__ inline Z Get(int j, int i) const
    {
        int64_t k = int64_t(j) * rows + i;
        if constexpr (Global)
        {
            if constexpr (C) return {asc_ldcg(data + 2 * k), asc_ldcg(data + 2 * k + 1)};
            return {asc_ldcg(data + k), 0};
        }
        return Read<C>(data, k);
    }
    __simt_callee__ inline void Set(int j, int i, Z x) const
    {
        int64_t k = int64_t(j) * rows + i;
        if constexpr (Global)
        {
            asc_stcg(data + k * (C ? 2 : 1), x.r);
            if constexpr (C) asc_stcg(data + 2 * k + 1, x.i);
        }
        else
            Write<C>(data, k, x);
    }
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
        float norm = scale * sqrtf(Reduce<false>(sum));
        // Columns below half an output ULP must be completed as null vectors.
        return norm * inverseScale == 0.f ? 0.f : norm;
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
    __simt_callee__ inline void Rotate(int p, int q, Columns right, bool vectors,
                                       __ubuf__ float* cached = nullptr) const
    {
        float a = cached ? cached[p] : Norm(p), b = cached ? cached[q] : Norm(q);
        if (!(a > 0 && b > 0)) return;
        Z dot = Dot(p, q, a, b);
        float rho = Length(dot.r, dot.i), scale = fmaxf(a, b);
        if (scale == 0.0f) return;
        Z ratio = Div({a, b}, scale);
        float x = ratio.r, y = ratio.i;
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
        float t = Div({delta >= 0 ? coupling : -coupling, 0}, fabsf(delta) + Length(delta, coupling)).r;
        float c = 1.0f / sqrtf(1 + t * t);
        Z phase = Div(Conj(dot), rho);
        Apply(p, q, c, t * c, phase);
        if (vectors) right.Apply(p, q, c, t * c, phase);
    }
    template <bool Solo = false>
    __simt_callee__ inline void Sweep(Columns right, bool vectors, __ubuf__ float* cached = nullptr) const
    {
        // Fix the last participant and rotate the other indices. An odd
        // number of columns uses a dummy participant with no memory access.
        int cols = right.rows, ring = cols + (cols & 1) - 1;
        for (int r = 0; r < ring; ++r)
        {
            for (int k = Group<Solo>::Warp(); k <= ring / 2; k += Group<Solo>::Size() / 32)
            {
                int p = k == 0 ? ring : (r + k) % ring;
                int q = (r + ring - k) % ring;
                if (p < cols) Rotate(p, q, right, vectors, r == 0 ? cached : nullptr);
            }
            Group<Solo>::Sync();
        }
    }

    // Measure after a full sweep, never between dependent rounds. Accumulate
    // the residual as a scaled hypotenuse to avoid squaring large norms.
    // Intermediate sweeps need only one witness above tolerance per warp.
    // The last measurement always visits all pairs for a complete residual.
    template <bool Solo = false>
    __simt_callee__ inline void Measure(__ubuf__ float* scratch, int cols, float stop = FLT_MAX,
                                        bool report = true) const
    {
        int warp = Group<Solo>::Warp(), lane = threadIdx.x % 32;
        for (int j = warp; j < cols; j += Group<Solo>::Size() / 32)
        {
            float v = Norm(j);
            if (lane == 0) scratch[j] = v;
        }
        Group<Solo>::Sync();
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
            if (a == 0 || peak > stop) continue;
            for (int q = p + 1 + warp; q < cols; q += Group<Solo>::Size() / 32)
            {
                float b = scratch[q];
                if (!(b > 0 && b <= FLT_MAX)) continue;
                Z dot = Dot(p, q, a, b);
                float rho = Length(dot.r, dot.i);
                peak = fmaxf(peak, rho);
                if (peak > stop) break;
                if (report) residual = Length(residual, Length(rho * a, rho * b));
            }
        }
        auto* partial = scratch + cols;
        if (lane == 0)
        {
            partial[warp] = peak;
            partial[Warps + warp] = residual;
        }
        Group<Solo>::Sync();
        if (Group<Solo>::Id() == 0)
        {
            for (int j = 1; j < Group<Solo>::Size() / 32; ++j)
            {
                partial[0] = fmaxf(partial[0], partial[j]);
                partial[Warps] = Length(partial[Warps], partial[Warps + j]);
            }
        }
        Group<Solo>::Sync();
    }
};

template <bool Solo, bool C, class Ptr>
__simt_callee__ inline void Iterate(__gm__ const float* a, Ptr b, Ptr right, __ubuf__ float* scratch, int rows,
                                    int cols, int lda, bool swapped, bool vectors, float tolerance, int limit,
                                    bool report, bool prescale)
{
    Columns<C, Ptr> data{b, rows}, basis{right, cols};
    float factor = prescale ? InputScale<Solo, C>(a, rows, cols, lda, swapped, scratch) : 1.f;
    data.inverseScale = 1.f / factor;
    for (int64_t k = Group<Solo>::Id(); k < int64_t(rows) * cols; k += Group<Solo>::Size())
    {
        int i = k % rows, j = k / rows;
        Z x = Read<C>(a, swapped ? int64_t(i) * lda + j : int64_t(j) * lda + i);
        Write<C>(b, k, Scale(swapped ? Conj(x) : x, factor));
    }
    if (vectors)
        for (int k = Group<Solo>::Id(); k < cols * cols; k += Group<Solo>::Size())
            Write<C>(right, k, {k % cols == k / cols ? 1.0f : 0.0f, 0});
    Group<Solo>::Sync();
    int sweeps = 0;
    while (true)
    {
        data.template Measure<Solo>(scratch, cols, sweeps < limit ? tolerance : FLT_MAX, report);
        if (!(scratch[cols] > tolerance) || sweeps >= limit) break;
        data.template Sweep<Solo>(basis, vectors, scratch);
        ++sweeps;
    }
    if (Group<Solo>::Id() == 0) reinterpret_cast<__ubuf__ int*>(scratch + cols + 2 * Warps)[0] = sweeps;
}
template <bool C, class Ptr>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void Jacobi(__gm__ const float* a, Ptr b, Ptr right,
                                                            __ubuf__ float* scratch, int rows, int cols, int lda,
                                                            bool swapped, bool vectors, float tolerance, int limit,
                                                            bool report, bool prescale)
{
    Iterate<false, C>(a, b, right, scratch, rows, cols, lda, swapped, vectors, tolerance, limit, report, prescale);
}
}  // namespace GesvdjParallel
