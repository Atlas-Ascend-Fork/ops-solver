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
#include "../../sgesvdj/arch35/gesvdj_device.h"
#include "simt_api/asc_simt.h"

namespace BidiagonalDevice
{
using namespace GesvdjDevice;

// Column operations on the adjoint implement row operations, including conjugation
// of the packed right reflectors required by the complex GEBRD convention.
template <bool C>
struct Panel
{
    __gm__ float* a;
    int ld;
    bool adjoint;
    __aicore__ inline Value Get(int i, int j) const
    {
        return adjoint ? Conjugate(Load<C>(a, int64_t(i) * ld + j)) : Load<C>(a, int64_t(j) * ld + i);
    }
    __aicore__ inline void Set(int i, int j, Value x) const
    {
        if (adjoint)
            Store<C>(a, int64_t(i) * ld + j, Conjugate(x));
        else
            Store<C>(a, int64_t(j) * ld + i, x);
    }
    // Apply I - tau v v^H to the trailing columns. The leading one is implicit.
    __aicore__ inline void Apply(int start, int col, int rows, int cols, Value tau) const
    {
        if (tau.real == 0 && tau.imag == 0) return;
        if (C && adjoint && rows > 64)
            ApplyColumns<8>(start, col, rows, cols, tau);
        else
            ApplyColumns<C ? 2 : 4>(start, col, rows, cols, tau);
    }

    // Group contiguous targets on the adjoint panel to amortize the
    // strided reads and writes across a wider section of each cache line.
    template <int tile>
    __aicore__ inline void ApplyColumns(int start, int col, int rows, int cols, Value tau) const
    {
        int j = col + 1;
        for (; j <= cols - tile; j += tile)
        {
            Value dots[tile];
#pragma unroll
            for (int t = 0; t < tile; ++t) dots[t] = Get(start, j + t);
            for (int i = start + 1; i < rows; ++i)
            {
                const Value v = Conjugate(Get(i, col));
#pragma unroll
                for (int t = 0; t < tile; ++t) dots[t] = Add(dots[t], Multiply(v, Get(i, j + t)));
            }
#pragma unroll
            for (int t = 0; t < tile; ++t)
            {
                dots[t] = Scale(Multiply(tau, dots[t]), -1);
                Set(start, j + t, Add(Get(start, j + t), dots[t]));
            }
            for (int i = start + 1; i < rows; ++i)
            {
                const Value v = Get(i, col);
#pragma unroll
                for (int t = 0; t < tile; ++t) Set(i, j + t, Add(Get(i, j + t), Multiply(v, dots[t])));
            }
        }
        for (; j < cols; ++j)
        {
            Value dot = Get(start, j);
            for (int i = start + 1; i < rows; ++i) dot = Add(dot, Multiply(Conjugate(Get(i, col)), Get(i, j)));
            Value factor = Scale(Multiply(tau, dot), -1);
            Set(start, j, Add(Get(start, j), factor));
            for (int i = start + 1; i < rows; ++i) Set(i, j, Add(Get(i, j), Multiply(Get(i, col), factor)));
        }
    }
    __aicore__ inline void Reflect(int start, int col, int rows, int cols, __gm__ float* diag,
                                   __gm__ float* coefficients) const
    {
        Value alpha = Get(start, col);
        float scale = Abs(alpha.imag);
        for (int i = start + 1; i < rows; ++i)
        {
            Value x = Get(i, col);
            scale = Maximum(scale, Maximum(Abs(x.real), Abs(x.imag)));
        }
        Value tau = MakeValue(0);
        float beta = alpha.real;
        if (scale > 0)
        {
            scale = Maximum(scale, Abs(alpha.real));
            float sum = 0;
            for (int i = start; i < rows; ++i)
            {
                Value x = Divide(Get(i, col), scale);
                sum += x.real * x.real + x.imag * x.imag;
            }
            float signedNorm = alpha.real >= 0 ? -sqrt(sum) : sqrt(sum);
            beta = scale * signedNorm;
            Value delta = Divide(alpha, scale);
            delta.real -= signedNorm;
            tau = Divide(delta, -signedNorm);
            Value inverse = Divide(Conjugate(delta), delta.real * delta.real + delta.imag * delta.imag);
            for (int i = start + 1; i < rows; ++i) Set(i, col, Multiply(Divide(Get(i, col), scale), inverse));
            Apply(start, col, rows, cols, Conjugate(tau));
        }
        Set(start, col, MakeValue(beta));
        diag[col] = beta;
        Store<C>(coefficients, col, tau);
    }
};

// Long narrow panels still offer parallelism along each reflector and across
// targets on the opposite side. Bound SIMT index arithmetic for complex data.
__aicore__ inline bool UseParallelPanel(int rows, int cols)
{
    return rows <= 0x3fffffff && (cols >= 16 || rows >= 256);
}

// Each warp owns one or more target columns. The reflector is read directly from
// its packed source until all warps finish, including the shifted case.
template <bool C>
struct ParallelPanel
{
    __gm__ float* data;
    int ld;
    bool right;

    __simt_callee__ inline Value Read(int i, int j) const
    {
        int64_t k = (right ? int64_t(i) * ld + j : int64_t(j) * ld + i) * (C ? 2 : 1);
        return {data[k], C ? (right ? -data[k + 1] : data[k + 1]) : 0.0f};
    }
    __simt_callee__ inline void Write(int i, int j, Value x) const
    {
        int64_t k = (right ? int64_t(i) * ld + j : int64_t(j) * ld + i) * (C ? 2 : 1);
        data[k] = x.real;
        if (C) data[k + 1] = right ? -x.imag : x.imag;
    }
    __simt_callee__ inline Value Product(Value x, Value y) const
    {
        return {x.real * y.real - x.imag * y.imag, x.real * y.imag + x.imag * y.real};
    }
    template <int Group = 1>
    __simt_callee__ inline float Sum(float x) const
    {
        if constexpr (Group == 32) return x;
        for (int step = 16; step >= Group; step /= 2) x += asc_shfl_down(x, step);
        return asc_shfl(x, threadIdx.x % Group);
    }
    template <int Group>
    __simt_callee__ inline void Apply(int rows, int start, int src, int col, Value t) const
    {
        int lane = (threadIdx.x % 32) / Group;
        Value dot = {0, 0};
        for (int i = start + 1 + lane; i < rows; i += 32 / Group)
        {
            Value v = Read(i, src);
            v.imag = -v.imag;
            Value term = Product(v, Read(i, col));
            dot.real += term.real;
            dot.imag += term.imag;
        }
        Value top = Read(start, col);
        Value factor = Product(t, {top.real + Sum<Group>(dot.real), top.imag + Sum<Group>(dot.imag)});
        if (lane == 0) Write(start, col, {top.real - factor.real, top.imag - factor.imag});
        for (int i = start + 1 + lane; i < rows; i += 32 / Group)
        {
            Value update = Product(Read(i, src), factor);
            Value x = Read(i, col);
            Write(i, col, {x.real - update.real, x.imag - update.imag});
        }
    }

    // Interleave neighboring targets across lanes for contiguous right-side accesses.
    __simt_callee__ inline void Update(int rows, int start, int src, int first, int cols, Value t) const
    {
        constexpr int group = 8;
        int warp = threadIdx.x / 32;
        // For a short row reflector, give each lane a contiguous target.
        if (right && rows - start <= 8 && cols - first >= 32)
        {
            int end = cols - (cols - first) % 32;
            for (int j = first + threadIdx.x; j < end; j += 512) Apply<32>(rows, start, src, j, t);
            first = end;
        }
        if (right && cols - first >= 16)
        {
            int end = cols - (cols - first) % group;
            for (int j = first + warp * group; j < end; j += 16 * group)
                Apply<group>(rows, start, src, j + threadIdx.x % group, t);
            first = end;
        }
        for (int j = first + warp; j < cols; j += 16) Apply<1>(rows, start, src, j, t);
    }

    // One warp builds the scaled reflector. The other warps wait until
    // its packed tail and tau are visible before applying it.
    __simt_callee__ inline void Build(int start, int col, int rows, __gm__ float* diag, __gm__ float* tau) const
    {
        int lane = threadIdx.x;
        Value a = Read(start, col);
        float scale = fabsf(a.imag);
        for (int i = start + 1 + lane; i < rows; i += 32)
        {
            Value x = Read(i, col);
            scale = fmaxf(scale, fmaxf(fabsf(x.real), fabsf(x.imag)));
        }
        for (int step = 16; step > 0; step /= 2) scale = fmaxf(scale, asc_shfl_down(scale, step));
        scale = asc_shfl(scale, 0);
        Value t = {0, 0};
        float beta = a.real;
        if (scale > 0)
        {
            scale = fmaxf(scale, fabsf(a.real));
            float sum = 0;
            for (int i = start + lane; i < rows; i += 32)
            {
                Value x = Read(i, col);
                x.real /= scale;
                x.imag /= scale;
                sum += x.real * x.real + x.imag * x.imag;
            }
            float norm = sqrtf(Sum(sum));
            if (a.real >= 0) norm = -norm;
            beta = scale * norm;
            Value delta = {a.real / scale - norm, a.imag / scale};
            t = {-delta.real / norm, -delta.imag / norm};
            float den = delta.real * delta.real + delta.imag * delta.imag;
            Value inv = {delta.real / den, -delta.imag / den};
            for (int i = start + 1 + lane; i < rows; i += 32)
            {
                Value x = Read(i, col);
                Write(i, col, Product({x.real / scale, x.imag / scale}, inv));
            }
        }
        if (lane == 0)
        {
            Write(start, col, {beta, 0});
            diag[col] = beta;
            tau[col * (C ? 2 : 1)] = t.real;
            if (C) tau[2 * col + 1] = t.imag;
        }
    }

    __simt_callee__ inline void Reflect(int start, int col, int rows, int cols, __gm__ float* diag,
                                        __gm__ float* tau) const
    {
        if (threadIdx.x < 32) Build(start, col, rows, diag, tau);
        asc_syncthreads();
        Value t = {tau[col * (C ? 2 : 1)], C ? -tau[2 * col + 1] : 0.0f};
        if (t.real != 0 || t.imag != 0) Update(rows, start, col, col + 1, cols, t);
        asc_syncthreads();
    }
};

template <bool C>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void ReduceVf(__gm__ float* a, int rows, int cols, int ld,
                                                              __gm__ float* d, __gm__ float* e, __gm__ float* firstTau,
                                                              __gm__ float* secondTau, bool wide)
{
    ParallelPanel<C> first{a, ld, wide}, second{a, ld, !wide};
    for (int j = 0; j < cols; ++j)
    {
        first.Reflect(j, j, rows, cols, d, firstTau);
        if (j + 1 < cols) second.Reflect(j + 1, j, cols, rows, e, secondTau);
    }
    if (threadIdx.x == 0)
    {
        secondTau[(cols - 1) * (C ? 2 : 1)] = 0;
        if (C) secondTau[2 * cols - 1] = 0;
    }
}

template <bool C>
__aicore__ inline void Reduce(__gm__ float* a, int m, int n, int ld, __gm__ float* d, __gm__ float* e, __gm__ float* q,
                              __gm__ float* p)
{
    bool wide = m < n;
    int rows = wide ? n : m, cols = wide ? m : n;
    if (UseParallelPanel(rows, cols))
    {
        asc_vf_call<ReduceVf<C>>(dim3{512, 1, 1}, a, rows, cols, ld, d, e, wide ? p : q, wide ? q : p, wide);
        return;
    }
    Panel<C> first{a, ld, wide}, second{a, ld, !wide};
    for (int j = 0; j < cols; ++j)
    {
        first.Reflect(j, j, rows, cols, d, wide ? p : q);
        if (j + 1 < cols)
            second.Reflect(j + 1, j, cols, rows, e, wide ? q : p);
        else
            Store<C>(wide ? q : p, j, MakeValue(0));
    }
}

template <bool C, bool Right>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void GenerateVf(__gm__ float* a, __gm__ const float* tau, int rows,
                                                                int cols, int ld, int shift, int count)
{
    ParallelPanel<C> panel{a, ld, Right};
    // Columns beyond the last reflector are initially columns of the identity.
    int end = count + shift;
    for (int64_t pos = threadIdx.x; pos < int64_t(cols - end) * rows; pos += 512)
    {
        int i = pos % rows;
        int j = end + pos / rows;
        panel.Write(i, j, {i == j ? 1.0f : 0.0f, 0});
    }
    if (cols > end) asc_syncthreads();
    for (int j = end - 1; j >= 0; --j)
    {
        int src = j - shift;
        bool active = src >= 0 && src < count;
        Value t = {0, 0};
        if (active)
        {
            t.real = tau[src * (C ? 2 : 1)];
            if (C) t.imag = tau[2 * src + 1];
            if (t.real != 0 || t.imag != 0) panel.Update(rows, j, src, j + 1, cols, t);
        }
        asc_syncthreads();
        for (int i = threadIdx.x; i < rows; i += 512)
        {
            Value x = {0, 0};
            if (i == j) x = {1 - t.real, -t.imag};
            if (i > j && active) x = panel.Product({-t.real, -t.imag}, panel.Read(i, src));
            panel.Write(i, j, x);
        }
        asc_syncthreads();
    }
}

template <bool C>
__aicore__ inline void Generate(__gm__ float* a, int m, int n, int ld, int k, bool right, const __gm__ float* tau)
{
    Panel<C> panel{a, ld, right};
    int rows = right ? n : m, cols = right ? m : n;
    // Lower bidiagonal Q and upper bidiagonal P start at coordinate one.
    int shift = (right ? k >= rows : k > rows) ? 1 : 0;
    int count = shift ? rows - 1 : k;
    if (UseParallelPanel(rows, cols))
    {
        if (right)
            asc_vf_call<GenerateVf<C, true>>(dim3{512, 1, 1}, a, tau, rows, cols, ld, shift, count);
        else
            asc_vf_call<GenerateVf<C, false>>(dim3{512, 1, 1}, a, tau, rows, cols, ld, shift, count);
        return;
    }
    for (int j = cols - 1; j >= 0; --j)
    {
        int source = j - shift;
        bool active = source >= 0 && source < count;
        Value t = active ? Load<C>(tau, source) : MakeValue(0);
        if (active && shift)
        {
            for (int i = j + 1; i < rows; ++i) panel.Set(i, j, panel.Get(i, source));
        }
        if (active) panel.Apply(j, j, rows, cols, t);
        for (int i = 0; i < j; ++i) panel.Set(i, j, MakeValue(0));
        panel.Set(j, j, MakeValue(1 - t.real, -t.imag));
        for (int i = j + 1; i < rows; ++i)
            panel.Set(i, j, active ? Scale(Multiply(t, panel.Get(i, j)), -1) : MakeValue(0));
    }
}
}  // namespace BidiagonalDevice
