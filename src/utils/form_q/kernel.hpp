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

#include <cstdint>

#ifdef OPS_SOLVER_FORM_Q_SIMT
#define FORM_Q_INLINE __simt_callee__ inline
#else
#define FORM_Q_INLINE inline
#endif

namespace FormQ
{
// The scalar instantiation is used only by the Host tests.
#ifdef OPS_SOLVER_FORM_Q_SIMT
constexpr int THREADS = 512;
constexpr int WARP = 32;
FORM_Q_INLINE void Barrier() { asc_syncthreads(); }
FORM_Q_INLINE float WarpSum(float value)
{
    for (int step = WARP / 2; step > 0; step /= 2)
    {
        value += asc_shfl_down(value, step);
    }
    return asc_shfl(value, 0);
}
#else
constexpr int THREADS = 1;
constexpr int WARP = 1;
FORM_Q_INLINE void Barrier() {}
FORM_Q_INLINE float WarpSum(float value) { return value; }
#endif

template <bool Complex>
struct Value
{
    float re;
    float im;

    template <class Pointer>
    FORM_Q_INLINE static Value Read(Pointer p, int64_t index)
    {
        if constexpr (Complex)
        {
            return {p[2 * index], p[2 * index + 1]};
        }
        return {p[index], 0};
    }

    template <class Pointer>
    FORM_Q_INLINE void Write(Pointer p, int64_t index) const
    {
        if constexpr (Complex)
        {
            p[2 * index] = re;
            p[2 * index + 1] = im;
        }
        else
        {
            p[index] = re;
        }
    }

    FORM_Q_INLINE Value Conj() const { return {re, -im}; }
    FORM_Q_INLINE Value Sum() const { return {WarpSum(re), Complex ? WarpSum(im) : 0.0f}; }
    FORM_Q_INLINE Value operator+(Value b) const { return {re + b.re, im + b.im}; }
    FORM_Q_INLINE Value operator-(Value b) const { return {re - b.re, im - b.im}; }
    FORM_Q_INLINE Value operator*(Value b) const
    {
        if constexpr (Complex)
        {
            return {re * b.re - im * b.im, re * b.im + im * b.re};
        }
        return {re * b.re, 0};
    }
};

template <bool Complex>
struct Reflector
{
    using V = Value<Complex>;
    int64_t start;
    int64_t width;
    int64_t pivot;
    V t;

    FORM_Q_INLINE bool Active() const { return t.re != 0 || t.im != 0; }

    template <class Pointer>
    FORM_Q_INLINE void Load(Pointer a, Pointer work, int64_t lda, int64_t source, int tid) const
    {
        for (int64_t i = tid; i < width; i += THREADS)
        {
            // The adjacent off-diagonal holds a tridiagonal entry, not the unit component.
            const V v = start + i == pivot ? V{1, 0} : V::Read(a, source * lda + start + i);
            v.Write(work, i);
        }
    }

    template <class Pointer>
    FORM_Q_INLINE void WritePivot(Pointer a, Pointer work, int64_t n, int64_t lda, int tid) const
    {
        // New column H e_pivot. A zero coefficient skips even non-finite reflector tails.
        for (int64_t row = tid; row < n; row += THREADS)
        {
            V q = row == pivot ? V{1, 0} : V{0, 0};
            if (Active() && row >= start && row < start + width)
            {
                q = q - t * V::Read(work, row - start);
            }
            q.Write(a, pivot * lda + row);
        }
    }

    // One warp owns each existing column, so only the reflector needs shared storage.
    template <class Pointer>
    FORM_Q_INLINE void Apply(Pointer a, Pointer work, int64_t lda, bool upper, int tid) const
    {
        const int lane = tid % WARP;
        for (int64_t j = tid / WARP; j < width - 1; j += THREADS / WARP)
        {
            const int64_t col = upper ? j : start + 1 + j;
            const int64_t base = col * lda + start;
            V dot{0, 0};
            for (int64_t i = lane; i < width; i += WARP)
            {
                dot = dot + V::Read(work, i).Conj() * V::Read(a, base + i);
            }
            // Apply H, not its adjoint. Only v is conjugated in v^H Q.
            const V factor = t * dot.Sum();
            for (int64_t i = lane; i < width; i += WARP)
            {
                const V q = V::Read(a, base + i) - V::Read(work, i) * factor;
                q.Write(a, base + i);
            }
        }
    }
};

template <bool Complex, class Pointer>
FORM_Q_INLINE void WriteFixedColumn(Pointer a, int64_t n, int64_t lda, bool upper, int tid)
{
    using V = Value<Complex>;
    const int64_t fixed = upper ? n - 1 : 0;
    for (int64_t row = tid; row < n; row += THREADS)
    {
        (row == fixed ? V{1, 0} : V{0, 0}).Write(a, fixed * lda + row);
    }
}

// Left multiplication grows a leading (UPPER) or trailing (LOWER) block of Q.
// The source column of each reflector remains untouched until this step.
template <bool Complex, class Pointer, class ConstPointer>
FORM_Q_INLINE void Generate(Pointer a, ConstPointer tau, Pointer work, int64_t n, int64_t lda, bool upper, int tid)
{
    using V = Value<Complex>;
    for (int64_t width = 1; width < n; ++width)
    {
        const int64_t start = upper ? 0 : n - width;
        const int64_t pivot = upper ? width - 1 : start;
        const int64_t source = upper ? pivot + 1 : pivot - 1;
        const Reflector<Complex> h{start, width, pivot, V::Read(tau, upper ? pivot : source)};
        if (h.Active())
        {
            h.Load(a, work, lda, source, tid);
        }
        Barrier();
        h.WritePivot(a, work, n, lda, tid);
        if (h.Active())
        {
            h.Apply(a, work, lda, upper, tid);
        }
        Barrier();
    }
    WriteFixedColumn<Complex>(a, n, lda, upper, tid);
}
}  // namespace FormQ

#undef FORM_Q_INLINE
