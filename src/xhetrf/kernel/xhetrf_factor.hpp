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

#ifdef OPS_SOLVER_XHETRF_SIMT
#define XHETRF_INLINE __simt_callee__ inline
#else
#define XHETRF_INLINE inline
#endif

namespace Xhetrf
{
XHETRF_INLINE void Barrier()
{
#ifdef OPS_SOLVER_XHETRF_SIMT
    asc_syncthreads();
#endif
}

template <typename T>
XHETRF_INLINE T Abs(T x)
{
    return x < 0 ? -x : x;
}

// Off-diagonal elements are interleaved complex values. Diagonal entries are real.
template <typename T>
struct Value
{
    T re;
    T im;

    static constexpr T MAX_VALUE = sizeof(T) == sizeof(float) ? FLT_MAX : DBL_MAX;

    XHETRF_INLINE T Magnitude() const
    {
        // Use half the complex 1-norm for every pivot comparison. Halve before adding
        // only when necessary, so equal subnormal components still produce a nonzero norm.
        const T x = Abs(re);
        const T y = Abs(im);
        if (x > MAX_VALUE / 2 || y > MAX_VALUE / 2)
        {
            return x / 2 + y / 2;
        }
        const T sum = x + y;
        const T halfSum = sum / 2;
        return halfSum == 0 ? sum : halfSum;
    }

    XHETRF_INLINE Value operator-(Value b) const { return {re - b.re, im - b.im}; }

    XHETRF_INLINE Value operator*(Value b) const { return {re * b.re - im * b.im, re * b.im + im * b.re}; }

    XHETRF_INLINE Value Conj() const { return {re, -im}; }

    XHETRF_INLINE Value DivideBy(T b) const
    {
        // PrepareBlock reports singular pivots before the update. Guard the division locally as well.
        if (b == 0)
        {
            return {};
        }
        return {re / b, im / b};
    }
};

struct Pivot
{
    int64_t index;
    int64_t width;
};

// Reversing both axes of an upper triangle gives a lower triangle with the same packing rules.
template <typename T, typename Pointer>
struct Triangle
{
    using Scalar = Value<T>;
    Pointer data;
    int64_t n;
    int64_t lda;
    bool upper;

    XHETRF_INLINE int64_t Physical(int64_t i) const { return upper ? n - 1 - i : i; }

    XHETRF_INLINE Scalar Load(int64_t row, int64_t col) const
    {
        const int64_t index = Physical(row) + Physical(col) * lda;
        return {data[2 * index], row == col ? T(0) : data[2 * index + 1]};
    }

    XHETRF_INLINE void Store(int64_t row, int64_t col, Scalar value) const
    {
        const int64_t index = Physical(row) + Physical(col) * lda;
        data[2 * index] = value.re;
        data[2 * index + 1] = row == col ? T(0) : value.im;
    }

    static constexpr T ALPHA = static_cast<T>(0.6403882032022076);  // (1 + sqrt(17)) / 8

    XHETRF_INLINE Pivot Choose(int64_t k, bool pivoting) const
    {
        if (!pivoting || k + 1 == n)
        {
            return {k, 1};
        }
        const T diagonal = Load(k, k).Magnitude();
        T columnMax = 0;
        int64_t p = k;
        for (int64_t i = k + 1; i < n; ++i)
        {
            const T candidate = Load(i, k).Magnitude();
            // Resolve ties in the original column order, also for an upper factorization.
            if (candidate > columnMax || (upper && candidate == columnMax))
            {
                p = i;
                columnMax = candidate;
            }
        }
        if (columnMax == 0 || diagonal >= ALPHA * columnMax)
        {
            return {k, 1};
        }
        T rowMax = columnMax;
        for (int64_t j = k + 1; j < n; ++j)
        {
            if (j != p)
            {
                const T candidate = (j < p ? Load(p, j) : Load(j, p)).Magnitude();
                rowMax = candidate > rowMax ? candidate : rowMax;
            }
        }
        if (diagonal >= ALPHA * columnMax * (columnMax / rowMax))
        {
            return {k, 1};
        }
        return {p, Load(p, p).Magnitude() >= ALPHA * rowMax ? 1 : 2};
    }

    XHETRF_INLINE void Exchange(int64_t r1, int64_t c1, int64_t r2, int64_t c2) const
    {
        const Scalar first = Load(r1, c1);
        Store(r1, c1, Load(r2, c2));
        Store(r2, c2, first);
    }

    // Interchange only the active submatrix. Earlier columns keep their LAPACK packed multipliers.
    XHETRF_INLINE void Interchange(int64_t k, Pivot pivot, int lane = 0, int lanes = 1) const
    {
        const int64_t q = k + pivot.width - 1;
        const int64_t p = pivot.index;
        if (q == p)
        {
            return;
        }
        if (lane == 0)
        {
            Exchange(q, q, p, p);
            if (pivot.width == 2)
            {
                Exchange(q, k, p, k);
            }
            // Crossing the diagonal reflects entries into the opposite triangle.
            Store(p, q, Load(p, q).Conj());
        }
        for (int64_t i = q + 1 + lane; i < p; i += lanes)
        {
            const Scalar first = Load(i, q);
            Store(i, q, Load(p, i).Conj());
            Store(p, i, first.Conj());
        }
        for (int64_t i = p + 1 + lane; i < n; i += lanes)
        {
            Exchange(i, q, i, p);
        }
    }

    struct PivotBlock
    {
        T scale;
        T determinant;
        Scalar first;
        Scalar second;
        Scalar offDiagonal;
    };

    XHETRF_INLINE bool PrepareBlock(int64_t k, int64_t width, PivotBlock& block) const
    {
        if (width == 1)
        {
            block.scale = Load(k, k).re;
            return block.scale != 0;
        }
        // Normalize D = [[a, conj(z)], [z, b]] before computing a*b - |z|^2.
        const Scalar z = Load(k + 1, k);
        block.scale = Abs(z.re) > Abs(z.im) ? Abs(z.re) : Abs(z.im);
        if (block.scale == 0)
        {
            return false;
        }
        block.first = Load(k, k).DivideBy(block.scale);
        block.second = Load(k + 1, k + 1).DivideBy(block.scale);
        block.offDiagonal = z.DivideBy(block.scale);
        const Scalar c = block.offDiagonal;
        block.determinant = block.first.re * block.second.re - (c.re * c.re + c.im * c.im);
        return block.determinant != 0;
    }

    XHETRF_INLINE void Multipliers(int64_t k, int64_t width, int64_t row, const PivotBlock& block, Scalar& x,
                                   Scalar& y) const
    {
        const Scalar u = Load(row, k).DivideBy(block.scale);
        if (width == 1)
        {
            x = u;
            return;
        }
        const Scalar v = Load(row, k + 1).DivideBy(block.scale);
        x = (block.second * u - block.offDiagonal * v).DivideBy(block.determinant);
        y = (block.first * v - block.offDiagonal.Conj() * u).DivideBy(block.determinant);
    }

    XHETRF_INLINE void Update(int64_t k, int64_t width, const PivotBlock& block, int lane, int lanes) const
    {
        const int64_t start = k + width;
        for (int64_t row = start + lane; row < n; row += lanes)
        {
            Scalar x{}, y{};
            Multipliers(k, width, row, block, x, y);
            for (int64_t col = start; col <= row; ++col)
            {
                Scalar value = Load(row, col) - x * Load(col, k).Conj();
                if (width == 2)
                {
                    value = value - y * Load(col, k + 1).Conj();
                }
                Store(row, col, value);
            }
        }
        // All rows in the Schur update need the original pivot columns.
        Barrier();
        StoreMultipliers(k, width, block, lane, lanes);
    }

    XHETRF_INLINE void StoreMultipliers(int64_t k, int64_t width, const PivotBlock& block, int lane, int lanes) const
    {
        const int64_t start = k + width;
        for (int64_t row = start + lane; row < n; row += lanes)
        {
            Scalar x{}, y{};
            Multipliers(k, width, row, block, x, y);
            Store(row, k, x);
            if (width == 2)
            {
                Store(row, k + 1, y);
            }
        }
    }

    template <typename Indices>
    XHETRF_INLINE void RecordPivot(int64_t k, Pivot pivot, Indices ipiv) const
    {
        // Zero the imaginary part even for a singular or final pivot.
        Store(k, k, Load(k, k));
        if (pivot.width == 2)
        {
            Store(k + 1, k + 1, Load(k + 1, k + 1));
        }
        if (ipiv != nullptr)
        {
            const int64_t index = Physical(pivot.index) + 1;
            ipiv[Physical(k)] = pivot.width == 1 ? index : -index;
            if (pivot.width == 2)
            {
                ipiv[Physical(k + 1)] = -index;
            }
        }
    }

    template <typename Indices>
    XHETRF_INLINE int Factor(Indices ipiv, int lane, int lanes, int64_t first = 0) const
    {
        int info = 0;
        for (int64_t k = first; k < n;)
        {
            const Pivot pivot = Choose(k, ipiv != nullptr);
            Barrier();
            if (lane == 0)
            {
                Interchange(k, pivot);
                RecordPivot(k, pivot, ipiv);
            }
            Barrier();
            PivotBlock block{};
            if (!PrepareBlock(k, pivot.width, block))
            {
                if (info == 0)
                {
                    info = static_cast<int>(Physical(k) + 1);
                }
            }
            else
            {
                Update(k, pivot.width, block, lane, lanes);
            }
            Barrier();
            k += pivot.width;
        }
        return info;
    }
};
}  // namespace Xhetrf

#undef XHETRF_INLINE
