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

#include "cheevj_simt.h"

namespace Cheevj
{
namespace
{
constexpr int AREA = PANEL * PANEL;

struct Pair
{
    int p;
    int q;
};

// Fix the last index and rotate all others. SIMT needs indices and Cube needs tile offsets.
template <int STRIDE = 1>
__aicore__ inline constexpr Pair Pivot(int m, int round, int i)
{
    if (i == 0) return {round * STRIDE, (m - 1) * STRIDE};
    const int p = round + i;
    const int q = round - i;
    return {(p >= m - 1 ? p - (m - 1) : p) * STRIDE, (q < 0 ? q + m - 1 : q) * STRIDE};
}

// After the first stage, pairs within either tile have already been visited.
__simt_callee__ inline Pair LocalPair(int m, bool full, int round, int i)
{
    if (full) return Pivot(m, round, i);
    return {i, TILE + (i + round) % TILE};
}

__simt_callee__ inline int GlobalIndex(Pair tiles, int k)
{
    return k < TILE ? tiles.p * TILE + k : tiles.q * TILE + k - TILE;
}

// Keep the roundoff from each diagonal update for the next complex rotation.
__simt_callee__ inline void AddDiagonal(__ubuf__ float* diagonal, __ubuf__ float* low, float value, float increment)
{
    const float sum = value + increment;
    const float part = sum - value;
    *low = (value - (sum - part)) + (increment - part);
    *diagonal = sum;
}

struct Complex
{
    float real;
    float imag;
};

struct Rotation
{
    float real;  // Real and imaginary parts of the complex sine.
    float imag;
    float loss;  // 1 - cosine, computed without cancellation.
};

// The real and imaginary parts occupy consecutive m-by-m planes.
struct LocalPanel
{
    float matrix[2 * AREA];
    float vectors[2 * AREA];
    float low[PANEL];
    Rotation rotations[TILE];
};

__simt_callee__ inline Complex Input(LaunchParams shape, const __gm__ float* a, int row, int col)
{
    if (row >= shape.n || col >= shape.n) return {};
    const bool reflect = shape.upper ? row > col : row < col;
    const int64_t index = reflect ? int64_t(row) * shape.lda + col : int64_t(col) * shape.lda + row;
    const float imag = row == col ? 0.0f : a[2 * index + 1];
    return {a[2 * index], reflect ? -imag : imag};
}

__simt_callee__ inline Complex Load(__ubuf__ float* data, int m, int k) { return {data[k], data[m * m + k]}; }

__simt_callee__ inline void Store(__ubuf__ float* data, int m, int k, Complex z)
{
    data[k] = z.real;
    data[m * m + k] = z.imag;
}

__simt_callee__ inline void StorePair(__ubuf__ float* matrix, int m, int row, int col, Complex z)
{
    Store(matrix, m, col * m + row, z);
    Store(matrix, m, row * m + col, {z.real, -z.imag});
}

struct RotationParameters
{
    float tr;
    float ti;
    Rotation rotation;
};

// A zero numerator gives an exact zero quotient for the finite nonzero denominators used here.
__simt_callee__ inline bool SafeComponent(float value, float bound) { return value == 0.0f || fabsf(value) >= bound; }

template <bool FAST>
__simt_callee__ inline float RotationDivide(float x, float y)
{
    return FAST ? __fdividef(x, y) : x / y;
}

template <bool FAST>
__simt_callee__ inline RotationParameters ComputeRotation(Complex b, float halfGap, float scale)
{
    const float d = RotationDivide<FAST>(halfGap, scale);
    const float u = RotationDivide<FAST>(b.real, scale);
    const float v = RotationDivide<FAST>(b.imag, scale);
    const float radius = sqrtf(fmaf(d, d, fmaf(u, u, v * v)));
    const float denominator = d < 0.0f ? d - radius : d + radius;
    const float tr = RotationDivide<FAST>(u, denominator);
    const float ti = RotationDivide<FAST>(v, denominator);
    const float normSq = fmaf(tr, tr, ti * ti);
    const float length = sqrtf(1.0f + normSq);
    const float loss = RotationDivide<FAST>(normSq, length * (1.0f + length));
    return {tr, ti, {RotationDivide<FAST>(tr, length), RotationDivide<FAST>(ti, length), loss}};
}

// J = [c, s; -conj(s), c]. Solve directly for t = s/c with the phase of A[p,q].
// Scaling the three real components together avoids both |b|^2 overflow and division by |b|.
__simt_callee__ inline Rotation Diagonalize(__ubuf__ LocalPanel* panel, int m, Pair pair)
{
    auto* matrix = panel->matrix;
    const int p = pair.p;
    const int q = pair.q;
    const Complex b = Load(matrix, m, q * m + p);
    if (b.real == 0.0f && b.imag == 0.0f) return {};

    const float x = matrix[p * (m + 1)];
    const float y = matrix[q * (m + 1)];
    const float xLow = panel->low[p];
    const float yLow = panel->low[q];
    const float halfGap = ((y - x) + (yLow - xLow)) * 0.5f;
    const float scale = fmaxf(fmaxf(fabsf(halfGap), 0x1p-126f), fmaxf(fabsf(b.real), fabsf(b.imag)));
    // Keep nonzero inputs and division results normal. The smallest allowed component is
    // 2^-40 * 2^-82 = 2^-122. After scaling, |denominator| is in [1, 3).
    // At least one scaled component of b must reach 2^-58 so that normSq and loss also stay normal.
    const float componentBound = scale * 0x1p-82f;
    const bool fast = scale >= 0x1p-40f && scale <= 0x1p96f &&
                      fmaxf(fabsf(b.real), fabsf(b.imag)) >= scale * 0x1p-58f &&
                      SafeComponent(halfGap, componentBound) && SafeComponent(b.real, componentBound) &&
                      SafeComponent(b.imag, componentBound);
    const auto params = fast ? ComputeRotation<true>(b, halfGap, scale) : ComputeRotation<false>(b, halfGap, scale);
    const float tr = params.tr;
    const float ti = params.ti;
    AddDiagonal(matrix + p * (m + 1), panel->low + p, x, fmaf(-tr, b.real, fmaf(-ti, b.imag, xLow)));
    AddDiagonal(matrix + q * (m + 1), panel->low + q, y, fmaf(tr, b.real, fmaf(ti, b.imag, yLow)));
    StorePair(matrix, m, p, q, {});
    return params.rotation;
}

// [x, y] J. Conjugating s instead gives J^H [x, y]^T for the row update.
__simt_callee__ inline void Rotate(Complex& x, Complex& y, Rotation r)
{
    const Complex old = x;
    x.real -= fmaf(r.real, y.real, fmaf(r.imag, y.imag, r.loss * old.real));
    x.imag -= fmaf(r.real, y.imag, fmaf(-r.imag, y.real, r.loss * old.imag));
    y.real += fmaf(r.real, old.real, fmaf(-r.imag, old.imag, -r.loss * y.real));
    y.imag += fmaf(r.real, old.imag, fmaf(r.imag, old.real, -r.loss * y.imag));
}

__simt_callee__ inline void UpdateTile(__ubuf__ float* matrix, int m, Pair rows, Pair cols, Rotation left,
                                       Rotation right)
{
    Complex a = Load(matrix, m, cols.p * m + rows.p);
    Complex b = Load(matrix, m, cols.q * m + rows.p);
    Complex c = Load(matrix, m, cols.p * m + rows.q);
    Complex d = Load(matrix, m, cols.q * m + rows.q);
    Rotate(a, b, right);
    Rotate(c, d, right);
    left.imag = -left.imag;
    Rotate(a, c, left);
    Rotate(b, d, left);
    StorePair(matrix, m, rows.p, cols.p, a);
    StorePair(matrix, m, rows.p, cols.q, b);
    StorePair(matrix, m, rows.q, cols.p, c);
    StorePair(matrix, m, rows.q, cols.q, d);
}

__simt_callee__ inline Rotation ReadRotation(__ubuf__ Rotation* r) { return {r->real, r->imag, r->loss}; }

__simt_callee__ inline void LocalSweep(__ubuf__ LocalPanel* panel, int m, bool full, bool vectors)
{
    const int i = threadIdx.x % TILE;
    const int j = threadIdx.x / TILE;
    const int pairs = m / 2;
    for (int round = 0; round < (full ? m - 1 : TILE); ++round)
    {
        if (j == 0 && i < pairs)
        {
            const auto r = Diagonalize(panel, m, LocalPair(m, full, round, i));
            panel->rotations[i].real = r.real;
            panel->rotations[i].imag = r.imag;
            panel->rotations[i].loss = r.loss;
        }
        asc_syncthreads();
        if (i < pairs && j < pairs)
        {
            const Pair cols = LocalPair(m, full, round, j);
            const Rotation right = ReadRotation(panel->rotations + j);
            if (i < j)
            {
                const Rotation left = ReadRotation(panel->rotations + i);
                UpdateTile(panel->matrix, m, LocalPair(m, full, round, i), cols, left, right);
            }
            if (vectors)
            {
                for (int row = i; row < m; row += pairs)
                {
                    Complex x = Load(panel->vectors, m, cols.p * m + row);
                    Complex y = Load(panel->vectors, m, cols.q * m + row);
                    Rotate(x, y, right);
                    Store(panel->vectors, m, cols.p * m + row, x);
                    Store(panel->vectors, m, cols.q * m + row, y);
                }
            }
        }
        asc_syncthreads();
    }
}
}  // namespace
}  // namespace Cheevj
