/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gesvdj_device.h
 * \brief One-sided Jacobi SVD shared by real/complex and single/batched AscendC entry points.
 */

#ifndef ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_DEVICE_H
#define ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_DEVICE_H

#include <cfloat>
#include <climits>
#include <cstdint>

#include "kernel_operator.h"
#include "gesvdj_parallel.h"
#include "gesvdj_scalar.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

namespace GesvdjDevice
{
// Scale each column independently so that small columns survive next to large ones.
template <bool complex, class Storage>
__aicore__ inline float ColumnNorm(Storage b, int rows, int column)
{
    const int64_t start = static_cast<int64_t>(column) * rows;
    uint32_t maxBits = 0U;
    for (int row = 0; row < rows; ++row)
    {
        const Value value = Load<complex>(b, start + row);
        const uint32_t reBits = BitMagnitude(value.real);
        const uint32_t imBits = BitMagnitude(value.imag);
        if (reBits >= FLOAT_EXP_MASK || imBits >= FLOAT_EXP_MASK)
        {
            return Abs(value.real) + Abs(value.imag);
        }
        const uint32_t entryMax = reBits > imBits ? reBits : imBits;
        maxBits = maxBits > entryMax ? maxBits : entryMax;
    }
    if (maxBits == 0U)
    {
        return 0.0f;
    }
    if (maxBits < FLOAT_TINY_BITS)
    {
        return ScaledTinyColumnNorm<complex>(b, start, rows, maxBits);
    }
    const float scale = BitsToFloat(maxBits);
    float sum = 0.0f;
    for (int row = 0; row < rows; ++row)
    {
        const Value value = Divide(Load<complex>(b, start + row), scale);
        sum += value.real * value.real + value.imag * value.imag;
    }
    return scale * sqrt(sum);
}

template <bool complex, class Storage>
__aicore__ inline Value NormalizedDot(Storage b, int rows, int p, int q, float normP, float normQ)
{
    Value dotScaled = MakeValue(0.0f);
    for (int row = 0; row < rows; ++row)
    {
        const Value rawLhs = Divide(Load<complex>(b, static_cast<int64_t>(p) * rows + row), normP);
        const Value rawRhs = Divide(Load<complex>(b, static_cast<int64_t>(q) * rows + row), normQ);
        dotScaled = Add(dotScaled, Multiply(Conjugate(ScaleValueByPow24(rawLhs)), ScaleValueByPow24(rawRhs)));
    }
    return UnscaleValueByPow48(dotScaled);
}

struct Convergence
{
    float correlation;
    float residual;
};

template <bool complex, class Storage>
__aicore__ inline Convergence Measure(Storage b, Storage norms, int rows, int cols)
{
    Convergence result{0.0f, 0.0f};
    bool finite = true;
    for (int column = 0; column < cols; ++column)
    {
        norms[column] = ColumnNorm<complex>(b, rows, column);
        finite = finite && norms[column] <= FLT_MAX;
    }
    if (!finite)
    {
        return Convergence{-1.0f, FLT_MAX};
    }
    for (int p = 0; p < cols; ++p)
    {
        for (int q = p + 1; q < cols; ++q)
        {
            const float normP = norms[p];
            const float normQ = norms[q];
            if (HasPositiveMagnitude(normP) && HasPositiveMagnitude(normQ))
            {
                const float rho = Magnitude(NormalizedDot<complex>(b, rows, p, q, normP, normQ));
                result.correlation = Maximum(result.correlation, rho);
                const float contribution = Magnitude(MakeValue(rho * normP, rho * normQ));
                result.residual = Magnitude(MakeValue(result.residual, contribution));
            }
        }
    }
    return result;
}

template <bool complex, class Storage>
__aicore__ inline void ApplyRotation(Storage b, int rows, int p, int q, float cosine, float sine, Value conjugatePhase)
{
    const Value pCoefficient = Scale(conjugatePhase, sine);
    const Value qCoefficient = Scale(conjugatePhase, cosine);
    for (int row = 0; row < rows; ++row)
    {
        const int64_t pIndex = static_cast<int64_t>(p) * rows + row;
        const int64_t qIndex = static_cast<int64_t>(q) * rows + row;
        const Value oldP = Load<complex>(b, pIndex);
        const Value oldQ = Load<complex>(b, qIndex);
        const uint32_t maxBits = MaxValueBits(oldP, oldQ);
        if (maxBits > 0U && maxBits < FLOAT_TINY_BITS)
        {
            const Value sp = MakeValue(ScaleByPow24(oldP.real), ScaleByPow24(oldP.imag));
            const Value sq = MakeValue(ScaleByPow24(oldQ.real), ScaleByPow24(oldQ.imag));
            const Value np = Add(Scale(sp, cosine), Multiply(pCoefficient, sq));
            const Value nq = Add(Scale(sp, -sine), Multiply(qCoefficient, sq));
            Store<complex>(b, pIndex, UnscaleValueByPow24(np));
            Store<complex>(b, qIndex, UnscaleValueByPow24(nq));
        }
        else
        {
            Store<complex>(b, pIndex, Add(Scale(oldP, cosine), Multiply(pCoefficient, oldQ)));
            Store<complex>(b, qIndex, Add(Scale(oldP, -sine), Multiply(qCoefficient, oldQ)));
        }
    }
}

struct LimitingProjectionArgs
{
    int64_t smallOffset;
    int64_t largeOffset;
    int rows;
    float smallNorm;
    float largeNorm;
    Value rawCoeff;
};

template <bool complex, class Storage>
__aicore__ inline void ApplyLimitingProjection(Storage b, const LimitingProjectionArgs& args)
{
    const bool useScaled = BitMagnitude(args.smallNorm) < FLOAT_SCALE_LIMIT_BITS;
    const Value coeff = useScaled ? MakeValue(ScaledProductByPow24(args.rawCoeff.real, -args.smallNorm),
                                              ScaledProductByPow24(args.rawCoeff.imag, -args.smallNorm))
                                  : Scale(args.rawCoeff, -args.smallNorm);
    for (int row = 0; row < args.rows; ++row)
    {
        const Value unit = Divide(Load<complex>(b, args.largeOffset + row), args.largeNorm);
        const Value oldSmall = Load<complex>(b, args.smallOffset + row);
        if (useScaled)
        {
            const Value sOld = ScaleValueByPow24(oldSmall);
            const Value sUpdate = UnscaleValueByPow24(Multiply(ScaleValueByPow24(unit), coeff));
            Store<complex>(b, args.smallOffset + row, UnscaleValueByPow24(Add(sOld, sUpdate)));
        }
        else
        {
            Store<complex>(b, args.smallOffset + row, Add(oldSmall, Multiply(unit, coeff)));
        }
    }
}

template <bool complex, class Storage>
__aicore__ inline void RotatePair(Storage b, Storage right, int rows, int cols, int p, int q, bool vectors)
{
    const float normP = ColumnNorm<complex>(b, rows, p);
    const float normQ = ColumnNorm<complex>(b, rows, q);
    if (!(HasPositiveMagnitude(normP) && HasPositiveMagnitude(normQ)))
    {
        return;
    }
    const Value dot = NormalizedDot<complex>(b, rows, p, q, normP, normQ);
    const float rho = Magnitude(dot);
    // Divide the two-column Gram matrix by the larger squared norm.
    const float scale = BitMagnitude(normP) >= BitMagnitude(normQ) ? normP : normQ;
    const float x = DivideScalar(normP, scale);
    const float y = DivideScalar(normQ, scale);
    if (HasPositiveMagnitude(rho) &&
        (BitMagnitude(x) < FLOAT_MIN_NORMAL_BITS || BitMagnitude(y) < FLOAT_MIN_NORMAL_BITS))
    {
        // The sine rounds to zero (or is flushed) in FP32, but its product
        // with the large column can still be significant. Apply the limiting
        // projection in the small column's units. The right factor rounds to identity.
        const bool smallP = BitMagnitude(normP) < BitMagnitude(normQ);
        const LimitingProjectionArgs args{static_cast<int64_t>(smallP ? p : q) * rows,
                                          static_cast<int64_t>(smallP ? q : p) * rows, rows, smallP ? normP : normQ,
                                          scale, smallP ? Conjugate(dot) : dot};
        ApplyLimitingProjection<complex>(b, args);
        return;
    }
    const float coupling = MultiplyScalarSafe(rho, x * y);
    if (!HasPositiveMagnitude(coupling))
    {
        return;
    }
    const float delta = 0.5f * (x - y) * (x + y);
    const float denominator = (delta == 0.0f) ? coupling : (Abs(delta) + Magnitude(MakeValue(delta, coupling)));
    const float tangent = DivideScalar(delta >= 0.0f ? coupling : -coupling, denominator);
    const float cosine = 1.0f / sqrt(1.0f + tangent * tangent);
    const float sine = MultiplyScalarSafe(cosine, tangent);
    const Value conjugatePhase = Divide(Conjugate(dot), rho);
    ApplyRotation<complex>(b, rows, p, q, cosine, sine, conjugatePhase);
    if (vectors)
    {
        ApplyRotation<complex>(right, cols, p, q, cosine, sine, conjugatePhase);
    }
}

template <bool complex, class Storage>
__aicore__ inline void CopyInput(const __gm__ float* a, Storage b, int m, int n, int lda, bool swapped)
{
    const int rows = swapped ? n : m;
    const int cols = swapped ? m : n;
    for (int column = 0; column < cols; ++column)
    {
        for (int row = 0; row < rows; ++row)
        {
            Value value = swapped ? Load<complex>(a, static_cast<int64_t>(row) * lda + column)
                                  : Load<complex>(a, static_cast<int64_t>(column) * lda + row);
            if (swapped)
            {
                value = Conjugate(value);
            }
            Store<complex>(b, static_cast<int64_t>(column) * rows + row, value);
        }
    }
}

template <bool complex, class Storage>
__aicore__ inline void InitializeRight(Storage right, int cols)
{
    for (int column = 0; column < cols; ++column)
    {
        for (int row = 0; row < cols; ++row)
        {
            Store<complex>(right, static_cast<int64_t>(column) * cols + row, MakeValue(row == column ? 1.0f : 0.0f));
        }
    }
}

template <bool complex, class Storage>
__aicore__ inline void SwapColumns(Storage matrix, int rows, int lhs, int rhs)
{
    for (int row = 0; row < rows; ++row)
    {
        const int64_t lhsIndex = static_cast<int64_t>(lhs) * rows + row;
        const int64_t rhsIndex = static_cast<int64_t>(rhs) * rows + row;
        const Value temporary = Load<complex>(matrix, lhsIndex);
        Store<complex>(matrix, lhsIndex, Load<complex>(matrix, rhsIndex));
        Store<complex>(matrix, rhsIndex, temporary);
    }
}

template <bool complex, class Storage>
__aicore__ inline void WriteRight(Storage right, Storage output, int ld, int cols)
{
    for (int column = 0; column < cols; ++column)
    {
        for (int row = 0; row < cols; ++row)
        {
            Store<complex>(output, static_cast<int64_t>(column) * ld + row,
                           Load<complex>(right, static_cast<int64_t>(column) * cols + row));
        }
    }
}

template <bool complex, class Storage>
__aicore__ inline float OrthogonalizeCandidate(Storage left, int ld, int rows, int column, int candidate, int leftCols)
{
    for (int row = 0; row < rows; ++row)
    {
        Store<complex>(left, static_cast<int64_t>(column) * ld + row, MakeValue(row == candidate ? 1.0f : 0.0f));
    }
    for (int pass = 0; pass < 2; ++pass)
    {
        for (int previous = 0; previous < leftCols; ++previous)
        {
            if (previous == column)
            {
                continue;
            }
            Value dot = MakeValue(0.0f);
            for (int row = 0; row < rows; ++row)
            {
                const Value basis = Load<complex>(left, static_cast<int64_t>(previous) * ld + row);
                const Value value = Load<complex>(left, static_cast<int64_t>(column) * ld + row);
                dot = Add(dot, Multiply(Conjugate(basis), value));
            }
            for (int row = 0; row < rows; ++row)
            {
                const int64_t basisIndex = static_cast<int64_t>(previous) * ld + row;
                const int64_t valueIndex = static_cast<int64_t>(column) * ld + row;
                const Value basis = Load<complex>(left, basisIndex);
                const Value value = Load<complex>(left, valueIndex);
                Store<complex>(left, valueIndex, Add(value, Scale(Multiply(basis, dot), -1.0f)));
            }
        }
    }
    float norm2 = 0.0f;
    for (int row = 0; row < rows; ++row)
    {
        const Value value = Load<complex>(left, static_cast<int64_t>(column) * ld + row);
        norm2 += value.real * value.real + value.imag * value.imag;
    }
    return norm2;
}

template <bool complex, class Storage>
__aicore__ inline void WriteComplement(Storage left, int ld, int rows, int column, int leftCols)
{
    int selected = 0;
    float bestScore = -1.0f;
    for (int candidate = 0; candidate < rows; ++candidate)
    {
        float score = 1.0f;
        for (int previous = 0; previous < leftCols; ++previous)
        {
            if (previous == column)
            {
                continue;
            }
            const Value value = Load<complex>(left, static_cast<int64_t>(previous) * ld + candidate);
            score -= value.real * value.real + value.imag * value.imag;
        }
        if (score > bestScore)
        {
            bestScore = score;
            selected = candidate;
        }
    }
    float norm2 = OrthogonalizeCandidate<complex>(left, ld, rows, column, selected, leftCols);
    if (!(norm2 > 1.0e-12f) || !(norm2 - norm2 == 0.0f))
    {
        for (int candidate = 0; candidate < rows; ++candidate)
        {
            norm2 = OrthogonalizeCandidate<complex>(left, ld, rows, column, candidate, leftCols);
            if (norm2 > 1.0e-12f && norm2 - norm2 == 0.0f)
            {
                break;
            }
        }
    }
    const float norm = sqrt(norm2);
    if (!(norm > 0.0f))
    {
        return;
    }
    for (int row = 0; row < rows; ++row)
    {
        const int64_t index = static_cast<int64_t>(column) * ld + row;
        Store<complex>(left, index, Scale(Load<complex>(left, index), 1.0f / norm));
    }
}

template <bool complex, class Storage>
__aicore__ inline void WriteLeft(Storage b, Storage s, Storage left, int ld, int rows, int cols, int leftCols)
{
    for (int column = 0; column < leftCols; ++column)
    {
        if (column < cols && HasPositiveMagnitude(s[column]))
        {
            for (int row = 0; row < rows; ++row)
            {
                Store<complex>(left, static_cast<int64_t>(column) * ld + row,
                               Divide(Load<complex>(b, static_cast<int64_t>(column) * rows + row), s[column]));
            }
        }
        else
        {
            // Empty slots contribute zero until their complement is constructed.
            for (int row = 0; row < rows; ++row)
            {
                Store<complex>(left, static_cast<int64_t>(column) * ld + row, MakeValue(0.0f));
            }
        }
    }
    for (int column = 0; column < leftCols; ++column)
    {
        if (column >= cols || !HasPositiveMagnitude(s[column]))
        {
            WriteComplement<complex>(left, ld, rows, column, leftCols);
        }
    }
}

template <bool complex, class Storage>
__aicore__ inline void SortColumns(Storage b, Storage right, Storage s, int rows, int cols, bool vectors,
                                   int count = INT_MAX, int first = 0)
{
    for (int column = first; column < cols && column < count; ++column)
    {
        int maximum = column;
        for (int candidate = column + 1; candidate < cols; ++candidate)
        {
            if (s[candidate] > s[maximum])
            {
                maximum = candidate;
            }
        }
        if (maximum != column)
        {
            const float temporary = s[column];
            s[column] = s[maximum];
            s[maximum] = temporary;
            if (vectors)
            {
                SwapColumns<complex>(b, rows, column, maximum);
                SwapColumns<complex>(right, cols, column, maximum);
            }
        }
    }
}

template <bool complex, class Storage>
__aicore__ inline Convergence SweepColumns(Storage b, Storage right, Storage s, int rows, int cols, bool vectors,
                                           float tolerance, int maxSweeps, int& executedSweeps)
{
    Convergence state = Measure<complex>(b, s, rows, cols);
    while (state.correlation > tolerance && executedSweeps < maxSweeps)
    {
        for (int p = 0; p < cols; ++p)
        {
            for (int q = p + 1; q < cols; ++q)
            {
                RotatePair<complex>(b, right, rows, cols, p, q, vectors);
            }
        }
        ++executedSweeps;
        state = Measure<complex>(b, s, rows, cols);
    }
    return state;
}
}  // namespace GesvdjDevice

#endif  // ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_DEVICE_H
