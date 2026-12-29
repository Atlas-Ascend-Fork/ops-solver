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

#ifdef OPS_SOLVER_XSYTRF_SIMT
#define XSYTRF_INLINE __simt_callee__ inline
#else
#define XSYTRF_INLINE inline
#endif

namespace Xsytrf
{
XSYTRF_INLINE void Barrier()
{
#ifdef OPS_SOLVER_XSYTRF_SIMT
    asc_syncthreads();
#endif
}

template <typename T>
XSYTRF_INLINE T Abs(T x)
{
    return x < 0 ? -x : x;
}

template <typename T>
struct ScalarTraits;

template <>
struct ScalarTraits<float>
{
    using Bits = uint32_t;
    static constexpr Bits MAG_MASK = 0x7fffffffU;
    static constexpr Bits SIGN_MASK = 0x80000000U;
    static constexpr Bits MIN_NORMAL_BITS = 0x00800000U;
    static constexpr Bits TINY_BITS = 0x0d800000U;
    static constexpr Bits HUGE_BITS = 0x7d800000U;
    static constexpr Bits EXP_MASK = 0x7f800000U;
    static constexpr Bits SUBNORMAL_BIAS_BITS = 0x0c800000U;
    static constexpr float MAX_VALUE = FLT_MAX;
    static constexpr float SCALE_UP = 0x1p24f;
    static constexpr float UNSCALE_UP = 0x1p-24f;

    XSYTRF_INLINE static Bits ToBits(float x) { union { float v; Bits b; } r{x}; return r.b; }
    XSYTRF_INLINE static float FromBits(Bits b) { union { Bits b; float v; } r{b}; return r.v; }
};

template <>
struct ScalarTraits<double>
{
    using Bits = uint64_t;
    static constexpr Bits MAG_MASK = 0x7fffffffffffffffULL;
    static constexpr Bits SIGN_MASK = 0x8000000000000000ULL;
    static constexpr Bits MIN_NORMAL_BITS = 0x0010000000000000ULL;
    static constexpr Bits TINY_BITS = 0x03f0000000000000ULL;
    static constexpr Bits HUGE_BITS = 0x7fb0000000000000ULL;
    static constexpr Bits EXP_MASK = 0x7ff0000000000000ULL;
    static constexpr Bits SUBNORMAL_BIAS_BITS = 0x0370000000000000ULL;
    static constexpr double MAX_VALUE = DBL_MAX;
    static constexpr double SCALE_UP = 0x1p54;
    static constexpr double UNSCALE_UP = 0x1p-54;

    XSYTRF_INLINE static Bits ToBits(double x) { union { double v; Bits b; } r{x}; return r.b; }
    XSYTRF_INLINE static double FromBits(Bits b) { union { Bits b; double v; } r{b}; return r.v; }
};

template <typename T>
XSYTRF_INLINE typename ScalarTraits<T>::Bits BitMagnitude(T x)
{
    return ScalarTraits<T>::ToBits(x) & ScalarTraits<T>::MAG_MASK;
}

template <typename T>
XSYTRF_INLINE bool IsSubnormalScalar(T x)
{
    const auto mag = BitMagnitude(x);
    return mag > 0 && mag < ScalarTraits<T>::MIN_NORMAL_BITS;
}

// Lift subnormal operands into the normal range via integer bias subtraction to avoid DAZ/FTZ flushing.
template <typename T>
XSYTRF_INLINE T ScaleUpSubnormal(T x)
{
    using Traits = ScalarTraits<T>;
    const typename Traits::Bits bits = Traits::ToBits(x);
    const typename Traits::Bits mag = bits & Traits::MAG_MASK;
    if (mag > 0 && mag < Traits::MIN_NORMAL_BITS)
    {
        const typename Traits::Bits biasBits = (bits & Traits::SIGN_MASK) | Traits::SUBNORMAL_BIAS_BITS;
        return Traits::FromBits(biasBits | mag) - Traits::FromBits(biasBits);
    }
    return x * Traits::SCALE_UP;
}

// Real and interleaved complex arithmetic. Symmetric rank updates use a transpose, never an adjoint.
template <typename T, bool Complex>
struct Value
{
    T re;
    T im;

    static constexpr T MAX_VALUE = ScalarTraits<T>::MAX_VALUE;

    XSYTRF_INLINE bool IsZero() const
    {
        if constexpr (!Complex)
        {
            return BitMagnitude(re) == 0;
        }
        return BitMagnitude(re) == 0 && BitMagnitude(im) == 0;
    }

    XSYTRF_INLINE T Magnitude() const
    {
        if constexpr (!Complex)
        {
            return Abs(re);
        }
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

    XSYTRF_INLINE Value operator-(Value b) const { return {re - b.re, im - b.im}; }

    XSYTRF_INLINE Value operator*(Value b) const
    {
        if constexpr (Complex)
        {
            return {re * b.re - im * b.im, re * b.im + im * b.re};
        }
        return {re * b.re, 0};
    }

    struct ScaledOperand
    {
        T re;
        T im;
        T scale;
        T invScale;
    };

    XSYTRF_INLINE static ScaledOperand ScaleComplexOperand(Value v)
    {
        using Traits = ScalarTraits<T>;
        const auto reMag = BitMagnitude(v.re);
        const auto imMag = BitMagnitude(v.im);
        const auto maxMag = reMag > imMag ? reMag : imMag;
        if (maxMag >= Traits::HUGE_BITS && maxMag < Traits::EXP_MASK)
        {
            return {v.re * T(0.0625), v.im * T(0.0625), T(0.0625), T(16)};
        }
        if (maxMag > 0 && maxMag < Traits::TINY_BITS)
        {
            return {ScaleUpSubnormal(v.re), ScaleUpSubnormal(v.im), Traits::SCALE_UP, Traits::UNSCALE_UP};
        }
        return {v.re, v.im, T(1), T(1)};
    }

    XSYTRF_INLINE static T QuietNan()
    {
        using Traits = ScalarTraits<T>;
        return Traits::FromBits(Traits::EXP_MASK | (Traits::MIN_NORMAL_BITS >> 1));
    }

    XSYTRF_INLINE static Value DivideByZeroReal(T num, T den)
    {
        using Traits = ScalarTraits<T>;
        const auto numMag = BitMagnitude(num);
        if (numMag == 0 || numMag > Traits::EXP_MASK) return {QuietNan(), 0};
        const auto sign = (Traits::ToBits(num) ^ Traits::ToBits(den)) & Traits::SIGN_MASK;
        return {Traits::FromBits(sign | Traits::EXP_MASK), 0};
    }

    XSYTRF_INLINE static Value DivideReal(Value a, Value b)
    {
        using Traits = ScalarTraits<T>;
        if (IsSubnormalScalar(b.re))
        {
            return {ScaleUpSubnormal(a.re) / ScaleUpSubnormal(b.re), 0};
        }
        if (b.re == 0) return DivideByZeroReal(a.re, b.re);
        if (b.re > 0 || b.re < 0)
        {
            if (IsSubnormalScalar(a.re)) return {(ScaleUpSubnormal(a.re) / b.re) * Traits::UNSCALE_UP, 0};
            return {a.re / b.re, 0};
        }
        return {a.re + b.re, 0};
    }

    XSYTRF_INLINE static T UnitInfComponent(T x)
    {
        using Traits = ScalarTraits<T>;
        if (BitMagnitude(x) != Traits::EXP_MASK) return 0;
        // Keep the sign conversion in integer arithmetic to avoid fcopysign on Ascend 950 SIMT.
        const int sign = static_cast<int>((Traits::ToBits(x) & Traits::SIGN_MASK) != 0);
        return static_cast<T>(1 - 2 * sign);
    }

    XSYTRF_INLINE static T InfFromDirection(T dir, bool indeterminate = false)
    {
        using Traits = ScalarTraits<T>;
        if (dir > 0) return Traits::FromBits(Traits::EXP_MASK);
        if (dir < 0) return Traits::FromBits(Traits::SIGN_MASK | Traits::EXP_MASK);
        return indeterminate ? QuietNan() : T(0);
    }

    XSYTRF_INLINE static Value DivideInfiniteNumerator(Value a, Value b)
    {
        const ScaledOperand sb = ScaleComplexOperand(b);
        if (sb.re == 0 && sb.im == 0) return {QuietNan(), QuietNan()};
        const T arU = UnitInfComponent(a.re), aiU = UnitInfComponent(a.im);
        if (sb.im == 0)
            return {arU != 0 ? InfFromDirection(arU * sb.re) : DivideReal({a.re, 0}, {b.re, 0}).re,
                    aiU != 0 ? InfFromDirection(aiU * sb.re) : DivideReal({a.im, 0}, {b.re, 0}).re};
        if (sb.re == 0)
            return {aiU != 0 ? InfFromDirection(aiU * sb.im) : DivideReal({a.im, 0}, {b.im, 0}).re,
                    arU != 0 ? InfFromDirection(-arU * sb.im) : DivideReal({-a.re, 0}, {b.im, 0}).re};
        const bool bothInf = arU != 0 && aiU != 0;
        return {InfFromDirection(arU * sb.re + aiU * sb.im, bothInf),
                InfFromDirection(aiU * sb.re - arU * sb.im, bothInf)};
    }

    XSYTRF_INLINE static bool TryDivideNonFinite(Value a, Value b, Value& out)
    {
        using Traits = ScalarTraits<T>;
        const auto aReMag = BitMagnitude(a.re);
        const auto aImMag = BitMagnitude(a.im);
        const auto aMax = aReMag > aImMag ? aReMag : aImMag;
        const auto bReMag = BitMagnitude(b.re);
        const auto bImMag = BitMagnitude(b.im);
        const auto bMax = bReMag > bImMag ? bReMag : bImMag;
        if (bMax > Traits::EXP_MASK)
        {
            const T nan = b.re + b.im;
            out = {nan, nan};
            return true;
        }
        if (bMax == Traits::EXP_MASK)
        {
            if (aMax < Traits::EXP_MASK)
            {
                out = {0, 0};
                return true;
            }
            const T infVal = bReMag == Traits::EXP_MASK ? b.re : b.im;
            const T nan = infVal - infVal;
            out = {nan, nan};
            return true;
        }
        if (aMax > Traits::EXP_MASK)
        {
            const T nan = a.re + a.im;
            out = {nan, nan};
            return true;
        }
        if (aMax == Traits::EXP_MASK)
        {
            out = DivideInfiniteNumerator(a, b);
            return true;
        }
        return false;
    }

    XSYTRF_INLINE static Value DivideComplex(Value a, Value b)
    {
        Value special{};
        if (TryDivideNonFinite(a, b, special))
        {
            return special;
        }
        // Scale numerator and denominator independently so huge/tiny pairs never underflow the divisor.
        const ScaledOperand sa = ScaleComplexOperand(a);
        const ScaledOperand sb = ScaleComplexOperand(b);
        if (sb.re == 0 && sb.im == 0) return {QuietNan(), QuietNan()};
        const T postScale = sb.scale * sa.invScale;
        if (BitMagnitude(sb.re) >= BitMagnitude(sb.im))
        {
            const T ratio = sb.im / sb.re;
            const T denominator = sb.re + sb.im * ratio;
            return {((sa.re + sa.im * ratio) / denominator) * postScale,
                    ((sa.im - sa.re * ratio) / denominator) * postScale};
        }
        const T ratio = sb.re / sb.im;
        const T denominator = sb.im + sb.re * ratio;
        return {((sa.re * ratio + sa.im) / denominator) * postScale,
                ((sa.im * ratio - sa.re) / denominator) * postScale};
    }

    // PrepareBlock checks the pivot and scaled determinant before any row is updated.
    XSYTRF_INLINE Value DivideBy(Value b) const
    {
        if constexpr (!Complex)
        {
            return DivideReal(*this, b);
        }
        return DivideComplex(*this, b);
    }
};

struct Pivot
{
    int64_t index;
    int64_t width;
};

// Reversing both axes of an upper triangle gives a lower triangle with the same packing rules.
template <typename T, bool Complex, typename Pointer>
struct Triangle
{
    using Scalar = Value<T, Complex>;
    Pointer data;
    int64_t n;
    int64_t lda;
    bool upper;

    XSYTRF_INLINE int64_t Physical(int64_t i) const { return upper ? n - 1 - i : i; }

    XSYTRF_INLINE Scalar Load(int64_t row, int64_t col) const
    {
        const int64_t index = Physical(row) + Physical(col) * lda;
        if constexpr (Complex)
        {
            return {data[2 * index], data[2 * index + 1]};
        }
        return {data[index], 0};
    }

    XSYTRF_INLINE void Store(int64_t row, int64_t col, Scalar value) const
    {
        const int64_t index = Physical(row) + Physical(col) * lda;
        if constexpr (Complex)
        {
            data[2 * index] = value.re;
            data[2 * index + 1] = value.im;
        }
        else
        {
            data[index] = value.re;
        }
    }

    XSYTRF_INLINE Pivot Choose(int64_t k, bool pivoting) const
    {
        if (!pivoting || k + 1 == n)
        {
            return {k, 1};
        }
        constexpr T alpha = static_cast<T>(0.6403882032022076);  // (1 + sqrt(17)) / 8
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
        if (columnMax == 0 || diagonal >= alpha * columnMax)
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
        if (diagonal >= alpha * columnMax * (columnMax / rowMax))
        {
            return {k, 1};
        }
        return {p, Load(p, p).Magnitude() >= alpha * rowMax ? 1 : 2};
    }

    XSYTRF_INLINE void Exchange(int64_t r1, int64_t c1, int64_t r2, int64_t c2) const
    {
        const Scalar first = Load(r1, c1);
        Store(r1, c1, Load(r2, c2));
        Store(r2, c2, first);
    }

    // Interchange only the active submatrix. Earlier columns keep their LAPACK packed multipliers.
    XSYTRF_INLINE void Interchange(int64_t k, Pivot pivot) const
    {
        const int64_t q = k + pivot.width - 1;
        const int64_t p = pivot.index;
        if (q == p)
        {
            return;
        }
        Exchange(q, q, p, p);
        if (pivot.width == 2)
        {
            Exchange(q, k, p, k);
        }
        for (int64_t i = q + 1; i < p; ++i)
        {
            Exchange(i, q, p, i);
        }
        for (int64_t i = p + 1; i < n; ++i)
        {
            Exchange(i, q, i, p);
        }
    }

    struct PivotBlock
    {
        Scalar divisor;
        Scalar first;
        Scalar second;
        Scalar determinant;
    };

    // All lanes must agree on singularity before entering the update and its barrier.
    XSYTRF_INLINE bool PrepareBlock(int64_t k, int64_t width, PivotBlock& block) const
    {
        block.divisor = Load(k + width - 1, k);
        if (block.divisor.IsZero())
        {
            return false;
        }
        if (width == 1)
        {
            return true;
        }
        // Scale the 2x2 block by its off-diagonal entry before forming the determinant.
        block.first = Load(k, k).DivideBy(block.divisor);
        block.second = Load(k + 1, k + 1).DivideBy(block.divisor);
        block.determinant = block.first * block.second - Scalar{1, 0};
        return !block.determinant.IsZero();
    }

    XSYTRF_INLINE void Multipliers(int64_t k, int64_t width, int64_t row, const PivotBlock& block, Scalar& x,
                                   Scalar& y) const
    {
        const Scalar u = Load(row, k);
        if (width == 1)
        {
            x = u.DivideBy(block.divisor);
            return;
        }
        const Scalar v = Load(row, k + 1);
        x = (block.second * u - v).DivideBy(block.determinant).DivideBy(block.divisor);
        y = (block.first * v - u).DivideBy(block.determinant).DivideBy(block.divisor);
    }

    XSYTRF_INLINE void Update(int64_t k, int64_t width, const PivotBlock& block, int lane, int lanes) const
    {
        const int64_t start = k + width;
        for (int64_t row = start + lane; row < n; row += lanes)
        {
            Scalar x{}, y{};
            Multipliers(k, width, row, block, x, y);
            for (int64_t col = start; col <= row; ++col)
            {
                Scalar value = Load(row, col) - x * Load(col, k);
                if (width == 2)
                {
                    value = value - y * Load(col, k + 1);
                }
                Store(row, col, value);
            }
        }
        // All rows in the Schur update need the original pivot columns.
        Barrier();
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
    XSYTRF_INLINE int Factor(Indices ipiv, int lane, int lanes) const
    {
        int info = 0;
        for (int64_t k = 0; k < n;)
        {
            const Pivot pivot = Choose(k, ipiv != nullptr);
            Barrier();
            if (lane == 0)
            {
                Interchange(k, pivot);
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
}  // namespace Xsytrf

#undef XSYTRF_INLINE
