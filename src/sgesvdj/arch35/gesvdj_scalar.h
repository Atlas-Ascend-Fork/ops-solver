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
 * \file gesvdj_scalar.h
 * \brief Scalar complex helpers and DAZ/FTZ-safe FP32 scaling for one-sided Jacobi SVD.
 */

#ifndef ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_SCALAR_H
#define ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_SCALAR_H

#include <cfloat>
#include <cstdint>

#include "kernel_operator.h"

namespace GesvdjDevice
{
struct Value
{
    float real;
    float imag;
};

__aicore__ inline Value MakeValue(float real, float imag = 0.0f) { return Value{real, imag}; }

__aicore__ inline Value Conjugate(Value value) { return MakeValue(value.real, -value.imag); }

__aicore__ inline Value Multiply(Value lhs, Value rhs)
{
    return MakeValue(lhs.real * rhs.real - lhs.imag * rhs.imag, lhs.real * rhs.imag + lhs.imag * rhs.real);
}

__aicore__ inline Value Add(Value lhs, Value rhs) { return MakeValue(lhs.real + rhs.real, lhs.imag + rhs.imag); }

__aicore__ inline Value Scale(Value value, float scale) { return MakeValue(value.real * scale, value.imag * scale); }

__aicore__ inline float Abs(float value) { return value >= 0.0f ? value : -value; }

__aicore__ inline float Maximum(float lhs, float rhs) { return lhs > rhs ? lhs : rhs; }

constexpr uint32_t FLOAT_MAG_MASK = 0x7fffffffU;
constexpr uint32_t FLOAT_SIGN_MASK = 0x80000000U;
constexpr uint32_t FLOAT_MIN_NORMAL_BITS = 0x00800000U;
constexpr uint32_t FLOAT_TINY_BITS = 0x0d800000U;
constexpr uint32_t FLOAT_EXP_MASK = 0x7f800000U;
constexpr uint32_t FLOAT_SUBNORMAL_BIAS_BITS = 0x0c800000U;
constexpr uint32_t FLOAT_SCALE_LIMIT_BITS = 0x71000000U;
constexpr float FLOAT_SCALE_POW24 = 0x1p24f;

__aicore__ inline uint32_t FloatToBits(float x)
{
    union
    {
        float value;
        uint32_t bits;
    } raw{x};
    return raw.bits;
}

__aicore__ inline float BitsToFloat(uint32_t bits)
{
    union
    {
        uint32_t bits;
        float value;
    } raw{bits};
    return raw.value;
}

__aicore__ inline uint32_t BitMagnitude(float x) { return FloatToBits(x) & FLOAT_MAG_MASK; }

__aicore__ inline bool IsSubnormalFloat(float x)
{
    const uint32_t mag = BitMagnitude(x);
    return mag > 0U && mag < FLOAT_MIN_NORMAL_BITS;
}

__aicore__ inline bool HasPositiveMagnitude(float x)
{
    const uint32_t bits = FloatToBits(x);
    const uint32_t mag = bits & FLOAT_MAG_MASK;
    return (bits & FLOAT_SIGN_MASK) == 0U && mag > 0U && mag <= FLOAT_EXP_MASK;
}

__aicore__ inline uint32_t MaxValueBits(Value a, Value b)
{
    const uint32_t ar = BitMagnitude(a.real);
    const uint32_t ai = BitMagnitude(a.imag);
    const uint32_t br = BitMagnitude(b.real);
    const uint32_t bi = BitMagnitude(b.imag);
    const uint32_t aMax = ar > ai ? ar : ai;
    const uint32_t bMax = br > bi ? br : bi;
    return aMax > bMax ? aMax : bMax;
}

// Lift subnormal operands to normal range via integer bias subtraction to avoid DAZ/FTZ flushing.
__aicore__ inline float ScaleByPow24(float x)
{
    const uint32_t bits = FloatToBits(x);
    const uint32_t mag = bits & FLOAT_MAG_MASK;
    if (mag > 0U && mag < FLOAT_MIN_NORMAL_BITS)
    {
        const uint32_t biasBits = (bits & FLOAT_SIGN_MASK) | FLOAT_SUBNORMAL_BIAS_BITS;
        return BitsToFloat(biasBits | mag) - BitsToFloat(biasBits);
    }
    return x * FLOAT_SCALE_POW24;
}

// Bit-exact IEEE-754 division by 2^24 with round-to-nearest-even so subnormals survive FTZ.
__aicore__ inline float UnscaleByPow24(float x)
{
    const uint32_t bits = FloatToBits(x);
    const uint32_t sign = bits & FLOAT_SIGN_MASK;
    const uint32_t mag = bits & FLOAT_MAG_MASK;
    const uint32_t exp = mag >> 23;
    if (mag == 0U || exp >= 0xffU)
    {
        return x;
    }
    if (exp > 24U)
    {
        return BitsToFloat(sign | (mag - (24U << 23)));
    }
    if (exp == 0U)
    {
        return BitsToFloat(sign);
    }
    const uint32_t sig = (mag & 0x007fffffU) | FLOAT_MIN_NORMAL_BITS;
    const uint32_t shift = 25U - exp;
    uint32_t quot = sig >> shift;
    const uint32_t rem = sig & ((1U << shift) - 1U);
    const uint32_t half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (quot & 1U) != 0U))
    {
        ++quot;
    }
    return BitsToFloat(sign | quot);
}

__aicore__ inline Value ScaleValueByPow24(Value value)
{
    return MakeValue(ScaleByPow24(value.real), ScaleByPow24(value.imag));
}

__aicore__ inline Value UnscaleValueByPow24(Value value)
{
    return MakeValue(UnscaleByPow24(value.real), UnscaleByPow24(value.imag));
}

__aicore__ inline Value UnscaleValueByPow48(Value value)
{
    return UnscaleValueByPow24(UnscaleValueByPow24(value));
}

__aicore__ inline float ScaledProductByPow24(float a, float b)
{
    if (IsSubnormalFloat(a))
    {
        return ScaleByPow24(a) * b;
    }
    return a * ScaleByPow24(b);
}

__aicore__ inline float MultiplyScalarSafe(float a, float b)
{
    if (IsSubnormalFloat(a))
    {
        return UnscaleByPow24(ScaleByPow24(a) * b);
    }
    if (IsSubnormalFloat(b))
    {
        return UnscaleByPow24(a * ScaleByPow24(b));
    }
    const uint32_t aMag = BitMagnitude(a);
    const uint32_t bMag = BitMagnitude(b);
    if (aMag > 0U && bMag > 0U && aMag < FLOAT_EXP_MASK && bMag < FLOAT_EXP_MASK &&
        ((aMag >> 23) + (bMag >> 23)) <= 128U)
    {
        return UnscaleByPow24(ScaleByPow24(a) * b);
    }
    return a * b;
}

__aicore__ inline float DivideScalar(float num, float den)
{
    if (IsSubnormalFloat(den))
    {
        const float scaledDen = ScaleByPow24(den);
        return (scaledDen > 0.0f || scaledDen < 0.0f) ? (ScaleByPow24(num) / scaledDen) : 0.0f;
    }
    if (den == 0.0f)
    {
        return 0.0f;
    }
    if (den > 0.0f || den < 0.0f)
    {
        const uint32_t numMag = BitMagnitude(num);
        const uint32_t denMag = BitMagnitude(den);
        if (numMag > 0U && numMag < FLOAT_EXP_MASK && denMag < FLOAT_EXP_MASK)
        {
            const int numExp = static_cast<int>(numMag >> 23);
            const int denExp = static_cast<int>(denMag >> 23);
            if (numExp == 0 || (numExp - denExp) <= -125)
            {
                return UnscaleByPow24(ScaleByPow24(num) / den);
            }
        }
        return num / den;
    }
    return num + den;
}

__aicore__ inline float Magnitude(Value value)
{
    const uint32_t reBits = BitMagnitude(value.real);
    const uint32_t imBits = BitMagnitude(value.imag);
    const uint32_t maxBits = reBits > imBits ? reBits : imBits;
    if (maxBits > FLOAT_EXP_MASK)
    {
        return value.real + value.imag;
    }
    if (maxBits == 0U || maxBits == FLOAT_EXP_MASK)
    {
        return BitsToFloat(maxBits);
    }
    if (maxBits < FLOAT_TINY_BITS)
    {
        const float sMax = ScaleByPow24(BitsToFloat(maxBits));
        if (!(sMax > 0.0f))
        {
            return 0.0f;
        }
        const float real = ScaleByPow24(value.real) / sMax;
        const float imag = ScaleByPow24(value.imag) / sMax;
        return UnscaleByPow24(sMax * sqrt(real * real + imag * imag));
    }
    const float maximum = BitsToFloat(maxBits);
    if (!(maximum > 0.0f))
    {
        return 0.0f;
    }
    const float real = value.real / maximum;
    const float imag = value.imag / maximum;
    return maximum * sqrt(real * real + imag * imag);
}

__aicore__ inline Value Divide(Value value, float divisor)
{
    return MakeValue(DivideScalar(value.real, divisor), DivideScalar(value.imag, divisor));
}

template <bool complex>
__aicore__ inline int Width()
{
    return complex ? 2 : 1;
}

template <bool complex, class Storage>
__aicore__ inline Value Load(Storage base, int64_t index)
{
    const int64_t offset = index * Width<complex>();
    Value value{base[offset], 0.0f};
    if (complex)
    {
        value.imag = base[offset + 1];
    }
    return value;
}

template <bool complex, class Storage>
__aicore__ inline void Store(Storage base, int64_t index, Value value)
{
    const int64_t offset = index * Width<complex>();
    base[offset] = value.real;
    if (complex)
    {
        base[offset + 1] = value.imag;
    }
}

template <bool complex, class Storage>
__aicore__ inline float ScaledTinyColumnNorm(Storage b, int64_t start, int rows, uint32_t maxBits)
{
    const float scaledScale = ScaleByPow24(BitsToFloat(maxBits));
    if (!(scaledScale > 0.0f))
    {
        return 0.0f;
    }
    float sum = 0.0f;
    for (int row = 0; row < rows; ++row)
    {
        const Value raw = Load<complex>(b, start + row);
        const float sr = ScaleByPow24(raw.real) / scaledScale;
        const float si = ScaleByPow24(raw.imag) / scaledScale;
        sum += sr * sr + si * si;
    }
    return UnscaleByPow24(scaledScale * sqrt(sum));
}
}  // namespace GesvdjDevice

#endif  // ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_SCALAR_H
