# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for Xsytrf Value::DivideBy range scaling and DAZ/FTZ handling."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
KERNEL_INC = ROOT / "src" / "xsytrf" / "kernel"

HOST_DIVIDE_CPP = r"""
#include <cassert>
#include <cmath>
#include <limits>
#include "xsytrf_factor.hpp"

using CFloat = Xsytrf::Value<float, true>;
using RFloat = Xsytrf::Value<float, false>;
using CDouble = Xsytrf::Value<double, true>;
using RDouble = Xsytrf::Value<double, false>;

template <typename T>
static bool IsQuietNan(T x)
{
    using Traits = Xsytrf::ScalarTraits<T>;
    return std::isnan(x) && (Traits::ToBits(x) & (Traits::MIN_NORMAL_BITS >> 1)) != 0;
}

template <typename T>
static void CheckClose(T actual, T expected, T relTol)
{
    assert(std::isfinite(actual));
    if (expected == T(0))
    {
        assert(actual == T(0));
        return;
    }
    assert(std::fabs(actual - expected) <= relTol * std::fabs(expected));
}

static void CheckComplexClose(CFloat actual, float re, float im)
{
    CheckClose(actual.re, re, 1e-5f);
    CheckClose(actual.im, im, 1e-5f);
}

static void CheckComplexCloseD(CDouble actual, double re, double im)
{
    CheckClose(actual.re, re, 1e-13);
    CheckClose(actual.im, im, 1e-13);
}

static void TestHugeTinyAndNonFiniteFloat()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const CFloat r1 = CFloat{0x1p125f, 0.0f}.DivideBy(CFloat{0x1p-147f, 0.0f});
    assert(std::isinf(r1.re) && r1.re > 0.0f && r1.im == 0.0f);
    const CFloat r2 = CFloat{0x1p125f, 0x1p125f}.DivideBy(CFloat{0x1p-147f, 0x1p-147f});
    assert(std::isinf(r2.re) && r2.re > 0.0f && r2.im == 0.0f);
    const CFloat r3 = CFloat{1.0f, 2.0f}.DivideBy(CFloat{inf, inf});
    assert(r3.re == 0.0f && r3.im == 0.0f);
    const CFloat r4 = CFloat{1.0f, 2.0f}.DivideBy(CFloat{inf, -inf});
    assert(r4.re == 0.0f && r4.im == 0.0f);
    const CFloat r5 = CFloat{inf, 0.0f}.DivideBy(CFloat{inf, inf});
    assert(std::isnan(r5.re) && std::isnan(r5.im));
    const CFloat r6 = CFloat{1.0f, 2.0f}.DivideBy(CFloat{nan, 1.0f});
    assert(std::isnan(r6.re) && std::isnan(r6.im));
    const CFloat r7 = CFloat{nan, 0.0f}.DivideBy(CFloat{1.0f, 0.0f});
    assert(std::isnan(r7.re) && std::isnan(r7.im));
    const CFloat r8 = CFloat{inf, 0.0f}.DivideBy(CFloat{2.0f, 0.0f});
    assert(std::isinf(r8.re) && r8.re > 0.0f && r8.im == 0.0f);
    const CFloat r9 = CFloat{-inf, 0.0f}.DivideBy(CFloat{2.0f, 0.0f});
    assert(std::isinf(r9.re) && r9.re < 0.0f && r9.im == 0.0f);
    const CFloat r10 = CFloat{inf, 0.0f}.DivideBy(CFloat{0.0f, 2.0f});
    assert(r10.re == 0.0f && std::isinf(r10.im) && r10.im < 0.0f);
    const CFloat r11 = CFloat{0.0f, inf}.DivideBy(CFloat{0.0f, 2.0f});
    assert(std::isinf(r11.re) && r11.re > 0.0f && r11.im == 0.0f);
    const CFloat r12 = CFloat{inf, 0.0f}.DivideBy(CFloat{1.0f, 1.0f});
    assert(std::isinf(r12.re) && r12.re > 0.0f && std::isinf(r12.im) && r12.im < 0.0f);
    const CFloat r13 = CFloat{inf, 0.0f}.DivideBy(CFloat{0.0f, 0.0f});
    assert(IsQuietNan(r13.re) && IsQuietNan(r13.im));
    const CFloat d1 = CFloat{inf, inf}.DivideBy(CFloat{1.0f, -1.0f});
    assert(IsQuietNan(d1.re) && std::isinf(d1.im) && d1.im > 0.0f);
    const CFloat d2 = CFloat{inf, inf}.DivideBy(CFloat{1.0f, 1.0f});
    assert(std::isinf(d2.re) && d2.re > 0.0f && IsQuietNan(d2.im));
    const CFloat d3 = CFloat{inf, -inf}.DivideBy(CFloat{1.0f, 1.0f});
    assert(IsQuietNan(d3.re) && std::isinf(d3.im) && d3.im < 0.0f);
    const CFloat m1 = CFloat{inf, 5.0f}.DivideBy(CFloat{2.0f, 0.0f});
    assert(std::isinf(m1.re) && m1.re > 0.0f && m1.im == 2.5f);
    const CFloat m2 = CFloat{5.0f, inf}.DivideBy(CFloat{2.0f, 0.0f});
    assert(m2.re == 2.5f && std::isinf(m2.im) && m2.im > 0.0f);
    const CFloat m3 = CFloat{inf, 5.0f}.DivideBy(CFloat{0.0f, 2.0f});
    assert(m3.re == 2.5f && std::isinf(m3.im) && m3.im < 0.0f);
    const CFloat m4 = CFloat{5.0f, inf}.DivideBy(CFloat{0.0f, 2.0f});
    assert(std::isinf(m4.re) && m4.re > 0.0f && m4.im == -2.5f);
}

static void TestHugeTinyAndNonFiniteDouble()
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const CDouble r1 = CDouble{0x1p1021, 0.0}.DivideBy(CDouble{0x1p-1072, 0.0});
    assert(std::isinf(r1.re) && r1.re > 0.0 && r1.im == 0.0);
    const CDouble r2 = CDouble{0x1p1021, 0x1p1021}.DivideBy(CDouble{0x1p-1072, 0x1p-1072});
    assert(std::isinf(r2.re) && r2.re > 0.0 && r2.im == 0.0);
    const CDouble r3 = CDouble{1.0, 2.0}.DivideBy(CDouble{inf, inf});
    assert(r3.re == 0.0 && r3.im == 0.0);
    const CDouble r4 = CDouble{1.0, 2.0}.DivideBy(CDouble{inf, -inf});
    assert(r4.re == 0.0 && r4.im == 0.0);
    const CDouble r5 = CDouble{inf, 0.0}.DivideBy(CDouble{inf, inf});
    assert(std::isnan(r5.re) && std::isnan(r5.im));
    const CDouble r6 = CDouble{1.0, 2.0}.DivideBy(CDouble{nan, 1.0});
    assert(std::isnan(r6.re) && std::isnan(r6.im));
    const CDouble r7 = CDouble{nan, 0.0}.DivideBy(CDouble{1.0, 0.0});
    assert(std::isnan(r7.re) && std::isnan(r7.im));
    const CDouble r8 = CDouble{inf, 0.0}.DivideBy(CDouble{2.0, 0.0});
    assert(std::isinf(r8.re) && r8.re > 0.0 && r8.im == 0.0);
    const CDouble r9 = CDouble{-inf, 0.0}.DivideBy(CDouble{2.0, 0.0});
    assert(std::isinf(r9.re) && r9.re < 0.0 && r9.im == 0.0);
    const CDouble r10 = CDouble{inf, 0.0}.DivideBy(CDouble{0.0, 2.0});
    assert(r10.re == 0.0 && std::isinf(r10.im) && r10.im < 0.0);
    const CDouble r11 = CDouble{0.0, inf}.DivideBy(CDouble{0.0, 2.0});
    assert(std::isinf(r11.re) && r11.re > 0.0 && r11.im == 0.0);
    const CDouble r12 = CDouble{inf, 0.0}.DivideBy(CDouble{1.0, 1.0});
    assert(std::isinf(r12.re) && r12.re > 0.0 && std::isinf(r12.im) && r12.im < 0.0);
    const CDouble r13 = CDouble{inf, 0.0}.DivideBy(CDouble{0.0, 0.0});
    assert(IsQuietNan(r13.re) && IsQuietNan(r13.im));
    const CDouble d1 = CDouble{inf, inf}.DivideBy(CDouble{1.0, -1.0});
    assert(IsQuietNan(d1.re) && std::isinf(d1.im) && d1.im > 0.0);
    const CDouble d2 = CDouble{inf, inf}.DivideBy(CDouble{1.0, 1.0});
    assert(std::isinf(d2.re) && d2.re > 0.0 && IsQuietNan(d2.im));
    const CDouble d3 = CDouble{inf, -inf}.DivideBy(CDouble{1.0, 1.0});
    assert(IsQuietNan(d3.re) && std::isinf(d3.im) && d3.im < 0.0);
    const CDouble m1 = CDouble{inf, 5.0}.DivideBy(CDouble{2.0, 0.0});
    assert(std::isinf(m1.re) && m1.re > 0.0 && m1.im == 2.5);
    const CDouble m2 = CDouble{5.0, inf}.DivideBy(CDouble{2.0, 0.0});
    assert(m2.re == 2.5 && std::isinf(m2.im) && m2.im > 0.0);
    const CDouble m3 = CDouble{inf, 5.0}.DivideBy(CDouble{0.0, 2.0});
    assert(m3.re == 2.5 && std::isinf(m3.im) && m3.im < 0.0);
    const CDouble m4 = CDouble{5.0, inf}.DivideBy(CDouble{0.0, 2.0});
    assert(std::isinf(m4.re) && m4.re > 0.0 && m4.im == -2.5);
}

static void TestScalingBoundariesAndReal()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const RFloat rNan = RFloat{1.0f, 0.0f}.DivideBy(RFloat{nan, 0.0f});
    assert(std::isnan(rNan.re));
    CheckComplexClose(CFloat{0x1p124f, 0.0f}.DivideBy(CFloat{0x1p123f, 0.0f}), 2.0f, 0.0f);
    CheckComplexClose(CFloat{0x1p123f, 0.0f}.DivideBy(CFloat{0x1p124f, 0.0f}), 0.5f, 0.0f);
    CheckComplexClose(CFloat{0x1p-100f, 0.0f}.DivideBy(CFloat{0x1p-101f, 0.0f}), 2.0f, 0.0f);
    CheckComplexClose(CFloat{0x1p-101f, 0.0f}.DivideBy(CFloat{0x1p-100f, 0.0f}), 0.5f, 0.0f);
    CheckComplexClose(CFloat{0x1p-130f, 0x1p-130f}.DivideBy(CFloat{0x1p-130f, 0x1p-130f}), 1.0f, 0.0f);
    CheckComplexClose(CFloat{0x1p-130f, 0.0f}.DivideBy(CFloat{0x1p-120f, 0.0f}), 0x1p-10f, 0.0f);
    CheckComplexClose(CFloat{0x1p-120f, 0.0f}.DivideBy(CFloat{0x1p-130f, 0.0f}), 0x1p10f, 0.0f);
    CheckComplexCloseD(CDouble{0x1p1020, 0.0}.DivideBy(CDouble{0x1p1019, 0.0}), 2.0, 0.0);
    CheckComplexCloseD(CDouble{0x1p1019, 0.0}.DivideBy(CDouble{0x1p1020, 0.0}), 0.5, 0.0);
    CheckComplexCloseD(CDouble{0x1p-960, 0.0}.DivideBy(CDouble{0x1p-961, 0.0}), 2.0, 0.0);
    CheckComplexCloseD(CDouble{0x1p-961, 0.0}.DivideBy(CDouble{0x1p-960, 0.0}), 0.5, 0.0);
    CheckComplexCloseD(CDouble{0x1p-1074, 0x1p-1074}.DivideBy(CDouble{0x1p-1074, 0x1p-1074}), 1.0, 0.0);
    const RFloat sNeg = RFloat{0x1p-130f, 0.0f}.DivideBy(RFloat{-0.0f, 0.0f});
    assert(std::isinf(sNeg.re) && sNeg.re < 0.0f);
    const RFloat sZero = RFloat{-0x1p-130f, 0.0f}.DivideBy(RFloat{inf, 0.0f});
    assert(sZero.re == 0.0f && std::signbit(sZero.re));
    const RFloat zNan = RFloat{0.0f, 0.0f}.DivideBy(RFloat{0.0f, 0.0f});
    assert(IsQuietNan(zNan.re));
    const RFloat zNegInf = RFloat{1.0f, 0.0f}.DivideBy(RFloat{-0.0f, 0.0f});
    assert(std::isinf(zNegInf.re) && zNegInf.re < 0.0f);
    const CFloat czNan = CFloat{1.0f, 0.0f}.DivideBy(CFloat{0.0f, 0.0f});
    assert(IsQuietNan(czNan.re) && IsQuietNan(czNan.im));
    const RDouble dSub = RDouble{0x1p-1074, 0.0}.DivideBy(RDouble{0x1p-1073, 0.0});
    CheckClose(dSub.re, 0.5, 1e-13);
}

static void TestFactorEndToEnd()
{
    float realMat[4] = {0x1p-130f, 0x1p-120f, 0.0f, 0x1p-100f};
    const Xsytrf::Triangle<float, false, float*> rt{realMat, 2, 2, false};
    assert(rt.Factor(static_cast<int64_t*>(nullptr), 0, 1) == 0);
    CheckClose(realMat[1], 1024.0f, 1e-5f);
    CheckClose(realMat[3], 0x1p-100f - 0x1p-110f, 1e-5f);

    float cplxMat[8] = {0x1p-130f, 0.0f, 0x1p-120f, 0.0f, 0.0f, 0.0f, 0x1p-100f, 0.0f};
    const Xsytrf::Triangle<float, true, float*> ct{cplxMat, 2, 2, false};
    assert(ct.Factor(static_cast<int64_t*>(nullptr), 0, 1) == 0);
    CheckClose(cplxMat[2], 1024.0f, 1e-5f);
    assert(cplxMat[3] == 0.0f);

    double cplxDMat[8] = {0x1p-1072, 0.0, 0x1p1021, 0.0, 0.0, 0.0, 1.0, 0.0};
    const Xsytrf::Triangle<double, true, double*> cdt{cplxDMat, 2, 2, false};
    assert(cdt.Factor(static_cast<int64_t*>(nullptr), 0, 1) == 0);
    assert(std::isinf(cplxDMat[2]) && cplxDMat[2] > 0.0 && cplxDMat[3] == 0.0);
}

int main()
{
    TestHugeTinyAndNonFiniteFloat();
    TestHugeTinyAndNonFiniteDouble();
    TestScalingBoundariesAndReal();
    TestFactorEndToEnd();
    return 0;
}
"""

DAZ_FTZ_CPP = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include "xsytrf_factor.hpp"

struct DazFloat
{
    float v;

    static float Flush(float x)
    {
        union
        {
            float f;
            uint32_t u;
        } raw{x};
        const uint32_t mag = raw.u & 0x7fffffffU;
        if (mag > 0U && mag < 0x00800000U)
        {
            raw.u &= 0x80000000U;
        }
        return raw.f;
    }

    constexpr DazFloat() : v(0.0f) {}
    constexpr DazFloat(float x) : v(x) {}
    constexpr DazFloat(double x) : v(static_cast<float>(x)) {}
    constexpr DazFloat(int x) : v(static_cast<float>(x)) {}

    DazFloat operator-() const { return DazFloat(Flush(-Flush(v))); }
    DazFloat operator+(DazFloat rhs) const { return DazFloat(Flush(Flush(v) + Flush(rhs.v))); }
    DazFloat operator-(DazFloat rhs) const { return DazFloat(Flush(Flush(v) - Flush(rhs.v))); }
    DazFloat operator*(DazFloat rhs) const { return DazFloat(Flush(Flush(v) * Flush(rhs.v))); }
    DazFloat operator/(DazFloat rhs) const { return DazFloat(Flush(Flush(v) / Flush(rhs.v))); }
    bool operator<(DazFloat rhs) const { return Flush(v) < Flush(rhs.v); }
    bool operator<=(DazFloat rhs) const { return Flush(v) <= Flush(rhs.v); }
    bool operator>(DazFloat rhs) const { return Flush(v) > Flush(rhs.v); }
    bool operator>=(DazFloat rhs) const { return Flush(v) >= Flush(rhs.v); }
    bool operator==(DazFloat rhs) const { return Flush(v) == Flush(rhs.v); }
    bool operator!=(DazFloat rhs) const { return Flush(v) != Flush(rhs.v); }
};

namespace Xsytrf
{
template <>
struct ScalarTraits<DazFloat>
{
    using Bits = uint32_t;
    static constexpr Bits MAG_MASK = 0x7fffffffU;
    static constexpr Bits SIGN_MASK = 0x80000000U;
    static constexpr Bits MIN_NORMAL_BITS = 0x00800000U;
    static constexpr Bits TINY_BITS = 0x0d800000U;
    static constexpr Bits HUGE_BITS = 0x7d800000U;
    static constexpr Bits EXP_MASK = 0x7f800000U;
    static constexpr Bits SUBNORMAL_BIAS_BITS = 0x0c800000U;
    static constexpr DazFloat MAX_VALUE = FLT_MAX;
    static constexpr DazFloat SCALE_UP = 0x1p24f;
    static constexpr DazFloat UNSCALE_UP = 0x1p-24f;

    static Bits ToBits(DazFloat x) { return ScalarTraits<float>::ToBits(x.v); }
    static DazFloat FromBits(Bits bits) { return DazFloat(ScalarTraits<float>::FromBits(bits)); }
};
}  // namespace Xsytrf

using DRFloat = Xsytrf::Value<DazFloat, false>;
using DCFloat = Xsytrf::Value<DazFloat, true>;

static void CheckCloseF(float actual, float expected, float tol)
{
    assert(std::isfinite(actual));
    if (expected == 0.0f)
    {
        assert(actual == 0.0f);
        return;
    }
    assert(std::fabs(actual - expected) <= tol * std::fabs(expected));
}

static void TestDazDivideCases()
{
    assert((DazFloat(0x1p-130f) / DazFloat(0x1p-10f)).v == 0.0f);
    CheckCloseF(DRFloat{0x1p-149f, 0.0f}.DivideBy(DRFloat{0x1p-149f, 0.0f}).re.v, 1.0f, 1e-5f);
    CheckCloseF(DRFloat{0x1p-10f, 0.0f}.DivideBy(DRFloat{0x1p-130f, 0.0f}).re.v, 0x1p120f, 1e-5f);
    CheckCloseF(DRFloat{0x1p-130f, 0.0f}.DivideBy(DRFloat{0x1p-10f, 0.0f}).re.v, 0x1p-120f, 1e-5f);
    const DCFloat sub = DCFloat{0x1p-149f, 0x1p-149f}.DivideBy(DCFloat{0x1p-149f, 0x1p-149f});
    CheckCloseF(sub.re.v, 1.0f, 1e-5f);
    CheckCloseF(sub.im.v, 0.0f, 1e-5f);
    const DCFloat up = DCFloat{0x1p-10f, 0.0f}.DivideBy(DCFloat{0x1p-130f, 0.0f});
    CheckCloseF(up.re.v, 0x1p120f, 1e-5f);
    const DCFloat down = DCFloat{0x1p-130f, 0.0f}.DivideBy(DCFloat{0x1p-10f, 0.0f});
    CheckCloseF(down.re.v, 0x1p-120f, 1e-5f);
    const DCFloat ov = DCFloat{0x1p125f, 0.0f}.DivideBy(DCFloat{0x1p-126f, 0.0f});
    assert(std::isinf(ov.re.v) && ov.re.v > 0.0f && ov.im.v == 0.0f);
    const DCFloat mix = DCFloat{0x1p-126f, 0.0f}.DivideBy(DCFloat{0x1p-126f, 0x1p-127f});
    CheckCloseF(mix.re.v, 0.8f, 1e-5f);
    CheckCloseF(mix.im.v, -0.4f, 1e-5f);
    const float inf = std::numeric_limits<float>::infinity();
    const DCFloat infSub = DCFloat{inf, 0.0f}.DivideBy(DCFloat{0x1p-130f, 0.0f});
    assert(std::isinf(infSub.re.v) && infSub.re.v > 0.0f && infSub.im.v == 0.0f);
    const DCFloat mixInfSub = DCFloat{inf, 0x1p-130f}.DivideBy(DCFloat{0x1p-130f, 0.0f});
    assert(std::isinf(mixInfSub.re.v) && mixInfSub.re.v > 0.0f);
    CheckCloseF(mixInfSub.im.v, 1.0f, 1e-5f);
    const DCFloat dualInf = DCFloat{inf, inf}.DivideBy(DCFloat{1.0f, -1.0f});
    assert(std::isnan(dualInf.re.v) && (Xsytrf::ScalarTraits<float>::ToBits(dualInf.re.v) & 0x00400000U) != 0U);
    assert(std::isinf(dualInf.im.v) && dualInf.im.v > 0.0f);
    const DCFloat dazZeroDiv = DCFloat{1.0f, 0.0f}.DivideBy(DCFloat{0.0f, 0.0f});
    assert(std::isnan(dazZeroDiv.re.v) && (Xsytrf::ScalarTraits<float>::ToBits(dazZeroDiv.re.v) & 0x00400000U) != 0U);
    assert(std::isnan(dazZeroDiv.im.v) && (Xsytrf::ScalarTraits<float>::ToBits(dazZeroDiv.im.v) & 0x00400000U) != 0U);
}

static void TestDazFactorCases()
{
    DazFloat realMat[4] = {0x1p-130f, 0x1p-120f, 0.0f, 0x1p-100f};
    const Xsytrf::Triangle<DazFloat, false, DazFloat*> rt{realMat, 2, 2, false};
    assert(rt.Factor(static_cast<int64_t*>(nullptr), 0, 1) == 0);
    CheckCloseF(realMat[1].v, 1024.0f, 1e-5f);
    CheckCloseF(realMat[3].v, 0x1p-100f - 0x1p-110f, 1e-5f);

    DazFloat cplxMat[8] = {0x1p-130f, 0.0f, 0x1p-120f, 0.0f, 0.0f, 0.0f, 0x1p-100f, 0.0f};
    const Xsytrf::Triangle<DazFloat, true, DazFloat*> ct{cplxMat, 2, 2, false};
    assert(ct.Factor(static_cast<int64_t*>(nullptr), 0, 1) == 0);
    CheckCloseF(cplxMat[2].v, 1024.0f, 1e-5f);
    assert(cplxMat[3].v == 0.0f);
    CheckCloseF(cplxMat[6].v, 0x1p-100f - 0x1p-110f, 1e-5f);
}

int main()
{
    TestDazDivideCases();
    TestDazFactorCases();
    return 0;
}
"""


UNIT_INF_COMPONENT_CPP = r"""
#include <limits>
#include "xsytrf_factor.hpp"

template <typename T>
static bool CheckUnitInfComponent()
{
    using Limits = std::numeric_limits<T>;
    using Traits = Xsytrf::ScalarTraits<T>;
    using Value = Xsytrf::Value<T, true>;
    const T inf = Limits::infinity();
    const T nan = Limits::quiet_NaN();
    // Exercise the optimized function with runtime values, including both signs of zero.
    struct Case
    {
        T input;
        T expected;
    };
    const Case cases[] = {
        {inf, T(1)}, {-inf, T(-1)}, {T(0), T(0)}, {-T(0), T(0)}, {nan, T(0)}, {-nan, T(0)},
        {Limits::max(), T(0)}, {Limits::lowest(), T(0)}, {Limits::min(), T(0)}, {-Limits::min(), T(0)},
        {Limits::denorm_min(), T(0)}, {-Limits::denorm_min(), T(0)}
    };
    for (const auto& item : cases)
    {
        const volatile T input = item.input;
        const T actual = Value::UnitInfComponent(input);
        if (Traits::ToBits(actual) != Traits::ToBits(item.expected))
        {
            return false;
        }
    }
    return true;
}

int main()
{
    return CheckUnitInfComponent<float>() && CheckUnitInfComponent<double>() ? 0 : 1;
}
"""


def _compile_and_run(tmp_path, name, source, opt_flag):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler required")
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(source, encoding="utf-8")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            opt_flag,
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{KERNEL_INC}",
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("opt_flag", ["-O0", "-O2"])
def test_xsytrf_divide_by_host(tmp_path, opt_flag):
    _compile_and_run(tmp_path, "check_xsytrf_div", HOST_DIVIDE_CPP, opt_flag)


@pytest.mark.parametrize("opt_flag", ["-O0", "-O2"])
def test_xsytrf_divide_by_daz_ftz(tmp_path, opt_flag):
    _compile_and_run(tmp_path, "check_xsytrf_daz", DAZ_FTZ_CPP, opt_flag)


@pytest.mark.parametrize("opt_flag", ["-O0", "-O2"])
def test_xsytrf_unit_inf_component(tmp_path, opt_flag):
    _compile_and_run(
        tmp_path, "check_xsytrf_unit_inf", UNIT_INF_COMPONENT_CPP, opt_flag
    )
