# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for Jacobi SVD device-side subnormal scaling and DAZ/FTZ safety."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
KERNEL_INC = ROOT / "src" / "sgesvdj" / "arch35"

MOCK_KERNEL_OPERATOR_H = r"""
#pragma once
#include <cmath>
#ifndef __aicore__
#define __aicore__
#endif
#ifndef __gm__
#define __gm__
#endif
#ifndef __ubuf__
#define __ubuf__
#endif
#ifndef __simt_callee__
#define __simt_callee__
#endif
#ifndef __simt_vf__
#define __simt_vf__
#endif
#ifndef LAUNCH_BOUND
#define LAUNCH_BOUND(n)
#endif
using std::sqrt;
"""

MOCK_ASC_SIMT_H = r"""
#pragma once
#include <math.h>
struct ThreadIdxStub {
    int x;
};
static inline ThreadIdxStub threadIdx{0};
static inline ThreadIdxStub blockDim{512};
inline float asc_shfl_down(float v, int) { return v; }
inline float asc_shfl(float v, int) { return v; }
inline void asc_syncthreads() {}
"""

HOST_DEVICE_CPP = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#include "gesvdj_device.h"

using GesvdjDevice::Value;

static void CheckClose(float actual, float expected, float relTol)
{
    assert(std::isfinite(actual));
    if (expected == 0.0f)
    {
        assert(actual == 0.0f);
        return;
    }
    assert(std::fabs(actual - expected) <= relTol * std::fabs(expected));
}

static void TestMagnitudeAndDivide()
{
    volatile float a = 0x1.8p-127f;
    volatile float b = 0x1.8p-127f;
    const float expectedNorm = 1.5f * std::sqrt(0.5f) * 0x1p-126f;
    CheckClose(GesvdjDevice::Magnitude(Value{a, b}), expectedNorm, 1e-5f);
    volatile float c = 0x1p-127f;
    volatile float d = 0x1p-126f;
    CheckClose(GesvdjDevice::Magnitude(Value{c, d}), std::sqrt(1.25f) * 0x1p-126f, 1e-5f);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    assert(std::isinf(GesvdjDevice::Magnitude(Value{inf, 1.0f})));
    assert(std::isnan(GesvdjDevice::Magnitude(Value{nan, 1.0f})));
    assert(GesvdjDevice::Magnitude(Value{0.0f, 0.0f}) == 0.0f);

    volatile float invSqrt2 = 1.0f / std::sqrt(2.0f);
    const Value unit = GesvdjDevice::Divide(Value{a, -b}, expectedNorm);
    CheckClose(unit.real, invSqrt2, 1e-5f);
    CheckClose(unit.imag, -invSqrt2, 1e-5f);
    volatile float minSub = 0x1p-149f;
    CheckClose(GesvdjDevice::Divide(Value{minSub, 0.0f}, minSub).real, 1.0f, 1e-5f);
    volatile float p10 = 0x1p-10f;
    volatile float p130 = 0x1p-130f;
    CheckClose(GesvdjDevice::Divide(Value{p10, 0.0f}, p130).real, 0x1p120f, 1e-5f);
    const Value zero = GesvdjDevice::Divide(Value{1.0f, 2.0f}, 0.0f);
    assert(zero.real == 0.0f && zero.imag == 0.0f);
    const Value qnan = GesvdjDevice::Divide(Value{1.0f, 2.0f}, nan);
    assert(std::isnan(qnan.real) && std::isnan(qnan.imag));
    assert(GesvdjDevice::FloatToBits(GesvdjDevice::UnscaleByPow24(0x1.8p-103f)) ==
           GesvdjDevice::FloatToBits(0x1.8p-127f));
    assert(GesvdjDevice::FloatToBits(GesvdjDevice::UnscaleByPow24(-0x1p-125f)) ==
           GesvdjDevice::FloatToBits(-0x1p-149f));
    assert(GesvdjDevice::FloatToBits(GesvdjDevice::UnscaleByPow24(0x1.fffffep-103f)) ==
           GesvdjDevice::FloatToBits(0x1p-126f));
    assert(GesvdjDevice::UnscaleByPow24(0x1p-126f) == 0.0f);
    const Value unscaled48 = GesvdjDevice::UnscaleValueByPow48(Value{0x1.8p-79f, -0x1p-101f});
    assert(GesvdjDevice::FloatToBits(unscaled48.real) == GesvdjDevice::FloatToBits(0x1.8p-127f));
    assert(GesvdjDevice::FloatToBits(unscaled48.imag) == GesvdjDevice::FloatToBits(-0x1p-149f));
    volatile float tinyA = 0x1p-75f;
    volatile float tinyB = 0x1.2p-75f;
    assert(GesvdjDevice::FloatToBits(GesvdjDevice::MultiplyScalarSafe(tinyA, tinyB)) ==
           GesvdjDevice::FloatToBits(0x1p-149f));
    CheckClose(GesvdjDevice::ScaledProductByPow24(0.6f, -0x1.8p-127f), -0.6f * 0x1.8p-103f, 1e-6f);
}

static void TestColumnNormSubnormal()
{
    volatile float s = 0x1.8p-127f;
    const float expectedNorm = 1.5f * std::sqrt(0.5f) * 0x1p-126f;
    float realCol[2] = {s, s};
    CheckClose(GesvdjDevice::ColumnNorm<false>(realCol, 2, 0), expectedNorm, 1e-5f);
    float cplxCol[4] = {s, 0.0f, 0.0f, s};
    CheckClose(GesvdjDevice::ColumnNorm<true>(cplxCol, 2, 0), expectedNorm, 1e-5f);
    volatile float e = 0x1p-128f;
    float sixteen[16];
    for (int i = 0; i < 16; ++i)
    {
        sixteen[i] = e;
    }
    CheckClose(GesvdjDevice::ColumnNorm<false>(sixteen, 16, 0), 0x1p-126f, 1e-5f);
}

static void TestRotatePairComplexPhase()
{
    volatile float c0a = 0x1.cp-63f;
    volatile float c0b = -0x1p-63f;
    volatile float c1 = 0x1p-63f;
    float b[16] = {1.0f, 0.0f, 0.0f, 0.0f, c0a, 0.0f, c0b, 0.0f,
                   0.0f, 0.0f, 1.0f, 0.0f, c1,  c1,   c1,  c1};
    float right[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const float n0 = GesvdjDevice::ColumnNorm<true>(b, 4, 0);
    const float n1 = GesvdjDevice::ColumnNorm<true>(b, 4, 1);
    const Value dot = GesvdjDevice::NormalizedDot<true>(b, 4, 0, 1, n0, n1);
    CheckClose(GesvdjDevice::ScaleByPow24(dot.real), 0x1.8p-103f, 1e-5f);
    CheckClose(GesvdjDevice::ScaleByPow24(dot.imag), 0x1.8p-103f, 1e-5f);
    GesvdjDevice::RotatePair<true>(b, right, 4, 2, 0, 1, true);
    const float invSqrt2 = 1.0f / std::sqrt(2.0f);
    CheckClose(right[0], invSqrt2, 1e-5f);
    CheckClose(right[1], 0.0f, 1e-5f);
    CheckClose(right[2], 0.5f, 1e-5f);
    CheckClose(right[3], -0.5f, 1e-5f);
    CheckClose(right[4], -invSqrt2, 1e-5f);
    CheckClose(right[5], 0.0f, 1e-5f);
    CheckClose(right[6], 0.5f, 1e-5f);
    CheckClose(right[7], -0.5f, 1e-5f);
    CheckClose(b[0], invSqrt2, 1e-5f);
    CheckClose(b[2], 0.5f, 1e-5f);
    CheckClose(b[3], -0.5f, 1e-5f);
    CheckClose(b[8], -invSqrt2, 1e-5f);
    CheckClose(b[10], 0.5f, 1e-5f);
    CheckClose(b[11], -0.5f, 1e-5f);
}

static void TestSweepAndWriteLeftOrthogonal()
{
    volatile float s = 0x1.8p-127f;
    const float expected = 1.5f * std::sqrt(0.5f) * 0x1p-126f;
    float bReal[4] = {s, s, s, -s};
    float rightReal[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    float sReal[2] = {0.0f, 0.0f};
    float uReal[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int sweeps = 0;
    GesvdjDevice::SweepColumns<false>(bReal, rightReal, sReal, 2, 2, true, 1e-6f, 10, sweeps);
    GesvdjDevice::SortColumns<false>(bReal, rightReal, sReal, 2, 2, true);
    GesvdjDevice::WriteLeft<false>(bReal, sReal, uReal, 2, 2, 2, 2);
    CheckClose(sReal[0], expected, 1e-5f);
    CheckClose(sReal[1], expected, 1e-5f);
    CheckClose(std::fabs(uReal[0]), 1.0f / std::sqrt(2.0f), 1e-5f);
    CheckClose(std::fabs(uReal[1]), 1.0f / std::sqrt(2.0f), 1e-5f);

    float bCplx[8] = {s, 0.0f, s, 0.0f, s, 0.0f, -s, 0.0f};
    float rightCplx[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    float sCplx[2] = {0.0f, 0.0f};
    float uCplx[8] = {};
    sweeps = 0;
    GesvdjDevice::SweepColumns<true>(bCplx, rightCplx, sCplx, 2, 2, true, 1e-6f, 10, sweeps);
    GesvdjDevice::SortColumns<true>(bCplx, rightCplx, sCplx, 2, 2, true);
    GesvdjDevice::WriteLeft<true>(bCplx, sCplx, uCplx, 2, 2, 2, 2);
    CheckClose(sCplx[0], expected, 1e-5f);
    CheckClose(sCplx[1], expected, 1e-5f);
    CheckClose(std::fabs(uCplx[0]), 1.0f / std::sqrt(2.0f), 1e-5f);
}

static void TestSweepAndWriteLeftRankOne()
{
    volatile float s = 0x1.8p-127f;
    float b[4] = {s, s, s, s};
    float right[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    float sv[2] = {0.0f, 0.0f};
    float u[4] = {};
    int sweeps = 0;
    GesvdjDevice::SweepColumns<false>(b, right, sv, 2, 2, true, 1e-6f, 10, sweeps);
    GesvdjDevice::SortColumns<false>(b, right, sv, 2, 2, true);
    GesvdjDevice::WriteLeft<false>(b, sv, u, 2, 2, 2, 2);
    CheckClose(sv[0], 1.5f * 0x1p-126f, 1e-5f);
    assert(sv[1] <= 1e-5f * sv[0]);
    CheckClose(std::fabs(u[0]), 1.0f / std::sqrt(2.0f), 1e-5f);
    CheckClose(std::fabs(u[1]), 1.0f / std::sqrt(2.0f), 1e-5f);
    CheckClose(GesvdjDevice::ColumnNorm<false>(u, 2, 1), 1.0f, 1e-5f);
    CheckClose(GesvdjDevice::ColumnNorm<false>(right, 2, 0), 1.0f, 1e-5f);
}

static void TestSweepSubnormalGoldenRatio()
{
    volatile float s = 0x1.8p-127f;
    float b[4] = {s, s, s, 0.0f};
    float right[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    float sv[2] = {0.0f, 0.0f};
    float u[4] = {};
    int sweeps = 0;
    GesvdjDevice::SweepColumns<false>(b, right, sv, 2, 2, true, 1e-6f, 10, sweeps);
    GesvdjDevice::SortColumns<false>(b, right, sv, 2, 2, true);
    GesvdjDevice::WriteLeft<false>(b, sv, u, 2, 2, 2, 2);
    const float phi = 0.5f * (1.0f + std::sqrt(5.0f));
    const float invPhi = 0.5f * (std::sqrt(5.0f) - 1.0f);
    CheckClose(sv[0], phi * 0.75f * 0x1p-126f, 1e-5f);
    CheckClose(GesvdjDevice::ScaleByPow24(sv[1]), invPhi * 0x1.8p-103f, 1e-5f);
    const float uNorm = std::sqrt(1.0f + phi * phi);
    CheckClose(std::fabs(u[0]), phi / uNorm, 1e-5f);
    CheckClose(std::fabs(u[1]), 1.0f / uNorm, 1e-5f);
    CheckClose(GesvdjDevice::ColumnNorm<false>(u, 2, 1), 1.0f, 1e-5f);
}

static void TestDivideNormalToSubnormal()
{
    volatile float p10 = 0x1p-10f;
    volatile float p120 = 0x1p120f;
    const float q1 = GesvdjDevice::DivideScalar(p10, p120);
    assert(GesvdjDevice::FloatToBits(q1) == GesvdjDevice::FloatToBits(0x1p-130f));
    volatile float n2 = 0x1.2p-75f;
    volatile float d2 = 0x1p75f;
    const float q2 = GesvdjDevice::DivideScalar(n2, d2);
    assert(GesvdjDevice::FloatToBits(q2) == GesvdjDevice::FloatToBits(0x1p-149f));
}

static void TestRotatePairSubnormalRhoLimitingProjection()
{
    volatile float big = 0x1p127f;
    volatile float c0a = 0x1.cp64f;
    volatile float c0b = -0x1p64f;
    volatile float c1 = 1.5f * 0x1p-63f;
    float b[8] = {big, 0.0f, c0a, c0b, 0.0f, 1.5f, c1, c1};
    float right[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    GesvdjDevice::RotatePair<false>(b, right, 4, 2, 0, 1, false);
    CheckClose(b[4], -1.125f * 0x1p-126f, 1e-5f);
}

static void TestRotatePairSubnormalSmallNormLimitingProjection()
{
    volatile float s = 0x1.8p-127f;
    float bReal[4] = {0.6f, 0.8f, s, 0.0f};
    float rightReal[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    assert(GesvdjDevice::IsSubnormalFloat(GesvdjDevice::ColumnNorm<false>(bReal, 2, 1)));
    GesvdjDevice::RotatePair<false>(bReal, rightReal, 2, 2, 0, 1, false);
    assert(GesvdjDevice::IsSubnormalFloat(bReal[2]));
    assert(GesvdjDevice::IsSubnormalFloat(bReal[3]));
    const float sScaled = 0x1.8p-103f;
    CheckClose(GesvdjDevice::ScaleByPow24(bReal[2]), 0.64f * sScaled, 1e-5f);
    CheckClose(GesvdjDevice::ScaleByPow24(bReal[3]), -0.48f * sScaled, 1e-5f);
    const float orthoReal =
        bReal[0] * GesvdjDevice::ScaleByPow24(bReal[2]) + bReal[1] * GesvdjDevice::ScaleByPow24(bReal[3]);
    assert(std::fabs(orthoReal) <= 1e-5f * sScaled);

    float bCplx[8] = {s, 0.0f, 0.0f, 0.0f, 0.0f, 0.6f, 0.8f, 0.0f};
    float rightCplx[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    assert(GesvdjDevice::IsSubnormalFloat(GesvdjDevice::ColumnNorm<true>(bCplx, 2, 0)));
    GesvdjDevice::RotatePair<true>(bCplx, rightCplx, 2, 2, 0, 1, false);
    assert(GesvdjDevice::IsSubnormalFloat(bCplx[0]));
    assert(GesvdjDevice::IsSubnormalFloat(bCplx[3]));
    CheckClose(GesvdjDevice::ScaleByPow24(bCplx[0]), 0.64f * sScaled, 1e-5f);
    CheckClose(GesvdjDevice::ScaleByPow24(bCplx[3]), 0.48f * sScaled, 1e-5f);

    volatile float big = 0x1p127f;
    volatile float c0a = 0x1.cp64f;
    volatile float c0b = -0x1p64f;
    volatile float c1 = 0.5f * 0x1p-63f;
    float bSubCoeff[8] = {big, 0.0f, c0a, c0b, 0.0f, 0.5f, c1, c1};
    GesvdjDevice::RotatePair<false>(bSubCoeff, rightReal, 4, 2, 0, 1, false);
    assert(GesvdjDevice::IsSubnormalFloat(bSubCoeff[4]));
    CheckClose(GesvdjDevice::ScaleByPow24(bSubCoeff[4]), -0x1.8p-104f, 1e-5f);

    volatile float u0a = 0x1.cp-63f;
    volatile float u0b = -0x1p-63f;
    volatile float u1 = 0x1p-63f;
    float bSubRho[8] = {1.0f, 0.0f, u0a, u0b, 0.0f, 1.0f, u1, u1};
    float rightRho[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    GesvdjDevice::RotatePair<false>(bSubRho, rightRho, 4, 2, 0, 1, true);
    const float invSqrt2 = 1.0f / std::sqrt(2.0f);
    CheckClose(rightRho[0], invSqrt2, 1e-5f);
    CheckClose(rightRho[1], invSqrt2, 1e-5f);
    CheckClose(rightRho[2], -invSqrt2, 1e-5f);
    CheckClose(rightRho[3], invSqrt2, 1e-5f);
}

static void RunSubnormalSuite()
{
    TestMagnitudeAndDivide();
    TestDivideNormalToSubnormal();
    TestColumnNormSubnormal();
    TestRotatePairComplexPhase();
    TestRotatePairSubnormalRhoLimitingProjection();
    TestRotatePairSubnormalSmallNormLimitingProjection();
    TestSweepAndWriteLeftOrthogonal();
    TestSweepAndWriteLeftRankOne();
    TestSweepSubnormalGoldenRatio();
}

int main()
{
    RunSubnormalSuite();
    volatile float p130 = 0x1p-130f;
    volatile float p10 = 0x1p-10f;
    CheckClose(GesvdjDevice::Divide(Value{p130, 0.0f}, p10).real, 0x1p-120f, 1e-5f);
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned int saved = _mm_getcsr();
    _mm_setcsr(saved | 0x8040U);
    volatile float flushed = p130 / p10;
    assert(flushed == 0.0f);
    volatile float p120 = 0x1p120f;
    volatile float flushedNormDiv = p10 / p120;
    assert(flushedNormDiv == 0.0f);
    RunSubnormalSuite();
    _mm_setcsr(saved);
#endif
    return 0;
}
"""

PORTABLE_DAZ_CPP = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include "gesvdj_device.h"

static float FlushSubnormal(float x)
{
    const uint32_t bits = GesvdjDevice::FloatToBits(x);
    const uint32_t mag = bits & GesvdjDevice::FLOAT_MAG_MASK;
    if (mag > 0U && mag < GesvdjDevice::FLOAT_MIN_NORMAL_BITS)
    {
        return GesvdjDevice::BitsToFloat(bits & GesvdjDevice::FLOAT_SIGN_MASK);
    }
    return x;
}

static float DazDiv(float a, float b) { return FlushSubnormal(FlushSubnormal(a) / FlushSubnormal(b)); }

static void CheckClose(float actual, float expected, float tol)
{
    assert(std::isfinite(actual));
    assert(std::fabs(actual - expected) <= tol * std::fabs(expected));
}

int main()
{
    volatile float p130 = 0x1p-130f;
    volatile float p10 = 0x1p-10f;
    assert(DazDiv(p130, p10) == 0.0f);
    volatile float sub = 0x1.8p-127f;
    const float scaled = GesvdjDevice::ScaleByPow24(sub);
    CheckClose(scaled, 0x1.8p-103f, 1e-6f);
    const float negScaled = GesvdjDevice::ScaleByPow24(-sub);
    CheckClose(negScaled, -0x1.8p-103f, 1e-6f);
    CheckClose(DazDiv(scaled, GesvdjDevice::ScaleByPow24(0x1p-127f)), 1.5f, 1e-6f);
    CheckClose(GesvdjDevice::DivideScalar(p10, p130), 0x1p120f, 1e-5f);
    CheckClose(GesvdjDevice::Magnitude(GesvdjDevice::Value{sub, sub}), 1.5f * std::sqrt(0.5f) * 0x1p-126f, 1e-5f);
    float col[2] = {sub, sub};
    CheckClose(GesvdjDevice::ColumnNorm<false>(col, 2, 0), 1.5f * std::sqrt(0.5f) * 0x1p-126f, 1e-5f);
    return 0;
}
"""


def _compile_and_run(tmp_path, name, source, opt_flag):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler required")
    (tmp_path / "kernel_operator.h").write_text(MOCK_KERNEL_OPERATOR_H, encoding="utf-8")
    (tmp_path / "simt_api").mkdir(exist_ok=True)
    (tmp_path / "simt_api" / "asc_simt.h").write_text(MOCK_ASC_SIMT_H, encoding="utf-8")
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
            f"-I{tmp_path}",
            f"-I{KERNEL_INC}",
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("opt_flag", ["-O0", "-O2"])
def test_gesvdj_device_host(tmp_path, opt_flag):
    _compile_and_run(tmp_path, "check_gesvdj_dev", HOST_DEVICE_CPP, opt_flag)


@pytest.mark.parametrize("opt_flag", ["-O0", "-O2"])
def test_gesvdj_daz_ftz_portable(tmp_path, opt_flag):
    _compile_and_run(tmp_path, "check_gesvdj_daz", PORTABLE_DAZ_CPP, opt_flag)
