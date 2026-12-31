# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile verbatim ComputeReflectorScalars from cheevj_householder_common.inc and check scaling."""

import shutil
import subprocess
from pathlib import Path

import pytest

from common.cpp_source import CASES_RUNNER_TAIL, compile_driver

ROOT = Path(__file__).resolve().parents[3]
INC = ROOT / "src/cheevj/arch22/kernel/cheevj_householder_common.inc"

DRIVER = (
    r"""
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <vector>

#ifndef __aicore__
#define __aicore__
#endif

namespace AscendC {
template <typename T>
struct LocalTensor {
    T* data = nullptr;
};
}  // namespace AscendC

float CheevjHouseholderSqrt(float value, const AscendC::LocalTensor<float>&) {
    return value > 0.0f ? std::sqrt(value) : 0.0f;
}

#define CHEEVJ_HOUSEHOLDER_COMMON_SECTION 13
#include "src/cheevj/arch22/kernel/cheevj_householder_common.inc"
#undef CHEEVJ_HOUSEHOLDER_COMMON_SECTION

namespace {
struct ReflectorCase {
    float alphaReal;
    float alphaImag;
    float tailNorm2;
    const char* name;
};

int CheckCase(const ReflectorCase& tc) {
    float dummy = 0.0f;
    AscendC::LocalTensor<float> result{&dummy};

    float beta = -1.0f, tauR = -1.0f, tauI = -1.0f, scaleReal = -1.0f, scaleImag = -1.0f, preScale = -1.0f;
    ComputeReflectorScalars(tc.alphaReal, tc.alphaImag, tc.tailNorm2, result,
                            beta, tauR, tauI, scaleReal, scaleImag, &preScale);

    if (std::isnan(tc.alphaReal) || std::isnan(tc.alphaImag) || std::isnan(tc.tailNorm2)) {
        if (!std::isnan(beta) || !std::isnan(tauR) || !std::isnan(tauI) ||
            !std::isnan(scaleReal) || !std::isnan(scaleImag)) {
            std::printf("FAIL nan %s: beta=%g tau=(%g,%g) scale=(%g,%g)\n",
                        tc.name, beta, tauR, tauI, scaleReal, scaleImag);
            return 1;
        }
        return 0;
    }
    if (std::isinf(tc.tailNorm2) && tc.tailNorm2 > 0.0f &&
        std::isfinite(tc.alphaReal) && std::isfinite(tc.alphaImag)) {
        const bool betaOk = std::isinf(beta) && ((tc.alphaReal >= 0.0f) ? (beta < 0.0f) : (beta > 0.0f));
        if (!betaOk || tauR != 1.0f || tauI != 0.0f || scaleReal != 0.0f || scaleImag != 0.0f) {
            std::printf("FAIL inf-tail %s: beta=%g tau=(%g,%g) scale=(%g,%g)\n",
                        tc.name, beta, tauR, tauI, scaleReal, scaleImag);
            return 1;
        }
        return 0;
    }

    const long double aR = static_cast<long double>(tc.alphaReal);
    const long double aI = static_cast<long double>(tc.alphaImag);
    const long double norm = std::hypot(std::hypot(aR, aI), std::sqrt(static_cast<long double>(tc.tailNorm2)));
    if (norm == 0.0L) {
        if (!std::isfinite(beta) || !std::isfinite(tauR) || !std::isfinite(tauI) ||
            !std::isfinite(scaleReal) || !std::isfinite(scaleImag) ||
            beta != 0.0f || tauR != 0.0f || tauI != 0.0f || scaleReal != 0.0f || scaleImag != 0.0f) {
            std::printf("FAIL zero %s: beta=%g tau=(%g,%g) scale=(%g,%g)\n",
                        tc.name, beta, tauR, tauI, scaleReal, scaleImag);
            return 1;
        }
        return 0;
    }

    const long double expBeta = tc.alphaReal >= 0.0f ? -norm : norm;
    const long double expTauR = (expBeta - aR) / expBeta;
    const long double expTauI = -aI / expBeta;
    const long double dR = aR - expBeta;
    const long double dI = aI;
    const long double dNorm = dR * dR + dI * dI;
    const long double expScaleR = dR / dNorm;
    const long double expScaleI = dI / dNorm;

    const long double effScaleR = static_cast<long double>(scaleReal) * static_cast<long double>(preScale);
    const long double effScaleI = static_cast<long double>(scaleImag) * static_cast<long double>(preScale);
    const long double scaleMag = std::hypot(expScaleR, expScaleI);
    const long double scaleErr = std::hypot(effScaleR - expScaleR, effScaleI - expScaleI);
    const long double tauErr = std::hypot(static_cast<long double>(tauR) - expTauR,
                                          static_cast<long double>(tauI) - expTauI);
    const bool expectFiniteBeta = std::isfinite(static_cast<float>(expBeta));
    if ((expectFiniteBeta && !std::isfinite(beta)) || !std::isfinite(tauR) || !std::isfinite(tauI) ||
        !std::isfinite(scaleReal) || !std::isfinite(scaleImag) ||
        tauErr > 1e-5L || scaleErr > 1e-5L * std::max(scaleMag, 1e-30L) + 1e-36L) {
        std::printf("FAIL %s: expScale=(%Lg,%Lg) gotScale=(%g,%g) expTau=(%Lg,%Lg) gotTau=(%g,%g)\n",
                    tc.name, expScaleR, expScaleI, scaleReal, scaleImag, expTauR, expTauI, tauR, tauI);
        return 1;
    }
    return 0;
}
}  // namespace

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const ReflectorCase cases[] = {
        {0.0f, 0.0f, 0.0f, "zero_subcolumn"},
        {3.0f, 4.0f, 11.0f, "normal_complex"},
        {-2.5f, 1.5f, 0.25f, "negative_alpha_real"},
        {1.35e19f, 0.0f, 0.0f, "large_alpha_denom_sq_overflow"},
        {2.0e19f, 0.0f, 0.0f, "alpha_norm2_overflow_to_inf"},
        {2.5e38f, 2.5e38f, 0.0f, "near_flt_max_norm_overflow"},
        {1.0e19f, 1.0e19f, 1.0e38f, "large_complex_alpha_and_tail"},
        {-1.8e19f, 0.0f, 0.0f, "large_negative_alpha_overflow"},
        {1.0e-23f, 0.0f, 0.0f, "tiny_alpha_norm2_underflow_to_zero"},
        {1.0e-23f, 0.0f, 1.0e-44f, "tiny_subnormal_alphaNorm2_underflow"},
        {0.0f, 1.0e-22f, 1.0e-44f, "tiny_imag_denom_underflow"},
        {1.0e-20f, -1.0e-20f, 0.0f, "tiny_balanced_denom_underflow"},
        {1.0e-40f, 0.0f, 0.0f, "subnormal_real_alpha_prescale"},
        {1.0e-40f, 2.0e-40f, 0.0f, "subnormal_complex_alpha_prescale"},
        {3.0f, -4.0f, inf, "inf_tail_norm2_limit"},
        {-2.0f, 1.0f, inf, "inf_tail_norm2_negative_alpha"},
        {1.0f, 0.0f, qnan, "nan_tail_propagates"},
        {qnan, 0.0f, 1.0f, "nan_alpha_propagates"},
    };
"""
    + CASES_RUNNER_TAIL
)


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_compute_reflector_scalars_range(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert INC.is_file(), f"missing target header: {INC}"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "cheevj_hh_scalars_test"

    compiled = compile_driver(compiler, driver, binary, optimization, (ROOT,))
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr


def test_cheevj_scale_reflector_applies_subnormal_prescale():
    source = INC.read_text(encoding="utf-8")
    assert "maxComp < 0x1p-125f" in source
    assert "if (preScale != 1.0f)" in source
    assert (
        "AscendC::Muls(vectorReal, vectorReal, preScale, CHEEVJ_HH_VARIANT_N);"
        in source
    )
