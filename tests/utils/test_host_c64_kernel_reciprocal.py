# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for c64 scaled complex reciprocal, pivot norm, and sync guards."""

from pathlib import Path
import shutil
import subprocess

import pytest

from common.cpp_source import compile_driver, extract_block

ROOT = Path(__file__).resolve().parents[2]
RECIP_HPP = ROOT / "src/utils/kernel/c64/complex_reciprocal.hpp"
GETF2_HPP = ROOT / "src/utils/kernel/c64/getf2.hpp"
TRSM_UPPER_HPP = ROOT / "src/utils/kernel/c64/trsm_upper_custom.hpp"

DRIVER_TEMPLATE = r"""
#include <cmath>
#include <cstdio>
#include <limits>

namespace {
__PRESCALE_FN__

__PIVOT_FN__

__RECIP_FN__

bool check_rel(float got, long double exp_val, long double tol) {
    if (!std::isfinite(got)) {
        return false;
    }
    long double diff = std::fabs(static_cast<long double>(got) - exp_val);
    long double scale = std::fabs(exp_val);
    if (scale < 1.0L) {
        scale = 1.0L;
    }
    return diff <= tol * scale;
}
}  // namespace

int main() {
    struct Case {
        float dr;
        float di;
        float vr;
        float vi;
        const char *name;
    };
    const float fmax = std::numeric_limits<float>::max();
    const float dmin = std::numeric_limits<float>::denorm_min();
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    const Case finite_cases[] = {
        {3.0f, 4.0f, 1.0f, -2.0f, "normal"},
        {1.0e25f, 0.0f, 1.0e25f, 2.0e25f, "large_real_sq_overflow"},
        {0.0f, -2.0e25f, 0.0f, -4.0e25f, "large_imag_sq_overflow"},
        {3.0e25f, 4.0e25f, 5.0e25f, 0.0f, "large_complex_sq_overflow"},
        {fmax, 0.0f, fmax, 0.0f, "flt_max_real"},
        {fmax, -fmax, 0.5f * fmax, 0.5f * fmax, "flt_max_complex"},
        {1.0e-25f, 0.0f, 2.0e-25f, 0.0f, "small_real_sq_underflow"},
        {0.0f, 2.0e-25f, 0.0f, 4.0e-25f, "small_imag_sq_underflow"},
        {-3.0e-25f, 4.0e-25f, 5.0e-25f, -5.0e-25f, "small_complex_sq_underflow"},
        {1.0e-40f, 0.0f, 1.0e-40f, 0.0f, "subnormal_real_with_zero_imag"},
        {0.0f, -1.0e-40f, 0.0f, 2.0e-40f, "subnormal_imag_with_zero_real"},
        {dmin, dmin, dmin, 0.0f, "denorm_min_complex"},
    };

    int failures = 0;
    for (const auto &tc : finite_cases) {
        long double r = tc.dr;
        long double i = tc.di;
        long double denom = r * r + i * i;
        long double exp_re = r / denom;
        long double exp_im_pos = i / denom;
        long double exp_qr = (static_cast<long double>(tc.vr) * r + static_cast<long double>(tc.vi) * i) / denom;
        long double exp_qi = (static_cast<long double>(tc.vi) * r - static_cast<long double>(tc.vr) * i) / denom;

        float gr = 0.0f, gi = 0.0f, gscale = 1.0f;
        ComputeC64ScaledReciprocal(tc.dr, tc.di, gr, gi, gscale, true, false);
        float sv_r = tc.vr * gscale;
        float sv_i = tc.vi * gscale;
        float q_getf2_r = sv_r * gr + sv_i * gi;
        float q_getf2_i = sv_i * gr - sv_r * gi;
        if (!check_rel(q_getf2_r, exp_qr, 1e-5L) || !check_rel(q_getf2_i, exp_qi, 1e-5L)) {
            std::printf("FAIL getf2 quotient %s: got=(%g,%g) exp=(%Lg,%Lg) scale=%g\n",
                        tc.name, q_getf2_r, q_getf2_i, exp_qr, exp_qi, gscale);
            ++failures;
        }
        if (!check_rel(gr, exp_re / gscale, 1e-5L) || !check_rel(gi, exp_im_pos / gscale, 1e-5L)) {
            std::printf("FAIL getf2 inv %s: got=(%g,%g) scale=%g\n", tc.name, gr, gi, gscale);
            ++failures;
        }

        float tr = 0.0f, ti = 0.0f, tscale = 1.0f;
        ComputeC64ScaledReciprocal(tc.dr, tc.di, tr, ti, tscale, false, true);
        float tv_r = tc.vr * tscale;
        float tv_i = tc.vi * tscale;
        float q_trsm_r = tv_r * tr - tv_i * ti;
        float q_trsm_i = tv_i * tr + tv_r * ti;
        if (!check_rel(q_trsm_r, exp_qr, 1e-5L) || !check_rel(q_trsm_i, exp_qi, 1e-5L)) {
            std::printf("FAIL trsm quotient %s: got=(%g,%g) exp=(%Lg,%Lg) scale=%g\n",
                        tc.name, q_trsm_r, q_trsm_i, exp_qr, exp_qi, tscale);
            ++failures;
        }
        if (!check_rel(tr, exp_re / tscale, 1e-5L) || !check_rel(ti, -exp_im_pos / tscale, 1e-5L)) {
            std::printf("FAIL trsm inv %s: got=(%g,%g) scale=%g\n", tc.name, tr, ti, tscale);
            ++failures;
        }
    }

    float r = 1.0f, i = 1.0f, s = 0.0f;
    ComputeC64ScaledReciprocal(0.0f, 0.0f, r, i, s, true, false);
    if (r != 0.0f || i != 0.0f || s != 1.0f) {
        std::printf("FAIL getf2 zero\n");
        ++failures;
    }
    ComputeC64ScaledReciprocal(0.0f, 0.0f, r, i, s, false, true);
    if (!std::isnan(r) || !std::isnan(i) || s != 1.0f) {
        std::printf("FAIL trsm zero\n");
        ++failures;
    }
    ComputeC64ScaledReciprocal(qnan, 1.0f, r, i, s, true, false);
    if (!std::isnan(r) || !std::isnan(i)) {
        std::printf("FAIL getf2 nan\n");
        ++failures;
    }
    ComputeC64ScaledReciprocal(inf, 1.0f, r, i, s, true, false);
    if (r != 0.0f || i != 0.0f) {
        std::printf("FAIL getf2 single_inf\n");
        ++failures;
    }
    ComputeC64ScaledReciprocal(inf, -inf, r, i, s, false, true);
    if (!std::isnan(r) || !std::isnan(i)) {
        std::printf("FAIL trsm both_inf\n");
        ++failures;
    }
    // True monotonic modulus pivot comparison via ComputeC64PivotNormScale:
    // z1=(1,1) has |z1|=1.414 > |z2|=1.3 even though max(|re|,|im|) of z2 is larger.
    {
        float pre = 1.0f;
        float inv = 1.0f;
        ComputeC64PivotNormScale(1.3f, pre, inv);
        const float n0 = ((1.0f * pre) * inv) * ((1.0f * pre) * inv) +
                         ((1.0f * pre) * inv) * ((1.0f * pre) * inv);
        const float n1 = ((1.3f * pre) * inv) * ((1.3f * pre) * inv);
        if (!(n0 > n1)) {
            std::printf("FAIL pivot_monotonicity: n0=%g n1=%g\n", n0, n1);
            ++failures;
        }
    }
    // Extreme scale pivot norm: 3e38, 1e-40, and FLT_TRUE_MIN stay finite and in [1, 2]
    {
        const float extremes[3] = {3.0e38f, 1.0e-40f, std::numeric_limits<float>::denorm_min()};
        for (float ext : extremes) {
            float pre = 1.0f;
            float inv = 1.0f;
            ComputeC64PivotNormScale(ext, pre, inv);
            const float sr = (ext * pre) * inv;
            const float normSq = sr * sr + sr * sr;
            if (!std::isfinite(normSq) || std::fabs(normSq - 2.0f) > 1e-4f) {
                std::printf("FAIL pivot_extreme ext=%g normSq=%g\n", ext, normSq);
                ++failures;
            }
        }
    }
    if (failures != 0) {
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
"""


@pytest.mark.parametrize("opt_flag", ["-O0", "-O2"])
def test_c64_kernel_scaled_reciprocals_host(tmp_path, opt_flag):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ not available")
    recip_text = RECIP_HPP.read_text(encoding="utf-8")
    prescale_fn = extract_block(
        recip_text, "template <typename T>\n__aicore__ inline T SelectC64PreScale("
    ).replace("__aicore__ ", "")
    recip_fn = extract_block(
        recip_text,
        "template <typename T>\n__aicore__ inline void ComputeC64ScaledReciprocal(",
    ).replace("__aicore__ ", "")
    pivot_fn = extract_block(
        recip_text,
        "template <typename T>\n__aicore__ inline void ComputeC64PivotNormScale(",
    ).replace("__aicore__ ", "")
    src = (
        DRIVER_TEMPLATE.replace("__PRESCALE_FN__", prescale_fn)
        .replace("__PIVOT_FN__", pivot_fn)
        .replace("__RECIP_FN__", recip_fn)
    )
    driver = tmp_path / "c64_recip_driver.cpp"
    driver.write_text(src, encoding="utf-8")
    binary = tmp_path / f"c64_recip_driver_{opt_flag.lstrip('-')}"
    build = compile_driver(compiler, driver, binary, opt_flag)
    assert build.returncode == 0, f"compile failed ({opt_flag}):\n{build.stderr}"
    res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, (
        f"driver failed ({opt_flag}):\nstdout={res.stdout}\nstderr={res.stderr}"
    )


def test_c64_kernel_uses_scaled_reciprocal_pivot_norm_and_pipe_barrier():
    getf2_text = GETF2_HPP.read_text(encoding="utf-8")
    trsm_text = TRSM_UPPER_HPP.read_text(encoding="utf-8")

    assert "realScalar * realScalar + imagScalar * imagScalar" not in getf2_text
    assert "realScalar * realScalar + imagScalar * imagScalar" not in trsm_text
    assert "MulAddDst(" not in getf2_text
    assert "ComputeC64ScaledReciprocal(" in getf2_text
    assert "ComputeC64ScaledReciprocal(" in trsm_text
    assert getf2_text.count("if (rowScale != T(1))") == 2
    assert "if (rowScale != T(1))" in trsm_text

    divide_block = extract_block(
        getf2_text, "__aicore__ inline void Divide(int offset, int k,"
    )
    assert (
        "Muls(workLocal, srcLocalReal[offset], T(1), blockM - k - 1);\n"
        "        PipeBarrier<PIPE_V>();\n"
        "        Muls(srcLocalReal[offset], srcLocalReal[offset], realInvScalar"
        in divide_block
    )
    choose_block = extract_block(
        getf2_text, "__aicore__ inline int choosePivot(int k, LocalTensor<T>& colLocalReal,"
    )
    assert "ComputeC64PivotNormScale(" in choose_block
    assert "HardEvent::V_S" in choose_block
    assert "HardEvent::S_V" in choose_block
    assert "PipeBarrier<PIPE_ALL>()" not in choose_block
