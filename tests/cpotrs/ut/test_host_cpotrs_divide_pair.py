# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cholesky DividePair overflow, Inf, and full DAZ/FTZ guards."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
UPDATE_H = ROOT / "src/utils/cholesky/cholesky_update.h"


def _extract_block(text, signature):
    start = text.index(signature)
    brace_open = text.index("{", start)
    depth = 0
    for idx in range(brace_open, len(text)):
        ch = text[idx]
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return text[start:idx + 1]
    raise AssertionError(f"unterminated block for {signature}")


def _build_ftz_comp_source(comp):
    return (
        comp.replace("__simt_callee__ ", "")
        .replace("DividePairComponent(", "DividePairComponentFtz(")
        .replace("fabsf(", "DazFabs(")
        .replace("hi / diagonal", "(DazFloat(hi) / DazFloat(diagonal)).val")
        .replace(
            "(fmaf(-q, diagonal, hi) + lo) / diagonal",
            "((DazFma(-DazFloat(q), DazFloat(diagonal), DazFloat(hi)) + DazFloat(lo))"
            " / DazFloat(diagonal)).val",
        )
        .replace("PairSum(", "PairSumFtz(")
        .replace("ScaleByPow48(", "ScaleByPow48Ftz(")
        .replace("pair.high *= SUBNORMAL_UNSCALE;",
                 "pair.high = (DazFloat(pair.high) * DazFloat(SUBNORMAL_UNSCALE)).val;")
        .replace("pair.low *= SUBNORMAL_UNSCALE;",
                 "pair.low = (DazFloat(pair.low) * DazFloat(SUBNORMAL_UNSCALE)).val;")
    )


def _build_ftz_source(pair_sum, scale48, comp, div_pair):
    ftz_sum = (
        pair_sum.replace("__simt_callee__ ", "")
        .replace("PairSum(", "PairSumFtz(")
        .replace("float high = a + b, part = high - a;",
                 "DazFloat high = DazFloat(a) + DazFloat(b), part = high - DazFloat(a);")
        .replace("return {high, (a - (high - part)) + (b - part)};",
                 "return {high.val, ((DazFloat(a) - (high - part)) + (DazFloat(b) - part)).val};")
    )
    ftz_scale = (
        scale48.replace("__simt_callee__ ", "")
        .replace("ScaleByPow48(", "ScaleByPow48Ftz(")
        .replace("return raw.value - bias.value;",
                 "return (DazFloat(raw.value) - DazFloat(bias.value)).val;")
        .replace("return x * 0x1p48f;", "return (DazFloat(x) * DazFloat(0x1p48f)).val;")
    )
    ftz_comp = _build_ftz_comp_source(comp)
    ftz_div = re.sub(r"\bScaleByPow48\(", "ScaleByPow48Ftz(", div_pair.replace("__simt_callee__ ", ""))
    ftz_div = (
        ftz_div.replace("DividePair(", "DividePairFtz(")
        .replace("DividePairComponent(", "DividePairComponentFtz(")
    )
    return "\n\n".join((ftz_sum, ftz_scale, ftz_comp, ftz_div))


def _build_host_source():
    text = UPDATE_H.read_text(encoding="utf-8")
    pair_struct = _extract_block(text, "struct FloatPair") + ";"
    pair_sum = _extract_block(text, "__simt_callee__ inline FloatPair PairSum(")
    is_sub = _extract_block(text, "__simt_callee__ inline bool IsSubnormalFloat(")
    scale48 = _extract_block(text, "__simt_callee__ inline float ScaleByPow48(")
    comp = _extract_block(text, "__simt_callee__ inline float DividePairComponent(")
    div_pair = _extract_block(text, "__simt_callee__ inline aclsolverFloatComplex DividePair(")
    base = "\n\n".join(
        p.replace("__simt_callee__ ", "")
        for p in (pair_struct, pair_sum, is_sub, scale48, comp, div_pair)
    )
    return base + "\n\n" + _build_ftz_source(pair_sum, scale48, comp, div_pair)


def _compile_and_run(source, optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(source, encoding="utf-8")
    binary = tmp_path / "cpotrs_divide_pair_test"

    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr


DRIVER_HEAD = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

struct aclsolverFloatComplex {
    float real;
    float imag;
};

namespace {
inline float DazFlush(float v) {
    if (std::isfinite(v) && v != 0.0f && std::fabs(v) < 0x1p-126f) {
        return std::copysign(0.0f, v);
    }
    return v;
}

struct DazFloat {
    float val;
    explicit DazFloat(float v) : val(DazFlush(v)) {}
    DazFloat operator-() const { return DazFloat(-val); }
    DazFloat operator+(const DazFloat& rhs) const { return DazFloat(val + rhs.val); }
    DazFloat operator-(const DazFloat& rhs) const { return DazFloat(val - rhs.val); }
    DazFloat operator*(const DazFloat& rhs) const { return DazFloat(val * rhs.val); }
    DazFloat operator/(const DazFloat& rhs) const { return DazFloat(val / rhs.val); }
};

inline DazFloat DazFma(const DazFloat& a, const DazFloat& b, const DazFloat& c) {
    return DazFloat(std::fma(a.val, b.val, c.val));
}

inline float DazFabs(float x) {
    return std::fabs(DazFlush(x));
}
"""

DRIVER_TAIL = r"""
}  // namespace

static bool ScalarMatches(float got, float expVal) {
    if (std::isnan(expVal)) return std::isnan(got);
    if (std::isinf(expVal)) return std::isinf(got) && std::signbit(got) == std::signbit(expVal);
    return got == expVal;
}

static int CheckFinite(aclsolverFloatComplex hi, aclsolverFloatComplex lo, float d, const char* name) {
    aclsolverFloatComplex outLow = lo;
    aclsolverFloatComplex ftzLow = lo;
    const aclsolverFloatComplex got = DividePair(hi, outLow, d);
    const aclsolverFloatComplex ftz = DividePairFtz(hi, ftzLow, d);
    const double expR = (static_cast<double>(hi.real) + lo.real) / d;
    const double expI = (static_cast<double>(hi.imag) + lo.imag) / d;
    const double gotR = static_cast<double>(got.real) + outLow.real;
    const double gotI = static_cast<double>(got.imag) + outLow.imag;
    const double ftzR = static_cast<double>(ftz.real) + ftzLow.real;
    const double ftzI = static_cast<double>(ftz.imag) + ftzLow.imag;
    const double tolR = 1e-12 * std::fabs(expR) + 0x1p-149;
    const double tolI = 1e-12 * std::fabs(expI) + 0x1p-149;
    if (!std::isfinite(got.real) || !std::isfinite(got.imag) ||
        !std::isfinite(ftz.real) || !std::isfinite(ftz.imag) ||
        std::fabs(gotR - expR) > tolR || std::fabs(gotI - expI) > tolI ||
        std::fabs(ftzR - expR) > tolR || std::fabs(ftzI - expI) > tolI) {
        std::printf("FAIL %s: got=(%a,%a)+(%a,%a) ftz=(%a,%a)+(%a,%a) exp=(%a,%a)\n",
                    name, got.real, got.imag, outLow.real, outLow.imag,
                    ftz.real, ftz.imag, ftzLow.real, ftzLow.imag, expR, expI);
        return 1;
    }
    return 0;
}

static int CheckExact(aclsolverFloatComplex hi, aclsolverFloatComplex lo, float d,
                      aclsolverFloatComplex expHi, aclsolverFloatComplex expLo, const char* name) {
    aclsolverFloatComplex outLow = lo;
    aclsolverFloatComplex ftzLow = lo;
    const aclsolverFloatComplex got = DividePair(hi, outLow, d);
    const aclsolverFloatComplex ftz = DividePairFtz(hi, ftzLow, d);
    if (!ScalarMatches(got.real, expHi.real) || !ScalarMatches(got.imag, expHi.imag) ||
        !ScalarMatches(outLow.real, expLo.real) || !ScalarMatches(outLow.imag, expLo.imag) ||
        !ScalarMatches(ftz.real, expHi.real) || !ScalarMatches(ftz.imag, expHi.imag) ||
        !ScalarMatches(ftzLow.real, expLo.real) || !ScalarMatches(ftzLow.imag, expLo.imag)) {
        std::printf("FAIL %s: got=(%a,%a) lo=(%a,%a) ftz=(%a,%a) ftzLo=(%a,%a)\n",
                    name, got.real, got.imag, outLow.real, outLow.imag,
                    ftz.real, ftz.imag, ftzLow.real, ftzLow.imag);
        return 1;
    }
    return 0;
}

int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float maxF = std::numeric_limits<float>::max();
    int failures = 0;
    failures += CheckFinite({1.0f, -3.0f}, {0x1p-25f, -0x1p-25f}, 3.0f, "compensated");
    failures += CheckFinite({0x1p-130f, -0x1p-130f}, {0.0f, 0.0f}, 0x1p-130f, "sub_div_sub");
    failures += CheckFinite({0x1p-130f, -0x1p-130f}, {0.0f, 0.0f}, -0x1p-130f, "sub_div_neg_sub");
    failures += CheckFinite({0x1p-149f, 0.0f}, {0.0f, 0.0f}, 0x1p-149f, "min_sub_div_sub");
    failures += CheckFinite({0x1p-148f, 0x1p-149f}, {0.0f, 0.0f}, 3.0f * 0x1p-149f, "sub_div_nonpow2_sub");
    failures += CheckFinite({0x1p-130f, -0x1p-131f}, {0.0f, 0.0f}, 0x1p-10f, "sub_div_small_norm");
    failures += CheckFinite({0.0f, 0.0f}, {0x1p-130f, -0x1p-131f}, 0x1p-10f, "zero_hi_sub_lo");
    failures += CheckFinite({0x1p-120f, 0.0f}, {0.0f, 0.0f}, 0x1p-130f, "norm_div_sub");
    failures += CheckFinite({0x1p-126f, -0x1p-126f}, {0x1p-127f, -0x1p-127f}, 1.0f, "norm_hi_sub_lo_unit");
    failures += CheckFinite({0x1p-126f, 0x1p-125f}, {0x1p-149f, 0x1p-148f}, 0.75f, "norm_hi_minsub_lo_nonpow2");
    failures += CheckFinite({0x1p-80f, -0x1p-80f}, {0x1p-127f, 0x1p-127f}, 0x1p-10f, "norm_hi_sub_lo_scaled_out");
    failures += CheckFinite({0x1p100f, -0x1p100f}, {0x1p-130f, -0x1p-130f}, 0x1p-20f, "huge_hi_sub_lo_no_ovf");

    aclsolverFloatComplex subOutLow{0.0f, 0.0f};
    aclsolverFloatComplex subFtzLow{0.0f, 0.0f};
    const aclsolverFloatComplex subOut = DividePair({0x1p-130f, 0x1p-131f}, subOutLow, 2.0f);
    const aclsolverFloatComplex subFtz = DividePairFtz({0x1p-130f, 0x1p-131f}, subFtzLow, 2.0f);
    if (std::fabs(subOut.real - 0x1p-131f) > 0x1p-149f || std::fabs(subOut.imag - 0x1p-132f) > 0x1p-149f ||
        subFtz.real != 0.0f || subFtz.imag != 0.0f) {
        std::printf("FAIL sub_out: out=(%a,%a) ftz=(%a,%a)\n", subOut.real, subOut.imag, subFtz.real, subFtz.imag);
        ++failures;
    }

    failures += CheckExact({0x1p110f, -0x1p110f}, {0.0f, 0.0f}, 0x1p-130f, {inf, -inf}, {0.0f, 0.0f}, "huge_over_sub");
    failures += CheckExact({1.0e30f, -1.0e30f}, {0.0f, 0.0f}, 1.0e-10f, {inf, -inf}, {0.0f, 0.0f}, "quot_overflow");
    failures += CheckExact({maxF, -maxF}, {0x1p105f, -0x1p105f}, 1.0f, {inf, -inf}, {0.0f, 0.0f}, "pairsum_overflow");
    failures += CheckExact({1.0f, -2.0f}, {0.0f, 0.0f}, inf, {0.0f, 0.0f}, {0.0f, 0.0f}, "finite_over_inf");
    failures += CheckExact({inf, 1.0f}, {0.0f, 0.0f}, inf, {qnan, 0.0f}, {qnan, 0.0f}, "inf_over_inf");
    failures += CheckExact({1.0f, 2.0f}, {0.0f, 0.0f}, 0.0f, {qnan, qnan}, {qnan, qnan}, "pos_zero_diag");
    failures += CheckExact({1.0f, 2.0f}, {0.0f, 0.0f}, -0.0f, {qnan, qnan}, {qnan, qnan}, "neg_zero_diag");
    failures += CheckExact({qnan, 1.0f}, {0.0f, 0.0f}, 2.0f, {qnan, 0.5f}, {qnan, 0.0f}, "nan_hi");
    failures += CheckExact({1.0f, qnan}, {qnan, 0.0f}, 2.0f, {qnan, qnan}, {qnan, qnan}, "nan_lo");
    failures += CheckExact({1.0f, 2.0f}, {0.0f, 0.0f}, qnan, {qnan, qnan}, {qnan, qnan}, "nan_diag");
    return failures == 0 ? 0 : 1;
}
"""


def test_divide_pair_has_subnormal_and_overflow_guards():
    text = UPDATE_H.read_text(encoding="utf-8")
    assert "IsSubnormalFloat(" in text
    assert "ScaleByPow48(" in text
    assert "SAFE_SCALE_HI_BOUND" in text
    assert "MAX_FINITE" in text
    assert "DividePairComponent(" in text


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cpotrs_divide_pair(optimization, tmp_path):
    _compile_and_run(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, optimization, tmp_path)
