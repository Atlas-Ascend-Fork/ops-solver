# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for sgels SafeTrsmDivide signed-zero and full DAZ/FTZ handling."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
TRSM_HPP = ROOT / "src/sgels/kernel/trsm_mix.hpp"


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


def _build_ftz_source(scale24, safe_div):
    ftz_scale = (
        scale24.replace("ScaleByPow24(", "ScaleByPow24Ftz(")
        .replace(
            "return raw.value - bias.value;",
            "return (DazFloat(raw.value) - DazFloat(bias.value)).val;",
        )
        .replace("return x * 0x1p24f;", "return (DazFloat(x) * DazFloat(0x1p24f)).val;")
    )
    ftz_div = (
        safe_div.replace("SafeTrsmDivide(", "SafeTrsmDivideFtz(")
        .replace("ScaleByPow24(", "ScaleByPow24Ftz(")
        .replace("normRhs * signedInf", "(DazFloat(normRhs) * DazFloat(signedInf)).val")
        .replace(
            "ScaleByPow24Ftz(rhs) / ScaleByPow24Ftz(diagR)",
            "(DazFloat(ScaleByPow24Ftz(rhs)) / DazFloat(ScaleByPow24Ftz(diagR))).val",
        )
        .replace(
            "(ScaleByPow24Ftz(rhs) / diagR) * SUBNORMAL_UNSCALE",
            "((DazFloat(ScaleByPow24Ftz(rhs)) / DazFloat(diagR)) * DazFloat(SUBNORMAL_UNSCALE)).val",
        )
        .replace("return rhs / diagR;", "return (DazFloat(rhs) / DazFloat(diagR)).val;")
    )
    return ftz_scale + "\n\n" + ftz_div


def _build_host_source():
    text = TRSM_HPP.read_text(encoding="utf-8")
    is_sub = _extract_block(text, "__aicore__ inline bool IsSubnormalFloat(").replace("__aicore__ ", "")
    scale24 = _extract_block(text, "__aicore__ inline float ScaleByPow24(").replace("__aicore__ ", "")
    safe_div = _extract_block(text, "__aicore__ inline float SafeTrsmDivide(").replace("__aicore__ ", "")
    return "\n\n".join((is_sub, scale24, safe_div, _build_ftz_source(scale24, safe_div)))


def _compile_and_run(source, optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(source, encoding="utf-8")
    binary = tmp_path / "sgels_trsm_div_test"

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
    DazFloat operator-(const DazFloat& rhs) const { return DazFloat(val - rhs.val); }
    DazFloat operator*(const DazFloat& rhs) const { return DazFloat(val * rhs.val); }
    DazFloat operator/(const DazFloat& rhs) const { return DazFloat(val / rhs.val); }
};
"""

DRIVER_TAIL = r"""
}  // namespace

static bool ScalarMatches(float got, float exp) {
    if (std::isnan(exp)) return std::isnan(got);
    if (std::isinf(exp)) return std::isinf(got) && std::signbit(got) == std::signbit(exp);
    if (exp == 0.0f) return got == 0.0f && std::signbit(got) == std::signbit(exp);
    return std::fabs(got - exp) <= 1e-6f * std::fabs(exp) + 0x1p-149f;
}

static int CheckExact(float rhs, float diagR, const char* name) {
    const float got = SafeTrsmDivide(rhs, diagR);
    const float ftz = SafeTrsmDivideFtz(rhs, diagR);
    const float exp = rhs / diagR;
    if (!ScalarMatches(got, exp) || !ScalarMatches(ftz, exp)) {
        std::printf("FAIL %s: got=%a ftz=%a exp=%a\n", name, got, ftz, exp);
        return 1;
    }
    return 0;
}

int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    int failures = 0;
    failures += CheckExact(1.0f, 0.0f, "pos_div_pos_zero");
    failures += CheckExact(-1.0f, 0.0f, "neg_div_pos_zero");
    failures += CheckExact(0.0f, 0.0f, "zero_div_pos_zero");
    failures += CheckExact(1.0f, -0.0f, "pos_div_neg_zero");
    failures += CheckExact(-1.0f, -0.0f, "neg_div_neg_zero");
    failures += CheckExact(0.0f, -0.0f, "zero_div_neg_zero");
    failures += CheckExact(0x1p-130f, 0.0f, "sub_div_pos_zero");
    failures += CheckExact(0x1p-130f, -0.0f, "sub_div_neg_zero");
    failures += CheckExact(-0x1p-130f, -0.0f, "neg_sub_div_neg_zero");
    failures += CheckExact(0x1p-130f, 0x1p-130f, "sub_div_sub");
    failures += CheckExact(0x1p-149f, 0x1p-149f, "min_sub_div_sub");
    failures += CheckExact(0x0.fffffep-126f, -0x0.fffffep-126f, "max_sub_div_neg_max_sub");
    failures += CheckExact(0x1p-120f, -0x1p-130f, "norm_div_neg_sub");
    failures += CheckExact(0.0f, -0x1p-130f, "zero_div_neg_sub");
    failures += CheckExact(1.0e35f, 0x1p-130f, "huge_div_sub");
    failures += CheckExact(0x1p-130f, 0x1p-10f, "sub_div_small_norm");
    failures += CheckExact(6.0f, -2.0f, "norm_div_norm");
    failures += CheckExact(inf, -0.0f, "pos_inf_div_neg_zero");
    failures += CheckExact(-inf, -0.0f, "neg_inf_div_neg_zero");
    failures += CheckExact(0x1p-130f, inf, "sub_div_pos_inf");
    failures += CheckExact(0x1p-130f, -inf, "sub_div_neg_inf");
    failures += CheckExact(qnan, 2.0f, "nan_num");
    failures += CheckExact(2.0f, qnan, "nan_den");
    failures += CheckExact(qnan, -0.0f, "nan_div_neg_zero");

    const float subOut = SafeTrsmDivide(0x1p-130f, 2.0f);
    const float subFtz = SafeTrsmDivideFtz(0x1p-130f, 2.0f);
    if (!ScalarMatches(subOut, 0x1p-131f) || !ScalarMatches(subFtz, 0.0f)) {
        std::printf("FAIL sub_out: out=%a ftz=%a\n", subOut, subFtz);
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_trsm_solve_one_col_calls_safe_divide():
    text = TRSM_HPP.read_text(encoding="utf-8")
    fn = _extract_block(text, "__aicore__ inline void TrsmSolveOneCol(")
    assert "SafeTrsmDivide(rhs, diagR)" in fn
    assert "copysignf(" not in _extract_block(text, "__aicore__ inline float SafeTrsmDivide(")


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_sgels_trsm_divide(optimization, tmp_path):
    _compile_and_run(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, optimization, tmp_path)
