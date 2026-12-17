# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for HouseholderQR_VEC2 scaled column norm (#1530)."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
VEC2 = ROOT / "src/cgeqrf/kernel/householder_vec2.hpp"


def _extract_block(text, signature):
    start = text.index(signature)
    brace_open = text.index("{", start)
    depth = 0
    for idx in range(brace_open, len(text)):
        ch = text[idx]
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            end = idx + 1
            return text[start:end]
    raise AssertionError(f"unterminated block for {signature}")


def _extract_scalars_helper():
    text = VEC2.read_text(encoding="utf-8")
    begin = text.index("struct Vec2HouseholderScalars")
    helper = _extract_block(
        text, "__aicore__ inline Vec2HouseholderScalars MakeVec2HouseholderScalars("
    )
    end = begin + text[begin:].index("};") + 2
    return (text[begin:end] + "\n\n" + helper).replace("__aicore__ ", "")


DRIVER_HEAD = """
#include <cmath>
#include <cstdio>
#include <limits>

namespace {
"""

DRIVER_TAIL = r"""
}  // namespace

int nearly_equal(float got, double expect, double rel_tol) {
    return std::fabs(static_cast<double>(got) - expect) <= rel_tol * std::fabs(expect);
}

int main() {
    int failures = 0;
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // Case 1: normal column, invScale == 1 must reproduce the raw formulas.
    {
        const Vec2HouseholderScalars sc = MakeVec2HouseholderScalars(5.0f, 1.0f, 2.0f, 1.0f);
        const double norm_x = std::sqrt(5.0L);
        const double alpha = 1.0L < 0.0L ? -norm_x : norm_x;
        const double v0 = 1.0L + alpha;
        const double sum = v0 * v0 + 4.0L;
        if (!nearly_equal(sc.alpha, alpha, 1e-6) || !nearly_equal(sc.v0, v0, 1e-6) ||
            !nearly_equal(sc.tau0, v0 / alpha, 1e-6) || !nearly_equal(sc.tau1, 2.0L / alpha, 1e-6) ||
            !nearly_equal(sc.coefReal, v0 / sum, 1e-6) || !nearly_equal(sc.coefImag, 2.0L / sum, 1e-6)) {
            std::printf("FAIL normal_parity: alpha=%g v0=%g tau0=%g tau1=%g coefR=%g coefI=%g\n", sc.alpha, sc.v0,
                        sc.tau0, sc.tau1, sc.coefReal, sc.coefImag);
            ++failures;
        }
    }

    // Case 2: trigger column (|v| ~ 2e19) must stay finite and match the long-double reference.
    {
        const float scale = 2.0e19f;
        const float inv_scale = 1.0f / scale;
        const float norm_2_scaled = 2.5f;
        const float x0 = 1.5e19f;
        const float x1 = -1.2e19f;
        const Vec2HouseholderScalars sc = MakeVec2HouseholderScalars(norm_2_scaled, x0, x1, inv_scale);
        if (!std::isfinite(sc.alpha) || !std::isfinite(sc.v0) || !std::isfinite(sc.tau0) ||
            !std::isfinite(sc.tau1) || !std::isfinite(sc.coefReal) || !std::isfinite(sc.coefImag)) {
            std::printf("FAIL trigger_finite: alpha=%g v0=%g tau0=%g tau1=%g coefR=%g coefI=%g\n", sc.alpha, sc.v0,
                        sc.tau0, sc.tau1, sc.coefReal, sc.coefImag);
            ++failures;
        }
        const long double scale_ld = static_cast<long double>(scale);
        const long double norm_x_ld = std::sqrt(2.5L) * scale_ld;
        const long double alpha_ld = x0 < 0.0L ? -norm_x_ld : norm_x_ld;
        const long double v0_ld = static_cast<long double>(x0) + alpha_ld;
        const long double sum_ld = v0_ld * v0_ld + static_cast<long double>(x1) * static_cast<long double>(x1);
        if (!nearly_equal(sc.alpha, alpha_ld, 1e-5) || !nearly_equal(sc.v0, v0_ld, 1e-5) ||
            !nearly_equal(sc.tau0, v0_ld / alpha_ld, 1e-5) ||
            !nearly_equal(sc.tau1, static_cast<long double>(x1) / alpha_ld, 1e-5) ||
            !nearly_equal(sc.coefReal, v0_ld / sum_ld, 1e-5) ||
            !nearly_equal(sc.coefImag, static_cast<long double>(x1) / sum_ld, 1e-5)) {
            std::printf("FAIL trigger_reference: alpha=%g v0=%g tau0=%g tau1=%g coefR=%g coefI=%g\n", sc.alpha, sc.v0,
                        sc.tau0, sc.tau1, sc.coefReal, sc.coefImag);
            ++failures;
        }
        // The unscaled raw formulas would overflow here: sum = v0^2 + x1^2 > FLT_MAX.
        const long double raw_sum = v0_ld * v0_ld + static_cast<long double>(x1) * static_cast<long double>(x1);
        if (raw_sum <= static_cast<long double>(std::numeric_limits<float>::max())) {
            std::printf("FAIL trigger_setup: expected raw sum overflow, got %Lg\n", raw_sum);
            ++failures;
        }
    }

    // Case 3: NaN norm must propagate NaN everywhere.
    {
        const Vec2HouseholderScalars sc = MakeVec2HouseholderScalars(qnan, 1.0f, 2.0f, 1.0f);
        if (!std::isnan(sc.alpha) || !std::isnan(sc.v0) || !std::isnan(sc.tau0) || !std::isnan(sc.tau1) ||
            !std::isnan(sc.coefReal) || !std::isnan(sc.coefImag)) {
            std::printf("FAIL nan_propagation\n");
            ++failures;
        }
    }

    // Case 4: infinite norm keeps the raw-path semantics (alpha=Inf, tau0/coefReal=NaN,
    // tau1/coefImag collapse to signed zero).
    {
        const Vec2HouseholderScalars sc = MakeVec2HouseholderScalars(inf, -1.0f, 2.0f, 1.0f);
        if (!std::isinf(sc.alpha) || !std::isnan(sc.tau0) || !std::isnan(sc.coefReal) || sc.tau1 != 0.0f ||
            sc.coefImag != 0.0f) {
            std::printf("FAIL inf_norm: alpha=%g tau0=%g tau1=%g coefR=%g coefI=%g\n", sc.alpha, sc.tau0, sc.tau1,
                        sc.coefReal, sc.coefImag);
            ++failures;
        }
    }

    // Case 5: negative-x0 column with zero imaginary head matches the raw formulas exactly
    // (alpha and x0 share the sign, so v0 = x0 + alpha never degenerates to zero).
    {
        const Vec2HouseholderScalars sc = MakeVec2HouseholderScalars(4.0f, -2.0f, 0.0f, 1.0f);
        if (sc.alpha != -2.0f || sc.v0 != -4.0f || sc.tau0 != 2.0f || sc.tau1 != 0.0f || sc.coefReal != -0.25f ||
            sc.coefImag != 0.0f) {
            std::printf("FAIL negative_parity: alpha=%g v0=%g tau0=%g tau1=%g coefR=%g coefI=%g\n", sc.alpha, sc.v0,
                        sc.tau0, sc.tau1, sc.coefReal, sc.coefImag);
            ++failures;
        }
    }

    // Case 6: degenerate invScale short-circuits to the zeroed scalars (divide-by-zero guard).
    {
        const Vec2HouseholderScalars sc = MakeVec2HouseholderScalars(4.0f, 1.0f, 2.0f, 0.0f);
        if (sc.alpha != 0.0f || sc.v0 != 0.0f || sc.tau0 != 0.0f || sc.tau1 != 0.0f || sc.coefReal != 0.0f ||
            sc.coefImag != 0.0f) {
            std::printf("FAIL inv_scale_zero_guard: alpha=%g v0=%g tau0=%g tau1=%g coefR=%g coefI=%g\n", sc.alpha,
                        sc.v0, sc.tau0, sc.tau1, sc.coefReal, sc.coefImag);
            ++failures;
        }
    }

    if (failures != 0) {
        std::printf("%d case(s) failed\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_vec2_call_sites_use_scaled_norm():
    text = VEC2.read_text(encoding="utf-8")
    column_norm = _extract_block(text, "__aicore__ inline void ColumnNorm(")
    assert "Abs(" in column_norm
    assert "ReduceMax<float>" in column_norm
    assert "Muls(workLocal, a[ctx.offset * i], invScale" in column_norm
    assert "VEC2_SCALED_NORM_BOUND" in column_norm
    assert "a[ctx.offset * i], a[ctx.offset * i]," not in column_norm
    # scale 的 ReduceMax 必须在掩码剔除对角行以上区域之后，与 norm_2 统计区域一致：
    # 上三角大元素若计入 scale，有效行缩放后下溢会让非退化列被误判零列（bot 审查 P1）
    mask_pos = column_norm.index(
        "Duplicate<float>(workLocal, 0, ctx.blockIdx * ctx.columns + i)"
    )
    reduce_max_pos = column_norm.index("ReduceMax<float>")
    assert mask_pos < reduce_max_pos

    factorize_columns = _extract_block(text, "__aicore__ inline void FactorizeColumns(")
    assert (
        "x0Scaled * x0Scaled + float(1e-6) * invScale * invScale" in factorize_columns
    )
    assert "x0 * x0 + float(1e-6)" not in factorize_columns

    factorize_one = _extract_block(text, "__aicore__ inline void FactorizeOne(")
    assert "MakeVec2HouseholderScalars(" in factorize_one
    assert "v0Local.GetValue(i) / sum" not in factorize_one


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cgeqrf_vec2_scaled_norm_scalars(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert VEC2.is_file(), "missing target householder_vec2.hpp"
    if compiler is None:
        pytest.skip("C++17 host compiler required for VEC2 scaled norm tests")

    driver = tmp_path / "driver.cpp"
    driver.write_text(
        DRIVER_HEAD + _extract_scalars_helper() + DRIVER_TAIL, encoding="utf-8"
    )
    binary = tmp_path / "cgeqrf_vec2_scaled_norm_test"

    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
