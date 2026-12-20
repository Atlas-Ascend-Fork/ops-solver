# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for RealLuKernel 2x2 inverse off-diagonal scaling."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HPP = ROOT / "src/utils/kernel/real_lu_inverse.hpp"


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


def _build_host_source():
    text = HPP.read_text(encoding="utf-8")
    fn = _extract_block(text, "__aicore__ inline float ComputeUpperInverseOffDiag(")
    return fn.replace("__aicore__ ", "")


DRIVER_HEAD = r"""
#include <cmath>
#include <cstdio>
#include <limits>

namespace {
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckCase(float upper, float a00, float a11, const char* name) {
    const float got = ComputeUpperInverseOffDiag(upper, a00, a11);
    const long double expected = -static_cast<long double>(upper) * a00 * a11;
    if (!std::isfinite(got)) {
        std::printf("FAIL %s: non-finite=%g\n", name, got);
        return 1;
    }
    const long double tol = 1e-5L * std::fabs(expected) + 1e-36L;
    if (std::fabs(static_cast<long double>(got) - expected) > tol) {
        std::printf("FAIL %s: got=%g expect=%Lg\n", name, got, expected);
        return 1;
    }
    return 0;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    int failures = 0;
    failures += CheckCase(3.0f, 0.5f, 0.25f, "normal");
    failures += CheckCase(-3.0f, 0.5f, -0.25f, "negative_signs");
    failures += CheckCase(0.0f, 2.0f, 3.0f, "zero_upper");
    failures += CheckCase(1.0e20f, 1.0e20f, 1.0e-20f, "overflow_avoid_a");
    failures += CheckCase(1.0e20f, 1.0e-20f, 1.0e20f, "overflow_avoid_b");
    failures += CheckCase(1.0e-25f, 1.0e-25f, 1.0e30f, "underflow_avoid_a");
    failures += CheckCase(1.0e-25f, 1.0e30f, 1.0e-25f, "underflow_avoid_b");
    if (!std::isnan(ComputeUpperInverseOffDiag(qnan, 1.0f, 1.0f)) ||
        !std::isnan(ComputeUpperInverseOffDiag(1.0f, qnan, 1.0f)) ||
        !std::isnan(ComputeUpperInverseOffDiag(1.0f, 1.0f, qnan))) {
        std::printf("FAIL nan_propagation\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_inverse_two_calls_scaled_helper():
    text = HPP.read_text(encoding="utf-8")
    fn = _extract_block(text, "__aicore__ inline void InverseTwo(")
    assert "ComputeUpperInverseOffDiag(upper, a00, a11)" in fn
    assert "if (lower != 0.0f)" in fn


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_sgetri_inverse_two_scale(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HPP.is_file(), f"missing target header: {HPP}"
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "sgetri_inv2_scale_test"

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
