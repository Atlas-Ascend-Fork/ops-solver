# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cgetrf DistributedPanel ComplexRecipSafe and Normalize guards."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src/cgetrf/cgetrf_distributed_kernel.cpp"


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
    text = SRC.read_text(encoding="utf-8")
    fn = _extract_block(text, "__aicore__ inline void ComplexRecipSafe(float dr, float di, float& invR, float& invI)")
    return fn.replace("__aicore__ ", "")


DRIVER_HEAD = """
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace {
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckFiniteCase(float dr, float di, const char* name) {
    float invR = 0.0f, invI = 0.0f;
    ComplexRecipSafe(dr, di, invR, invI);
    if (!std::isfinite(invR) || !std::isfinite(invI)) {
        std::printf("FAIL %s: non-finite (%g, %g)\n", name, invR, invI);
        return 1;
    }
    long double xr = static_cast<long double>(dr);
    long double xi = static_cast<long double>(di);
    long double normSq = xr * xr + xi * xi;
    long double expR = xr / normSq;
    long double expI = -xi / normSq;
    long double mag = std::hypot(expR, expI);
    long double err = std::hypot(static_cast<long double>(invR) - expR, static_cast<long double>(invI) - expI);
    if (err > 1e-5L * std::max(mag, 1e-40L) + 1e-44L) {
        std::printf("FAIL %s: got=(%g,%g) exp=(%Lg,%Lg)\n", name, invR, invI, expR, expI);
        return 1;
    }
    return 0;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    int failures = 0;
    failures += CheckFiniteCase(3.0f, 4.0f, "normal_3_4");
    failures += CheckFiniteCase(-2.0f, 5.0f, "normal_neg");
    failures += CheckFiniteCase(0.0f, -2.0f, "pure_imag");
    failures += CheckFiniteCase(2.0e38f, 2.0e38f, "near_flt_max_2e38");
    failures += CheckFiniteCase(3.0e38f, 1.5e38f, "near_flt_max_3e38");
    failures += CheckFiniteCase(1.0e-37f, 2.0e-37f, "small_1e_37");

    float invR = 1.0f, invI = 1.0f;
    ComplexRecipSafe(0.0f, 0.0f, invR, invI);
    if (invR != 0.0f || invI != 0.0f) {
        std::printf("FAIL zero: got=(%g,%g)\n", invR, invI);
        ++failures;
    }

    const float nanPairs[3][2] = {{1.0f, qnan}, {qnan, 1.0f}, {qnan, qnan}};
    for (int k = 0; k < 3; ++k) {
        ComplexRecipSafe(nanPairs[k][0], nanPairs[k][1], invR, invI);
        if (!std::isnan(invR) || !std::isnan(invI)) {
            std::printf("FAIL nan_%d: expected (NaN,NaN) got=(%g,%g)\n", k, invR, invI);
            ++failures;
        }
    }

    const float infPairs[3][2] = {{inf, 1.0f}, {1.0f, -inf}, {inf, inf}};
    for (int k = 0; k < 3; ++k) {
        ComplexRecipSafe(infPairs[k][0], infPairs[k][1], invR, invI);
        if (invR != 0.0f || invI != 0.0f) {
            std::printf("FAIL inf_%d: expected (0,0) got=(%g,%g)\n", k, invR, invI);
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_normalize_guards_nan_pivot():
    text = SRC.read_text(encoding="utf-8")
    norm_fn = _extract_block(text, "__aicore__ inline void Normalize(float dr, float di)")
    assert "!(scale >= 0x1p-126f && scale < 0x1p126f)" in norm_fn
    assert "dr != dr || di != di" in norm_fn


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cgetrf_distributed_complex_recip_safe(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert SRC.is_file(), f"missing target source: {SRC}"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cgetrf_dist_recip_test"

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
