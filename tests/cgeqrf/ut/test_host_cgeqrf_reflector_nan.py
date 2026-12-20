# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for cgeqrf ReflectorBody NaN propagation."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HDR = ROOT / "src/cgeqrf/arch35/cgeqrf_device_helpers.h"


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
    text = HDR.read_text(encoding="utf-8")
    max_fn = _extract_block(text, "__simt_callee__ inline float MaxPropagateNaN(")
    body_fn = _extract_block(
        text, "template <class Pointer, class TauPointer>\n__simt_callee__ inline void ReflectorBody("
    )
    return "\n\n".join((max_fn, body_fn)).replace("__simt_callee__ ", "")


DRIVER_HEAD = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
struct Complex {
    float r;
    float i;
};
struct ThreadIdxStub {
    uint32_t x = 0;
};
static ThreadIdxStub threadIdx{};
static bool g_injectShuffleNan = false;

inline Complex Load(const Complex* ptr, uint64_t idx) { return ptr[idx]; }
inline void Store(Complex* ptr, uint64_t idx, Complex v) { ptr[idx] = v; }
inline float asc_shfl_down(float v, int d) {
    if (g_injectShuffleNan && d == 1) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return v;
}
inline float asc_shfl(float v, int) { return v; }
inline float Sum(float v) { return v; }
inline Complex Divide(Complex a, Complex b) {
    const double ar = a.r, ai = a.i, br = b.r, bi = b.i;
    const double d = br * br + bi * bi;
    return {static_cast<float>((ar * br + ai * bi) / d), static_cast<float>((ai * br - ar * bi) / d)};
}
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckNormalColumn() {
    Complex a[2] = {{3.0f, 4.0f}, {0.0f, 5.0f}};
    Complex tau[1] = {{0.0f, 0.0f}};
    g_injectShuffleNan = false;
    threadIdx.x = 0;
    ReflectorBody(a, tau, 2, 2, 0);
    if (!std::isfinite(a[0].r) || a[0].i != 0.0f || !std::isfinite(tau[0].r) || !std::isfinite(tau[0].i)) {
        std::printf("FAIL normal non-finite\n");
        return 1;
    }
    const double norm = std::hypot(std::hypot(3.0, 4.0), 5.0);
    if (std::fabs(std::fabs(static_cast<double>(a[0].r)) - norm) > 1e-4) {
        std::printf("FAIL normal beta=%g expect=%g\n", a[0].r, norm);
        return 1;
    }
    return 0;
}

static int CheckNanCase(Complex c0, Complex c1, bool injectShflNan, const char* name) {
    Complex a[2] = {c0, c1};
    Complex tau[1] = {{0.0f, 0.0f}};
    g_injectShuffleNan = injectShflNan;
    threadIdx.x = 0;
    ReflectorBody(a, tau, 2, 2, 0);
    if (!std::isnan(tau[0].r) || !std::isnan(a[0].r)) {
        std::printf("FAIL %s: expected NaN, got tau=(%g,%g) beta=(%g,%g)\n",
                    name, tau[0].r, tau[0].i, a[0].r, a[0].i);
        return 1;
    }
    return 0;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    int failures = 0;
    if (!std::isnan(MaxPropagateNaN(qnan, 1.0f)) || !std::isnan(MaxPropagateNaN(1.0f, qnan)) ||
        MaxPropagateNaN(2.0f, 3.0f) != 3.0f) {
        std::printf("FAIL MaxPropagateNaN\n");
        ++failures;
    }
    failures += CheckNormalColumn();
    Complex aZero[2] = {{2.0f, 0.0f}, {0.0f, 0.0f}};
    Complex tauZero[1] = {{1.0f, 1.0f}};
    g_injectShuffleNan = false;
    ReflectorBody(aZero, tauZero, 2, 2, 0);
    if (tauZero[0].r != 0.0f || tauZero[0].i != 0.0f || aZero[0].r != 2.0f) {
        std::printf("FAIL zero_tail\n");
        ++failures;
    }
    failures += CheckNanCase({1.0f, 0.0f}, {qnan, 0.0f}, false, "nan_tail_real");
    failures += CheckNanCase({1.0f, 0.0f}, {0.0f, qnan}, false, "nan_tail_imag");
    failures += CheckNanCase({1.0f, 0.0f}, {0.0f, 0.0f}, true, "nan_from_shuffle");
    failures += CheckNanCase({qnan, 0.0f}, {1.0f, 0.0f}, false, "nan_diagonal");
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cgeqrf_reflector_nan_propagation(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HDR.is_file(), f"missing target header: {HDR}"
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cgeqrf_reflector_nan_test"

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
