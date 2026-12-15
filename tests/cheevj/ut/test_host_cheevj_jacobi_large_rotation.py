# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cheevj large Jacobi rotation and magnitude scaling."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
PART1 = ROOT / "src/cheevj/kernel/jacobi_large_impl_part1.inc"
PART2 = ROOT / "src/cheevj/kernel/jacobi_large_impl_part2.inc"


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
    t1 = PART1.read_text(encoding="utf-8")
    t2 = PART2.read_text(encoding="utf-8")
    mag_fn = _extract_block(t1, "__aicore__ inline float ComputeComplexMagnitude(float real, float imag)")
    rot_fn = _extract_block(
        t2,
        "__aicore__ inline bool ComputeLargeJacobiRotation(float app, float aqq, float apqReal, float apqImag,",
    )
    return "\n\n".join((mag_fn, rot_fn)).replace("__aicore__ ", "")


DRIVER_HEAD = """
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace {
constexpr float CHEEVJ_MIN_PIVOT = 1.0e-20f;
constexpr float CHEEVJ_LARGE_CONV_TOL = 1.0e-3f;

inline float AbsFloat(float value) { return value >= 0.0f ? value : -value; }
inline float MaxFloat(float lhs, float rhs) { return lhs > rhs ? lhs : rhs; }
inline float SqrtApprox(float value) { return value > 0.0f ? std::sqrt(value) : 0.0f; }
"""

DRIVER_TAIL = r"""
}  // namespace

int main() {
    struct RotCase {
        float app;
        float aqq;
        float apqR;
        float apqI;
        bool expectRotate;
        const char* name;
    };
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const RotCase cases[] = {
        {2.0f, 5.0f, 3.0f, 4.0f, true, "normal_complex"},
        {1.0f, 2.0f, 2.0e19f, -1.5e19f, true, "huge_apq_sq_overflow"},
        {-1.0e38f, 1.0e38f, 2.4e38f, 2.4e38f, true, "near_flt_max_finite_abspq"},
        {-1.0e38f, 1.0e38f, 2.5e38f, 2.5e38f, true, "near_flt_max_apq"},
        {-2.0e38f, 2.0e38f, 1.0e38f, 0.0f, true, "diag_diff_overflow"},
        {0.0f, 1.0e15f, 1.0e-5f, 0.0f, false, "tiny_apq_below_tol"},
        {0.0f, 1.0e20f, 2.0e-3f, 0.0f, true, "huge_tau_sq_overflow"},
        {qnan, 1.0f, 1.0f, 0.0f, false, "nan_app"},
        {1.0f, 2.0f, qnan, 1.0f, false, "nan_apq"},
    };
    int failures = 0;
    for (const auto& tc : cases) {
        float absPq = 0.0f, t = 0.0f, c = 1.0f, sR = 0.0f, sI = 0.0f;
        bool ok = ComputeLargeJacobiRotation(tc.app, tc.aqq, tc.apqR, tc.apqI, absPq, t, c, sR, sI);
        if (ok != tc.expectRotate) {
            std::printf("FAIL %s: ok=%d expect=%d\n", tc.name, ok, tc.expectRotate);
            ++failures;
            continue;
        }
        if (!ok) {
            continue;
        }
        if (!std::isfinite(t) || !std::isfinite(c) || !std::isfinite(sR) || !std::isfinite(sI)) {
            std::printf("FAIL %s: non-finite rotation outputs\n", tc.name);
            ++failures;
            continue;
        }
        long double unitarity = static_cast<long double>(c) * c +
                                static_cast<long double>(sR) * sR +
                                static_cast<long double>(sI) * sI;
        if (std::fabs(unitarity - 1.0L) > 1e-5L) {
            std::printf("FAIL %s: unitarity error=%Lg\n", tc.name, unitarity - 1.0L);
            ++failures;
            continue;
        }
        long double refAbs = std::hypot(static_cast<long double>(tc.apqR), static_cast<long double>(tc.apqI));
        long double refTau = (static_cast<long double>(tc.aqq) - static_cast<long double>(tc.app)) / (2.0L * refAbs);
        long double refSign = refTau >= 0.0L ? 1.0L : -1.0L;
        long double refT = refSign / (std::fabs(refTau) + std::sqrt(1.0L + refTau * refTau));
        long double refC = 1.0L / std::sqrt(1.0L + refT * refT);
        long double refSR = (static_cast<long double>(tc.apqR) / refAbs) * refT * refC;
        long double refSI = (static_cast<long double>(tc.apqI) / refAbs) * refT * refC;
        if (std::fabs(static_cast<long double>(c) - refC) > 1e-5L ||
            std::hypot(static_cast<long double>(sR) - refSR, static_cast<long double>(sI) - refSI) > 1e-5L) {
            std::printf("FAIL %s: rotation mismatch c=%g exp=%Lg\n", tc.name, c, refC);
            ++failures;
        }
        if (refAbs <= static_cast<long double>(std::numeric_limits<float>::max()) && !std::isfinite(absPq)) {
            std::printf("FAIL %s: expected finite absPq for |apq|=%Lg, got=%g\n", tc.name, refAbs, absPq);
            ++failures;
        }
    }
    if (!std::isnan(ComputeComplexMagnitude(qnan, 1.0f)) ||
        !std::isnan(ComputeComplexMagnitude(1.0f, qnan))) {
        std::printf("FAIL nan_magnitude: expected NaN propagation\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_jacobi_large_call_sites_use_safe_helpers():
    t1 = PART1.read_text(encoding="utf-8")
    t2 = PART2.read_text(encoding="utf-8")
    offdiag_fn = _extract_block(t1, "__aicore__ inline float ComputeLargeOffdiagMaxScalar(")
    assert "ComputeComplexMagnitude(real, imag)" in offdiag_fn
    assert "real * real + imag * imag" not in offdiag_fn

    active_fn = _extract_block(t2, "__aicore__ inline int BuildLargeActivePairs(")
    assert "ComputeComplexMagnitude(apqReal, apqImag)" in active_fn
    assert "apqReal * apqReal + apqImag * apqImag" not in active_fn

    for name in ("PrepareLargePairLocal(", "PrepareLargePairControl("):
        fn = _extract_block(t2, f"__aicore__ inline {'bool' if 'Local' in name else 'void'} {name}")
        assert "ComputeLargeJacobiRotation(" in fn
        assert "apqReal * apqReal + apqImag * apqImag" not in fn


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_jacobi_large_rotation(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert PART1.is_file() and PART2.is_file(), "missing target Jacobi include files"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cheevj_jacobi_rot_test"

    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
