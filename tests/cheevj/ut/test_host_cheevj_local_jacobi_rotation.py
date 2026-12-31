# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for cheevj local Jacobi rotation overflow avoidance."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
JACOBI_HPP = ROOT / "src/cheevj/arch22/kernel/jacobi.hpp"
LOCAL_INC = ROOT / "src/cheevj/arch22/kernel/jacobi_local_iteration.inc"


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
    jacobi = JACOBI_HPP.read_text(encoding="utf-8")
    local = LOCAL_INC.read_text(encoding="utf-8")
    parts = [
        _extract_block(jacobi, "struct Complex32") + ";",
        _extract_block(jacobi, "__aicore__ inline Complex32 MakeComplex("),
        _extract_block(jacobi, "__aicore__ inline float AbsFloat("),
        _extract_block(jacobi, "__aicore__ inline float SqrtApprox("),
        _extract_block(local, "struct LocalJacobiRotation") + ";",
        _extract_block(local, "__aicore__ inline LocalJacobiRotation ComputeLocalJacobiRotation("),
    ]
    return "\n\n".join(p.replace("__aicore__ ", "") for p in parts)


def _compile_and_run(source, optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(source, encoding="utf-8")
    binary = tmp_path / "cheevj_local_rot_test"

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
#include <cstdio>

namespace {
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckCase(float app, float aqq, Complex32 apq, const char* name) {
    const float absPq = std::hypot(apq.real, apq.imag);
    const LocalJacobiRotation rot = ComputeLocalJacobiRotation(app, aqq, apq, absPq);
    if (!std::isfinite(rot.t) || !std::isfinite(rot.c) ||
        !std::isfinite(rot.s.real) || !std::isfinite(rot.s.imag)) {
        std::printf("FAIL %s: non-finite t=%g c=%g s=(%g,%g)\n", name, rot.t, rot.c, rot.s.real, rot.s.imag);
        return 1;
    }
    const double s2 = static_cast<double>(rot.s.real) * rot.s.real +
                      static_cast<double>(rot.s.imag) * rot.s.imag;
    const double unit = static_cast<double>(rot.c) * rot.c + s2;
    if (std::fabs(unit - 1.0) > 1e-5) {
        std::printf("FAIL %s: unitarity=%g\n", name, unit);
        return 1;
    }
    return 0;
}

int main() {
    int failures = 0;
    failures += CheckCase(1.0f, 3.0f, {0.6f, 0.8f}, "normal");
    failures += CheckCase(-2.0e38f, 2.0e38f, {1.0e37f, 0.0f}, "diag_diff_overflow");
    failures += CheckCase(1.0e38f, 1.0e38f, {2.0e38f, 0.0f}, "two_abspq_overflow");
    failures += CheckCase(0.0f, 1.0e20f, {1.0f, 0.0f}, "large_tau_sq");
    failures += CheckCase(0.0f, 1.0e38f, {1.0e-2f, 0.0f}, "huge_tau");
    failures += CheckCase(0.0f, 1.0e-30f, {1.0e-30f, 0.0f}, "tiny_abspq");
    const LocalJacobiRotation z = ComputeLocalJacobiRotation(1.0f, 2.0f, {0.0f, 0.0f}, 0.0f);
    if (z.t != 0.0f || z.c != 1.0f || z.s.real != 0.0f || z.s.imag != 0.0f) {
        std::printf("FAIL zero_abspq\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_run_jacobi_calls_rotation_helper():
    text = LOCAL_INC.read_text(encoding="utf-8")
    fn = _extract_block(text, "__aicore__ inline bool RunJacobi(")
    assert "ComputeLocalJacobiRotation(app, aqq, apq, absPq)" in fn


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_local_jacobi_rotation(optimization, tmp_path):
    _compile_and_run(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, optimization, tmp_path)
