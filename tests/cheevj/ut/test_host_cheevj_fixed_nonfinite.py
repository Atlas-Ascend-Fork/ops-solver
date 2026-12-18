# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cheevj fixed-host non-finite probe and cluster guards."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
INC = ROOT / "src/cheevj/cheevj_fixed_host.inc"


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
    text = INC.read_text(encoding="utf-8")
    signatures = (
        "bool ProbesReconstruct(",
        "bool SubtractPreviousProjection(",
        "bool OrthonormalizeCluster(",
        "bool OrthonormalizeEigenvalueClusters(",
    )
    return "\n\n".join(_extract_block(text, sig) for sig in signatures)


DRIVER_HEAD = """
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
using Complex = std::complex<float>;
constexpr int ORTHOGONALITY_PROBE_COUNT = 2;
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckProbesReconstruct(float qnan, float inf) {
    int failures = 0;
    const std::vector<Complex> base = {{1.0f, 0.0f}, {0.0f, 1.0f}, {0.5f, -0.5f}, {-0.25f, 0.75f}};
    if (!ProbesReconstruct(base, base, 2)) {
        std::printf("FAIL exact probe rejected\n");
        ++failures;
    }
    auto perturbed = base;
    perturbed[0] = Complex(1.1f, 0.0f);
    if (ProbesReconstruct(base, perturbed, 2)) {
        std::printf("FAIL perturbed probe accepted\n");
        ++failures;
    }
    auto nanProbe = base;
    nanProbe[1] = Complex(qnan, 0.0f);
    if (ProbesReconstruct(base, nanProbe, 2)) {
        std::printf("FAIL NaN probe accepted\n");
        ++failures;
    }
    auto infProbe = base;
    infProbe[2] = Complex(inf, 0.0f);
    if (ProbesReconstruct(base, infProbe, 2)) {
        std::printf("FAIL +Inf probe accepted\n");
        ++failures;
    }
    auto negInfProbe = base;
    negInfProbe[3] = Complex(0.0f, -inf);
    if (ProbesReconstruct(base, negInfProbe, 2)) {
        std::printf("FAIL -Inf probe accepted\n");
        ++failures;
    }
    return failures;
}

static int CheckOrthonormalizeCluster(float qnan, float inf) {
    int failures = 0;
    std::vector<Complex> valid = {{3.0f, 0.0f}, {4.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}};
    if (!OrthonormalizeCluster(&valid, 2, 0, 2)) {
        std::printf("FAIL valid cluster rejected\n");
        ++failures;
    } else {
        double n0 = std::norm(valid[0]) + std::norm(valid[1]);
        double n1 = std::norm(valid[2]) + std::norm(valid[3]);
        Complex dot = std::conj(valid[0]) * valid[2] + std::conj(valid[1]) * valid[3];
        if (std::fabs(n0 - 1.0) > 1e-5 || std::fabs(n1 - 1.0) > 1e-5 || std::abs(dot) > 1e-5) {
            std::printf("FAIL valid cluster not orthonormal\n");
            ++failures;
        }
    }
    std::vector<Complex> zeroCol = {{1.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    if (OrthonormalizeCluster(&zeroCol, 2, 0, 2)) {
        std::printf("FAIL zero column accepted\n");
        ++failures;
    }
    std::vector<Complex> nanCol = {{1.0f, 0.0f}, {0.0f, 0.0f}, {qnan, 0.0f}, {1.0f, 0.0f}};
    if (OrthonormalizeCluster(&nanCol, 2, 0, 2)) {
        std::printf("FAIL NaN column accepted\n");
        ++failures;
    }
    std::vector<Complex> infCol = {{1.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {inf, 0.0f}};
    if (OrthonormalizeCluster(&infCol, 2, 0, 2)) {
        std::printf("FAIL +Inf column accepted\n");
        ++failures;
    }
    std::vector<Complex> negInfCol = {{-inf, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}};
    if (OrthonormalizeCluster(&negInfCol, 2, 0, 2)) {
        std::printf("FAIL -Inf column accepted\n");
        ++failures;
    }
    return failures;
}

static int CheckEigenvalueClusters(float qnan, float inf) {
    int failures = 0;
    std::vector<Complex> vecs = {{1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}};
    const float validEval[2] = {2.0f, 2.0f};
    if (!OrthonormalizeEigenvalueClusters(&vecs, 2, validEval)) {
        std::printf("FAIL valid clustered eigenvalues rejected\n");
        ++failures;
    }
    const float nanEval[2] = {1.0f, qnan};
    if (OrthonormalizeEigenvalueClusters(&vecs, 2, nanEval)) {
        std::printf("FAIL NaN eigenvalue accepted\n");
        ++failures;
    }
    const float infEval[2] = {inf, 1.0f};
    if (OrthonormalizeEigenvalueClusters(&vecs, 2, infEval)) {
        std::printf("FAIL Inf eigenvalue accepted\n");
        ++failures;
    }
    return failures;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    int failures = CheckProbesReconstruct(qnan, inf) +
                   CheckOrthonormalizeCluster(qnan, inf) +
                   CheckEigenvalueClusters(qnan, inf);
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_fixed_host_nonfinite(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert INC.is_file(), f"missing target include: {INC}"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cheevj_fixed_nonfinite_test"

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
