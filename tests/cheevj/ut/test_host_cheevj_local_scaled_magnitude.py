# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cheevj local-path scaled magnitude (#1531)."""

from pathlib import Path
import shutil
import subprocess

import pytest

from cheevj_host_source import complete_function


ROOT = Path(__file__).resolve().parents[3]
HPP = ROOT / "src/cheevj/kernel/jacobi.hpp"
PREDICATES = ROOT / "src/cheevj/kernel/cheevj_jacobi_predicates.hpp"
HELPERS = ROOT / "src/cheevj/kernel/jacobi_local_helpers.inc"
ITERATION = ROOT / "src/cheevj/kernel/jacobi_local_iteration.inc"
COMMON = ROOT / "src/cheevj/kernel/cheevj_jacobi_common.inc"
PART1 = ROOT / "src/cheevj/kernel/jacobi_large_impl_part1.inc"


def _build_host_source():
    hpp = HPP.read_text(encoding="utf-8")
    mag_fn = complete_function(
        hpp, "__aicore__ inline float ComputeComplexMagnitude(float real, float imag)"
    )
    converged_fn = complete_function(
        PREDICATES.read_text(encoding="utf-8"),
        "__aicore__ inline bool CheevjConverged(float maxOffDiagonal, float tolerance)",
    )
    return (mag_fn + "\n\n" + converged_fn).replace("__aicore__ ", "")


DRIVER_HEAD = """
#include <cmath>
#include <cstdio>
#include <limits>

namespace {
inline float AbsFloat(float value) { return value >= 0.0f ? value : -value; }
inline float MaxFloat(float lhs, float rhs) { return lhs > rhs ? lhs : rhs; }
inline float SqrtApprox(float value) { return value > 0.0f ? std::sqrt(value) : 0.0f; }
"""

DRIVER_TAIL = r"""
}  // namespace

int main() {
    int failures = 0;
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // Small values keep the plain magnitude semantics.
    if (ComputeComplexMagnitude(3.0f, 4.0f) != 5.0f) {
        std::printf("FAIL small_value: %g\n", ComputeComplexMagnitude(3.0f, 4.0f));
        ++failures;
    }

    // Trigger range: |v| ~ 2e19 must stay finite and match the long-double reference.
    {
        const float mag = ComputeComplexMagnitude(2.0e19f, 1.5e19f);
        const long double ref = std::hypot(2.0e19L, 1.5e19L);
        if (!std::isfinite(mag) ||
            std::fabs(static_cast<long double>(mag) - ref) > 1e-5L * ref) {
            std::printf("FAIL trigger_finite: mag=%g ref=%Lg\n", mag, ref);
            ++failures;
        }
    }

    // Near FLT_MAX components still produce a finite magnitude.
    {
        const float mag = ComputeComplexMagnitude(2.4e38f, 2.4e38f);
        if (!std::isfinite(mag)) {
            std::printf("FAIL near_flt_max: mag=%g\n", mag);
            ++failures;
        }
    }

    // NaN / Inf propagate unchanged.
    if (!std::isnan(ComputeComplexMagnitude(qnan, 1.0f)) ||
        !std::isnan(ComputeComplexMagnitude(1.0f, qnan))) {
        std::printf("FAIL nan_propagation\n");
        ++failures;
    }
    if (!std::isinf(ComputeComplexMagnitude(inf, 1.0f))) {
        std::printf("FAIL inf_propagation\n");
        ++failures;
    }

    // Convergence predicate: finite values keep the plain comparison; a non-finite
    // tolerance (EstimateNorm pushed to +Inf) or NaN/Inf off-diagonal must not converge.
    {
        struct ConvCase {
            float max_off;
            float tol;
            bool expect;
            const char* name;
        };
        const ConvCase cases[] = {
            {1.0e-7f, 1.0e-6f, true, "normal_converged"},
            {2.0f, 1.0e-6f, false, "normal_active"},
            {inf, inf, false, "inf_tol_inf_offdiag_no_converge"},
            {1.0f, inf, false, "inf_tol_no_converge"},
            {qnan, 1.0f, false, "nan_offdiag_no_converge"},
            {1.0f, qnan, false, "nan_tol_no_converge"},
        };
        for (const auto& tc : cases) {
            if (CheevjConverged(tc.max_off, tc.tol) != tc.expect) {
                std::printf("FAIL converged_%s\n", tc.name);
                ++failures;
            }
        }
    }

    if (failures != 0) {
        std::printf("%d case(s) failed\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_cheevj_local_call_sites_use_scaled_magnitude():
    hpp = HPP.read_text(encoding="utf-8")
    assert (
        "__aicore__ inline float ComputeComplexMagnitude(float real, float imag)" in hpp
    )
    assert (
        "__aicore__ inline bool CheevjConverged(float maxOffDiagonal, float tolerance)"
        in PREDICATES.read_text(encoding="utf-8")
    )
    # jacobi.hpp 经 cheevj_jacobi_predicates.hpp 提供谓词（SECTION 1 两个展开点 TU 均可见）
    assert "__aicore__ inline bool CheevjConverged(" not in hpp
    # 标量 ComplexAbs 在缩放口径接管后已无调用点，随本修复移除（bot 审查 P3）
    assert "__aicore__ inline float ComplexAbs(Complex32 value)" not in hpp

    # The magnitude helper is now a namespace-level tool: the member definition is gone from part1.
    part1 = PART1.read_text(encoding="utf-8")
    assert "__aicore__ inline float ComputeComplexMagnitude(" not in part1

    helpers = HELPERS.read_text(encoding="utf-8")
    estimate_norm = complete_function(helpers, "__aicore__ inline float EstimateNorm(")
    assert "ComputeComplexMagnitude(value.real, value.imag)" in estimate_norm
    assert "ComplexAbs(GetPlanarComplex" not in estimate_norm

    tiny = complete_function(helpers, "__aicore__ inline void SolveTinyHermitian(")
    assert "ComputeComplexMagnitude(upper01.real, upper01.imag)" in tiny
    assert "upper01.real * upper01.real + upper01.imag * upper01.imag" not in tiny
    assert "scaleR * SqrtApprox(dScaled * dScaled + bScaled * bScaled)" in tiny

    eigenvector = complete_function(
        helpers, "__aicore__ inline void WriteTinyEigenvector("
    )
    assert "maxC * SqrtApprox(br * br + bi * bi + sr * sr)" in eigenvector
    assert (
        "upper01.real * upper01.real + upper01.imag * upper01.imag + secondReal * secondReal"
        not in eigenvector
    )

    iteration = ITERATION.read_text(encoding="utf-8")
    assert "ComputeComplexMagnitude(apq.real, apq.imag)" in iteration
    assert "const float absPq = ComplexAbs(apq);" not in iteration

    common = COMMON.read_text(encoding="utf-8")
    section_start = common.index("CHEEVJ_JACOBI_COMMON_SECTION == 1")
    section_end = common.index("CHEEVJ_JACOBI_COMMON_SECTION == 2")
    section1 = common[section_start:section_end]
    assert "CheevjConverged(maxOffDiagonal, tolerance)" in section1
    assert "maxOffDiagonal <= tolerance" not in section1


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_local_scaled_magnitude(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HPP.is_file(), "missing target jacobi.hpp"
    if compiler is None:
        pytest.skip("C++17 host compiler required for local scaled magnitude tests")

    driver = tmp_path / "driver.cpp"
    driver.write_text(
        DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8"
    )
    binary = tmp_path / "cheevj_local_scaled_mag_test"

    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
