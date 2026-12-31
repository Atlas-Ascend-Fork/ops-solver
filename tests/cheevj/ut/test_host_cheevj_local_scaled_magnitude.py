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
HPP = ROOT / "src/cheevj/arch22/kernel/jacobi.hpp"
PREDICATES = ROOT / "src/cheevj/arch22/kernel/cheevj_jacobi_predicates.hpp"
HELPERS = ROOT / "src/cheevj/arch22/kernel/jacobi_local_helpers.inc"
ITERATION = ROOT / "src/cheevj/arch22/kernel/jacobi_local_iteration.inc"
COMMON = ROOT / "src/cheevj/arch22/kernel/cheevj_jacobi_common.inc"
PART1 = ROOT / "src/cheevj/arch22/kernel/jacobi_large_impl_part1.inc"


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
    assert "SqrtApprox(dScaled * dScaled + bScaled * bScaled)" in tiny
    assert "(0.5f * scaleR) * unitRad" in tiny

    eigenvector = complete_function(
        helpers, "__aicore__ inline void WriteTinyEigenvector("
    )
    assert (
        "const float unitNorm = SqrtApprox(br * br + bi * bi + sr * sr);" in eigenvector
    )
    assert "const float traceHalf = 0.5f * a00 + 0.5f * a11;" in tiny
    assert "const float diffHalf = 0.5f * a00 - 0.5f * a11;" in tiny
    norm_col = complete_function(
        ITERATION.read_text(encoding="utf-8"),
        "__aicore__ inline void NormalizeClusterColumn(",
    )
    assert "scaledNorm2" in norm_col
    assert "norm2 > CHEEVJ_MIN_PIVOT" not in norm_col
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


def _build_local_norm_host_source():
    hpp = HPP.read_text(encoding="utf-8")
    helpers = HELPERS.read_text(encoding="utf-8")
    iteration = ITERATION.read_text(encoding="utf-8")
    mag_fn = complete_function(
        hpp, "__aicore__ inline float ComputeComplexMagnitude(float real, float imag)"
    )
    tiny_fn = complete_function(helpers, "__aicore__ inline void SolveTinyHermitian(")
    vecs_fn = complete_function(
        helpers, "__aicore__ inline void WriteTinyEigenvectors("
    )
    vec_fn = complete_function(helpers, "__aicore__ inline void WriteTinyEigenvector(")
    norm_fn = complete_function(
        iteration, "__aicore__ inline void NormalizeClusterColumn("
    )
    return "\n\n".join([mag_fn, vec_fn, vecs_fn, tiny_fn, norm_fn]).replace(
        "__aicore__ ", ""
    )


LOCAL_NORM_DRIVER_HEAD = r"""
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
constexpr float CHEEVJ_MIN_PIVOT = 1.0e-20f;
struct Complex32 { float real; float imag; };
inline Complex32 MakeComplex(float r, float i) { return {r, i}; }
inline Complex32 ComplexConj(Complex32 z) { return {z.real, -z.imag}; }
inline float AbsFloat(float value) { return value >= 0.0f ? value : -value; }
inline float MaxFloat(float lhs, float rhs) { return lhs > rhs ? lhs : rhs; }
inline float SqrtApprox(float value) { return value > 0.0f ? std::sqrt(value) : 0.0f; }
inline bool IsLowerMode(int uplo) { return uplo == 0; }
inline int PlanarOffset(int row, int col, int n) { return col * n + row; }

template <typename T>
struct LocalTensor {
    T* data = nullptr;
    T GetValue(int idx) const { return data[idx]; }
    void SetValue(int idx, T val) const { data[idx] = val; }
};

inline Complex32 GetInputComplex(LocalTensor<float> buf, int row, int col, int n) {
    const int idx = (col * n + row) * 2;
    return {buf.GetValue(idx), buf.GetValue(idx + 1)};
}
inline void SetOutputComplex(LocalTensor<float> buf, int row, int col, int n, Complex32 v) {
    const int idx = (col * n + row) * 2;
    buf.SetValue(idx, v.real);
    buf.SetValue(idx + 1, v.imag);
}
inline void SolveTinyDiagonal(LocalTensor<float> outLocal, LocalTensor<float> wLocal, int n,
                              bool computeVectors, float a00, float a11) {
    const bool swap = a00 > a11;
    wLocal.SetValue(0, swap ? a11 : a00);
    wLocal.SetValue(1, swap ? a00 : a11);
    if (computeVectors) {
        for (int i = 0; i < n * n * 2; ++i) outLocal.SetValue(i, 0.0f);
        SetOutputComplex(outLocal, swap ? 1 : 0, 0, n, {1.0f, 0.0f});
        SetOutputComplex(outLocal, swap ? 0 : 1, 1, n, {1.0f, 0.0f});
    }
}
"""

LOCAL_NORM_DRIVER_TAIL = r"""
}  // namespace

int CheckEigenPairing(const char* name, double a00, double a11, double br, double bi,
                      const float outBuf[8], double lam0, double lam1) {
    const double lams[2] = {lam0, lam1};
    const double scale = std::max(std::max(std::fabs(a00), std::fabs(a11)), std::hypot(br, bi));
    for (int col = 0; col < 2; ++col) {
        const double v0r = outBuf[col * 4 + 0];
        const double v0i = outBuf[col * 4 + 1];
        const double v1r = outBuf[col * 4 + 2];
        const double v1i = outBuf[col * 4 + 3];
        if (!std::isfinite(v0r) || !std::isfinite(v0i) || !std::isfinite(v1r) || !std::isfinite(v1i)) {
            std::printf("FAIL %s col=%d nonfinite vec\n", name, col);
            return 1;
        }
        // A * v - lambda * v where A = [[a00, b], [conj(b), a11]]
        const double r0r = (a00 - lams[col]) * v0r + (br * v1r - bi * v1i);
        const double r0i = (a00 - lams[col]) * v0i + (br * v1i + bi * v1r);
        const double r1r = (br * v0r + bi * v0i) + (a11 - lams[col]) * v1r;
        const double r1i = (br * v0i - bi * v0r) + (a11 - lams[col]) * v1i;
        const double res = std::hypot(std::hypot(r0r, r0i), std::hypot(r1r, r1i));
        if (res > 1e-5 * scale) {
            std::printf("FAIL %s col=%d pairing res=%g scale=%g\n", name, col, res, scale);
            return 1;
        }
    }
    return 0;
}

int main() {
    int failures = 0;
    // 1. SolveTinyHermitian same-sign huge (2.5e38, 2.5e38)
    {
        float inBuf[8] = {2.5e38f, 0.0f, 1.0e37f, 0.0f, 1.0e37f, 0.0f, 2.5e38f, 0.0f};
        float outBuf[8] = {};
        float wBuf[2] = {};
        SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, true, 0);
        if (!std::isfinite(wBuf[0]) || !std::isfinite(wBuf[1]) ||
            std::fabs(wBuf[0] - 2.4e38f) > 1e33f || std::fabs(wBuf[1] - 2.6e38f) > 1e33f) {
            std::printf("FAIL same_sign_2p5e38: w=(%g,%g)\n", wBuf[0], wBuf[1]);
            ++failures;
        }
        const double n0 = std::hypot(std::hypot(outBuf[0], outBuf[1]), std::hypot(outBuf[2], outBuf[3]));
        const double n1 = std::hypot(std::hypot(outBuf[4], outBuf[5]), std::hypot(outBuf[6], outBuf[7]));
        if (!std::isfinite(n0) || !std::isfinite(n1) || std::fabs(n0 - 1.0) > 1e-5 || std::fabs(n1 - 1.0) > 1e-5) {
            std::printf("FAIL same_sign_2p5e38_vecs: n0=%g n1=%g\n", n0, n1);
            ++failures;
        }
        failures += CheckEigenPairing("same_sign_2p5e38", 2.5e38, 2.5e38, 1.0e37, 0.0, outBuf, wBuf[0], wBuf[1]);
    }
    // 2. SolveTinyHermitian opposite-sign huge (+2.5e38, -2.5e38)
    {
        float inBuf[8] = {2.5e38f, 0.0f, 1.0e37f, 0.0f, 1.0e37f, 0.0f, -2.5e38f, 0.0f};
        float outBuf[8] = {};
        float wBuf[2] = {};
        SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, true, 0);
        if (!std::isfinite(wBuf[0]) || !std::isfinite(wBuf[1]) ||
            std::fabs(wBuf[0] + 2.501999e38f) > 1e34f || std::fabs(wBuf[1] - 2.501999e38f) > 1e34f) {
            std::printf("FAIL opp_sign_2p5e38: w=(%g,%g)\n", wBuf[0], wBuf[1]);
            ++failures;
        }
        const double n0 = std::hypot(std::hypot(outBuf[0], outBuf[1]), std::hypot(outBuf[2], outBuf[3]));
        const double n1 = std::hypot(std::hypot(outBuf[4], outBuf[5]), std::hypot(outBuf[6], outBuf[7]));
        if (!std::isfinite(n0) || !std::isfinite(n1) || std::fabs(n0 - 1.0) > 1e-5 || std::fabs(n1 - 1.0) > 1e-5) {
            std::printf("FAIL opp_sign_2p5e38_vecs: n0=%g n1=%g\n", n0, n1);
            ++failures;
        }
        failures += CheckEigenPairing("opp_sign_2p5e38", 2.5e38, -2.5e38, 1.0e37, 0.0, outBuf, wBuf[0], wBuf[1]);
    }
    // 2b. PREC-2: radius = scaleR * sqrt(2) overflows float (> FLT_MAX) while halfRadVal stays finite
    // a00 = 3.0e38, a11 = -2.0e38, b = (2.5e38, 0): scaleR = 2.5e38, radius ~= 3.5355e38 -> +Inf
    {
        float inBuf[8] = {3.0e38f, 0.0f, 2.5e38f, 0.0f, 2.5e38f, 0.0f, -2.0e38f, 0.0f};
        float outBuf[8] = {};
        float wBuf[2] = {};
        SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, true, 0);
        const double traceH = 0.5 * (3.0e38 + -2.0e38);
        const double diffH = 0.5 * (3.0e38 - -2.0e38);
        const double radD = std::hypot(diffH, 2.5e38);
        const double lam0D = traceH - radD;
        const double lam1D = traceH + radD;
        if (!std::isfinite(wBuf[0]) || std::fabs(static_cast<double>(wBuf[0]) - lam0D) > 1e33) {
            std::printf("FAIL prec2_radius_overflow_lam0: got=%g exp=%g\n", wBuf[0], lam0D);
            ++failures;
        }
        const double n0 = std::hypot(std::hypot(outBuf[0], outBuf[1]), std::hypot(outBuf[2], outBuf[3]));
        const double n1 = std::hypot(std::hypot(outBuf[4], outBuf[5]), std::hypot(outBuf[6], outBuf[7]));
        if (!std::isfinite(n0) || !std::isfinite(n1) || std::fabs(n0 - 1.0) > 1e-5 || std::fabs(n1 - 1.0) > 1e-5) {
            std::printf("FAIL prec2_radius_overflow_vecs: n0=%g n1=%g\n", n0, n1);
            ++failures;
        }
        failures += CheckEigenPairing("prec2_radius_overflow", 3.0e38, -2.0e38, 2.5e38, 0.0, outBuf, lam0D, lam1D);
    }
    // 3. WriteTinyEigenvector near FLT_MAX and subnormal 1e-40
    {
        float outBuf[8] = {};
        WriteTinyEigenvector({outBuf}, 2, 0, {2.5e38f, 2.5e38f}, 2.5e38f);
        WriteTinyEigenvector({outBuf}, 2, 1, {1.0e-40f, 0.0f}, 1.0e-40f);
        const double n0 = std::hypot(std::hypot(outBuf[0], outBuf[1]), outBuf[2]);
        const double n1 = std::hypot(std::hypot(outBuf[4], outBuf[5]), outBuf[6]);
        if (!std::isfinite(n0) || std::fabs(n0 - 1.0) > 1e-5 ||
            !std::isfinite(n1) || std::fabs(n1 - 1.0) > 1e-5 ||
            !std::isfinite(outBuf[4]) || !std::isfinite(outBuf[6]) ||
            std::fabs(outBuf[4] - 0.70710678f) > 1e-5f || std::fabs(outBuf[6] - 0.70710678f) > 1e-5f) {
            std::printf("FAIL write_tiny_extreme: n0=%g n1=%g re0=%g re1=%g\n", n0, n1, outBuf[4], outBuf[6]);
            ++failures;
        }
    }
    // 4. NormalizeClusterColumn across 1e-40, 1e-12, 2e19, 2.5e38
    {
        const float scales[] = {1.0e-40f, 1.0e-25f, 1.0e-12f, 2.0e19f, 2.5e38f};
        for (float s : scales) {
            float vR[3] = {s, 0.0f, -s};
            float vI[3] = {0.0f, s, s};
            NormalizeClusterColumn({vR}, {vI}, 3, 0);
            double normSq = 0.0;
            for (int r = 0; r < 3; ++r) {
                if (!std::isfinite(vR[r]) || !std::isfinite(vI[r])) {
                    std::printf("FAIL norm_cluster_nonfinite scale=%g\n", s);
                    ++failures;
                }
                normSq += static_cast<double>(vR[r]) * vR[r] + static_cast<double>(vI[r]) * vI[r];
            }
            if (std::fabs(std::sqrt(normSq) - 1.0) > 1e-5) {
                std::printf("FAIL norm_cluster scale=%g norm=%g\n", s, std::sqrt(normSq));
                ++failures;
            }
        }
    }
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_local_2x2_and_cluster_normalization(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 host compiler required")
    driver = tmp_path / "driver_norm.cpp"
    driver.write_text(
        LOCAL_NORM_DRIVER_HEAD
        + _build_local_norm_host_source()
        + LOCAL_NORM_DRIVER_TAIL,
        encoding="utf-8",
    )
    binary = tmp_path / "cheevj_local_norm_test"
    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
