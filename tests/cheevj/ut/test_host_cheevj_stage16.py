# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cheevj stage block Jacobi16 scaling and NaN propagation."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HPP = ROOT / "src/cheevj/arch22/kernel/cheevj_stage_block_jacobi16.hpp"
INC = ROOT / "src/cheevj/arch22/kernel/cheevj_jacobi_common.inc"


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
    src = HPP.read_text(encoding="utf-8")
    signatures = (
        "__aicore__ inline CheevjStageComplex32 MakeStageComplex(",
        "__aicore__ inline float StageAbsFloat(",
        "__aicore__ inline bool StageIsFinite(",
        "__aicore__ inline float StageMaxFloat(",
        "__aicore__ inline float StageSqrtApprox(",
        "__aicore__ inline float StageComplexAbs(",
        "__aicore__ inline bool ComputeStageJacobiRotation(",
    )
    parts = [_extract_block(src, sig) for sig in signatures]
    joined = "\n\n".join(parts).replace("__aicore__ ", "")
    joined = joined.replace("__builtin_bit_cast(uint32_t, ", "HostBitCast<uint32_t>(")
    return joined.replace("__builtin_bit_cast(float, ", "HostBitCast<float>(")


DRIVER_HEAD = """
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {
constexpr float CHEEVJ_STAGE_BLOCK_JACOBI16_MIN_PIVOT = 1.0e-20f;
constexpr float CHEEVJ_STAGE_BLOCK_JACOBI16_MAX_FINITE = 3.402823466e38f;
constexpr float CHEEVJ_STAGE_BLOCK_JACOBI16_LARGE_TAU = 1.0e18f;

template <typename To, typename From>
inline To HostBitCast(const From& src) {
    To dst{};
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}

struct CheevjStageComplex32 {
    float real;
    float imag;
};
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckEdgePrimitives(float qnan, float inf) {
    int failures = 0;
    if (!std::isnan(StageMaxFloat(qnan, 1.0f)) || !std::isnan(StageMaxFloat(1.0f, qnan))) {
        std::printf("FAIL StageMaxFloat NaN propagation\n");
        ++failures;
    }
    if (!std::isinf(StageSqrtApprox(inf)) || StageSqrtApprox(inf) <= 0.0f) {
        std::printf("FAIL StageSqrtApprox(+Inf)=%g\n", StageSqrtApprox(inf));
        ++failures;
    }
    if (!std::isnan(StageSqrtApprox(qnan)) || StageSqrtApprox(-3.0f) != 0.0f) {
        std::printf("FAIL StageSqrtApprox edge\n");
        ++failures;
    }
    if (!std::isnan(StageComplexAbs(MakeStageComplex(qnan, 1.0f))) ||
        !std::isnan(StageComplexAbs(MakeStageComplex(1.0f, qnan))) ||
        !std::isinf(StageComplexAbs(MakeStageComplex(inf, 1.0f)))) {
        std::printf("FAIL StageComplexAbs NaN/Inf edge\n");
        ++failures;
    }
    return failures;
}

static int CheckRotationCases(float qnan, float inf) {
    struct RotCase {
        float app;
        float aqq;
        float apqR;
        float apqI;
        float tol;
        bool expectRotate;
        const char* name;
    };
    const RotCase cases[] = {
        {2.0f, 5.0f, 3.0f, 4.0f, 1.0e-6f, true, "normal_complex"},
        {1.0f, 2.0f, 2.0e19f, -1.5e19f, 1.0e10f, true, "huge_apq_sq_overflow"},
        {-1.0e38f, 1.0e38f, 2.0e38f, 2.0e38f, 1.0e20f, true, "near_flt_max_apq"},
        {-1.0e38f, 1.0e38f, 2.5e38f, 2.5e38f, 1.0e20f, false, "overflow_abspq_inf"},
        {-2.0e38f, 2.0e38f, 1.0e38f, 0.0f, 1.0e20f, true, "diag_diff_overflow"},
        {0.0f, 1.0e20f, 2.0e-3f, 0.0f, 1.0e-10f, true, "huge_tau_sq_overflow"},
        {1.0e-18f, 2.0e-18f, 3.0e-18f, 4.0e-18f, 1.0e-25f, true, "tiny_apq_underflow"},
        {1.0f, 1.0f, 1.0e-22f, 0.0f, 1.0e-25f, false, "below_min_pivot"},
        {qnan, 1.0f, 1.0f, 0.0f, 1.0e-6f, false, "nan_app"},
        {inf, 1.0f, 1.0f, 0.0f, 1.0e-6f, false, "inf_app"},
        {1.0f, 2.0f, qnan, 1.0f, 1.0e-6f, false, "nan_apq"},
    };
    int failures = 0;
    for (const auto& tc : cases) {
        float absPq = 0.0f, t = 0.0f, c = 1.0f;
        CheevjStageComplex32 s = MakeStageComplex(0.0f, 0.0f);
        bool ok = ComputeStageJacobiRotation(
            tc.app, tc.aqq, MakeStageComplex(tc.apqR, tc.apqI), tc.tol, absPq, t, c, s);
        if (ok != tc.expectRotate) {
            std::printf("FAIL %s: ok=%d expect=%d\n", tc.name, ok, tc.expectRotate);
            ++failures;
            continue;
        }
        if (std::isnan(tc.apqR) || std::isnan(tc.apqI)) {
            if (!std::isnan(absPq)) {
                std::printf("FAIL %s: expected absPq NaN\n", tc.name);
                ++failures;
            }
            continue;
        }
        if (!ok) {
            continue;
        }
        if (!std::isfinite(t) || !std::isfinite(c) || !std::isfinite(s.real) || !std::isfinite(s.imag)) {
            std::printf("FAIL %s: non-finite rotation outputs\n", tc.name);
            ++failures;
            continue;
        }
        long double unitarity = static_cast<long double>(c) * c +
                                static_cast<long double>(s.real) * s.real +
                                static_cast<long double>(s.imag) * s.imag;
        if (std::fabs(unitarity - 1.0L) > 1e-4L) {
            std::printf("FAIL %s: unitarity err=%Lg\n", tc.name, unitarity - 1.0L);
            ++failures;
        }
        long double refAbs = std::hypot(static_cast<long double>(tc.apqR), static_cast<long double>(tc.apqI));
        long double refTau = (static_cast<long double>(tc.aqq) - static_cast<long double>(tc.app)) / (2.0L * refAbs);
        long double refSign = refTau >= 0.0L ? 1.0L : -1.0L;
        long double refT = refSign / (std::fabs(refTau) + std::sqrt(1.0L + refTau * refTau));
        long double refC = 1.0L / std::sqrt(1.0L + refT * refT);
        long double refSR = (static_cast<long double>(tc.apqR) / refAbs) * refT * refC;
        long double refSI = (static_cast<long double>(tc.apqI) / refAbs) * refT * refC;
        if (std::fabs(static_cast<long double>(c) - refC) > 1e-4L ||
            std::hypot(static_cast<long double>(s.real) - refSR, static_cast<long double>(s.imag) - refSI) > 1e-4L) {
            std::printf("FAIL %s: mismatch c=%g exp=%Lg\n", tc.name, c, refC);
            ++failures;
        }
    }
    return failures;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    int failures = CheckEdgePrimitives(qnan, inf) + CheckRotationCases(qnan, inf);
    return failures == 0 ? 0 : 1;
}
"""


def test_stage_jacobi_common_uses_safe_helper():
    text = INC.read_text(encoding="utf-8")
    sec8_start = text.index("CHEEVJ_JACOBI_COMMON_SECTION == 8")
    sec8_end = text.index("#endif", sec8_start)
    sec8 = text[sec8_start:sec8_end]
    assert "ComputeStageJacobiRotation(" in sec8
    assert "(aqq - app) / (2.0f * absPq)" not in sec8
    assert "1.0f + tau * tau" not in sec8


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_stage16_rotation(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HPP.is_file() and INC.is_file(), "missing target stage Jacobi files"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cheevj_stage16_test"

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
