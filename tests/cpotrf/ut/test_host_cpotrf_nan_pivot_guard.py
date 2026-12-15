# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for cpotrf NaN diagonal pivot guards."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src/cpotrf/arch35/cholesky_factor.cpp"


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
    text = SOURCE.read_text(encoding="utf-8")
    small_sig = (
        "template <bool COMPENSATED, bool UPPER>\n"
        "__simt_callee__ inline int FactorSmallPivot("
    )
    diag_sig = (
        "template <int WIDTH, int VF_THREADS>\n"
        "__simt_vf__ __aicore__ __launch_bounds__(VF_THREADS) void FactorDiagonalVF("
    )
    small_fn = _extract_block(text, small_sig)
    diag_vf = _extract_block(text, diag_sig)
    for marker in ("__simt_callee__ ", "__simt_vf__ ", "__aicore__ ", "__launch_bounds__(VF_THREADS) ", "__gm__ "):
        small_fn = small_fn.replace(marker, "")
        diag_vf = diag_vf.replace(marker, "")
    return small_fn + "\n\n" + diag_vf


DRIVER_HEAD = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

constexpr int FACTOR_STRIP = 8;
constexpr int WARP_SIZE = 32;
constexpr float FINITE_ROOT_BOUND = 1.0e18f;

struct aclsolverFloatComplex {
    float real;
    float imag;
};

struct FloatPair {
    float high;
    float low;
};

struct Dim3Stub {
    int x = 0;
};
Dim3Stub blockIdx{0};
Dim3Stub threadIdx{0};
Dim3Stub gridDim{1};

inline float g_shflOriginal = 0.0f;
inline float g_shflCorrected = 0.0f;
inline aclsolverFloatComplex g_diagCell{0.0f, 0.0f};
inline int g_shflCall = 0;

inline float asc_shfl(float, int) {
    float out = (g_shflCall % 2 == 0) ? g_shflOriginal : g_shflCorrected;
    ++g_shflCall;
    return out;
}

inline aclsolverFloatComplex ReadLower(const aclsolverFloatComplex*, int, int r, int c, bool) {
    return (r == 0 && c == 0) ? g_diagCell : aclsolverFloatComplex{0.0f, 0.0f};
}

inline float RefineScalarRoot(float pivot, float& inverse) {
    float root = std::sqrt(pivot);
    inverse = root > 0.0f ? 1.0f / root : INFINITY;
    return root;
}

template <bool COMPENSATED, bool UPPER>
inline void NormalizeSmallColumn(
    aclsolverFloatComplex*, aclsolverFloatComplex*, int, int, int, int, int, int, int, int,
    float, float, float, float (&)[FACTOR_STRIP], float (&)[FACTOR_STRIP],
    aclsolverFloatComplex&, FloatPair&) {}

template <bool COMPENSATED>
inline void UpdateSmallStrip(
    int, int, int, int, int, int, float (&)[FACTOR_STRIP], float (&)[FACTOR_STRIP],
    aclsolverFloatComplex) {}

template <int WIDTH>
inline void NormalizeDiagonalColumn(
    aclsolverFloatComplex*, aclsolverFloatComplex*, int, int, int, int, int, int, int, bool,
    float, float, float, float (&)[WIDTH], float (&)[WIDTH],
    aclsolverFloatComplex&, FloatPair&) {}

template <int WIDTH>
inline void UpdateDiagonalTrailing(
    int, int, int, int, aclsolverFloatComplex*, float (&)[WIDTH], float (&)[WIDTH],
    aclsolverFloatComplex) {}
"""

DRIVER_TAIL = r"""
}  // namespace

int main() {
    struct PivotCase {
        float original;
        float corrected;
        bool expectFail;
        const char* name;
    };
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const PivotCase cases[] = {
        {4.0f, 4.0f, false, "positive_4"},
        {1.0e-20f, 1.0e-20f, false, "positive_tiny"},
        {1.0e20f, 1.0e20f, false, "positive_large_uncorrected"},
        {0.0f, 0.0f, true, "zero_pivot"},
        {-0.0f, -0.0f, true, "neg_zero_pivot"},
        {-1.0f, -1.0f, true, "negative_pivot"},
        {-inf, -inf, true, "neg_inf_pivot"},
        {qnan, qnan, true, "nan_both"},
        {4.0f, qnan, true, "nan_corrected"},
        {qnan, 4.0f, true, "nan_original_bypass_corrected"},
    };
    int failures = 0;
    for (const auto& tc : cases) {
        float re[FACTOR_STRIP] = {tc.original};
        float im[FACTOR_STRIP] = {};
        aclsolverFloatComplex firstLow{0.0f, 0.0f};
        FloatPair diagState{tc.corrected, 0.0f};

        g_shflOriginal = tc.original;
        g_shflCorrected = tc.corrected;
        g_shflCall = 0;
        int smallFail = FactorSmallPivot<false, false>(
            nullptr, nullptr, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, re, im, firstLow, diagState);
        bool gotSmallFail = (smallFail != 0);
        if (gotSmallFail != tc.expectFail) {
            std::printf("FAIL FactorSmallPivot %s: fail=%d expect=%d\n", tc.name, smallFail, tc.expectFail);
            ++failures;
        }

        g_diagCell = {tc.original, 0.0f};
        g_shflOriginal = tc.original;
        g_shflCorrected = tc.corrected;
        g_shflCall = 0;
        int info = -1;
        FactorDiagonalVF<1, 32>(nullptr, nullptr, 1, 1, false, &info, 1, 0, nullptr, 1);
        bool gotDiagFail = (info != 0);
        if (gotDiagFail != tc.expectFail) {
            std::printf("FAIL FactorDiagonalVF %s: info=%d expectFail=%d\n", tc.name, info, tc.expectFail);
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_simd_pivot_predicates_use_gt_not_le():
    text = SOURCE.read_text(encoding="utf-8")
    for fn_name in ("WholeNormalizeColumn(", "FactorLowerVF("):
        block = _extract_block(text, fn_name)
        assert "CMPMODE::GT>(positive, pivot, 0.0f" in block
        assert "Not(bad, positive" in block
        assert "CMPMODE::LE>(bad, pivot, 0.0f" not in block


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cpotrf_nan_pivot_guard(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert SOURCE.is_file(), f"missing target source: {SOURCE}"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cpotrf_nan_pivot_test"

    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
