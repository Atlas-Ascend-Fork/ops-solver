# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for HouseholderQR_VEC::MakeHouseholder range guards."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "src/cgeqrf/kernel/householder_vec.hpp"
IMPL_HEADER = ROOT / "src/cgeqrf/kernel/householder_vec_impl.hpp"


def _brace_end(text, open_pos):
    depth = 0
    for idx in range(open_pos, len(text)):
        ch = text[idx]
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return idx + 1
    return -1


def _extract_block(text, signature):
    start = text.index(signature)
    brace_open = text.index("{", start)
    end = _brace_end(text, brace_open)
    if end < 0:
        raise AssertionError(f"unterminated block for {signature}")
    while end < len(text) and text[end] in " \t":
        end += 1
    if end < len(text) and text[end] == ";":
        end += 1
    return text[start:end]


def _build_host_source():
    text = HEADER.read_text(encoding="utf-8")
    impl = IMPL_HEADER.read_text(encoding="utf-8")
    struct_def = _extract_block(text, "struct Householder")
    nonfinite_fn = _extract_block(
        impl,
        "__aicore__ inline bool HouseholderQR_VEC::TryMakeNonFiniteHouseholder(Householder& h,",
    ).replace("HouseholderQR_VEC::", "")
    make_fn = _extract_block(
        impl,
        "__aicore__ inline void HouseholderQR_VEC::MakeHouseholder(Householder& h,",
    ).replace("HouseholderQR_VEC::", "")
    return "\n\n".join((struct_def, nonfinite_fn, make_fn)).replace("__aicore__ ", "")


DRIVER_HEAD = """
#include <cmath>
#include <cstdio>
#include <limits>

using std::sqrt;

namespace {
"""

DRIVER_TAIL = r"""
}  // namespace

int main() {
    struct TestCase {
        float x0r;
        float x0i;
        float norm2k;
        const char* name;
    };
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const TestCase cases[] = {
        {3.0f, 4.0f, 25.0f, "normal_complex"},
        {-3.0f, 4.0f, 25.0f, "negative_x0_real"},
        {0.0f, 0.0f, 0.0f, "zero_column"},
        {1.0e19f, 0.0f, 0.0f, "x0_sq_moderate_large"},
        {2.0e19f, 0.0f, 0.0f, "x0_sq_overflow"},
        {2.5e38f, 2.5e38f, 0.0f, "near_flt_max_x0"},
        {1.0e-23f, -2.0e-23f, 0.0f, "tiny_underflow_x0"},
        {1.0e-37f, 1.0e-37f, 0.0f, "extreme_tiny_x0"},
    };
    int failures = 0;
    for (const auto& tc : cases) {
        Householder h{};
        MakeHouseholder(h, tc.x0r, tc.x0i, tc.norm2k);
        if (tc.x0r == 0.0f && tc.x0i == 0.0f && tc.norm2k == 0.0f) {
            if (h.beta != 0.0f || h.tauReal != 0.0f || h.tauImag != 0.0f ||
                h.invReal != 0.0f || h.invImag != 0.0f) {
                std::printf("FAIL %s: expected zero struct\n", tc.name);
                ++failures;
            }
            continue;
        }
        long double x0Norm = std::hypot(static_cast<long double>(tc.x0r), static_cast<long double>(tc.x0i));
        long double tailNorm = tc.norm2k > 0.0f ? std::sqrt(static_cast<long double>(tc.norm2k)) : 0.0L;
        long double norm = x0Norm >= tailNorm ? x0Norm : tailNorm;
        long double expBeta = norm * (tc.x0r >= 0.0f ? -1.0L : 1.0L);
        long double v0r = static_cast<long double>(tc.x0r) - expBeta;
        long double v0i = static_cast<long double>(tc.x0i);
        long double v02 = v0r * v0r + v0i * v0i;
        long double expInvR = v0r / v02;
        long double expInvI = -v0i / v02;
        long double expTauR = -v0r / expBeta;
        long double expTauI = -v0i / expBeta;

        if (!std::isfinite(h.tauReal) || !std::isfinite(h.tauImag) ||
            !std::isfinite(h.invReal) || !std::isfinite(h.invImag)) {
            std::printf("FAIL %s: non-finite outputs\n", tc.name);
            ++failures;
            continue;
        }
        long double invMag = std::hypot(expInvR, expInvI);
        long double invErr = std::hypot(static_cast<long double>(h.invReal) - expInvR,
                                        static_cast<long double>(h.invImag) - expInvI);
        long double tauErr = std::hypot(static_cast<long double>(h.tauReal) - expTauR,
                                        static_cast<long double>(h.tauImag) - expTauI);
        if (tauErr > 1e-5L || invErr > 1e-5L * invMag) {
            std::printf("FAIL %s: mismatch invErr=%Lg tauErr=%Lg\n", tc.name, invErr, tauErr);
            ++failures;
        }
    }
    Householder nanH{};
    MakeHouseholder(nanH, qnan, 0.0f, 1.0f);
    if (!std::isnan(nanH.beta) || !std::isnan(nanH.tauReal) || !std::isnan(nanH.invReal)) {
        std::printf("FAIL nan_x0: expected NaN propagation\n");
        ++failures;
    }
    Householder nanNorm{};
    MakeHouseholder(nanNorm, 1.0f, 0.0f, qnan);
    if (!std::isnan(nanNorm.beta) || !std::isnan(nanNorm.tauReal) || !std::isnan(nanNorm.invReal)) {
        std::printf("FAIL nan_norm2k: expected NaN propagation\n");
        ++failures;
    }
    Householder infH{};
    MakeHouseholder(infH, 1.0f, 0.0f, inf);
    if (!std::isinf(infH.beta) || infH.tauReal != 1.0f || infH.tauImag != 0.0f ||
        infH.invReal != 0.0f || infH.invImag != 0.0f) {
        std::printf("FAIL inf_norm2k: unexpected limit values\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_cgeqrf_call_sites_pass_norm2k_without_unscaled_square():
    impl = IMPL_HEADER.read_text(encoding="utf-8")
    for fn_name in ("FactorColumnHead", "FactorColumnPeer"):
        block = _extract_block(impl, f"HouseholderQR_VEC::{fn_name}(")
        assert "MakeHouseholder(h, x0Real, x0Imag, norm2k);" in block
        assert "x0Real * x0Real + x0Imag * x0Imag" not in block


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cgeqrf_make_householder_range(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HEADER.is_file(), f"missing target header: {HEADER}"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cgeqrf_hh_test"

    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
