# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for QrCore::LarfgScaled numerical range guards."""

from pathlib import Path
import shutil
import subprocess

import pytest

from common.cpp_source import compile_driver


ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "src/sgeqrf/kernel/householder.hpp"
MIX_HEADER = ROOT / "src/sgeqrf/kernel/geqrf_mix.hpp"

DRIVER = r"""
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "src/sgeqrf/kernel/householder.hpp"

namespace {

struct RefResult {
    long double beta;
    long double tau;
    std::vector<long double> v2;
};

RefResult ReferenceLarfg(int n, long double alpha, const std::vector<float>& x2) {
    RefResult out{};
    out.v2.resize(x2.size(), 0.0L);
    if (n <= 1) {
        out.beta = alpha;
        out.tau = 0.0L;
        return out;
    }
    long double cmax = alpha < 0.0L ? -alpha : alpha;
    for (float val : x2) {
        long double av = val < 0.0f ? -static_cast<long double>(val) : static_cast<long double>(val);
        if (av > cmax) {
            cmax = av;
        }
    }
    if (cmax == 0.0L) {
        out.beta = alpha;
        out.tau = 0.0L;
        return out;
    }
    long double d = alpha / cmax;
    long double s2 = d * d;
    bool anyBelow = false;
    for (float val : x2) {
        if (val != 0.0f) {
            anyBelow = true;
        }
        long double e = static_cast<long double>(val) / cmax;
        s2 += e * e;
    }
    if (!anyBelow) {
        out.beta = alpha;
        out.tau = 0.0L;
        return out;
    }
    long double sq = std::sqrt(s2);
    long double betaUnit = (d >= 0.0L) ? -sq : sq;
    out.beta = cmax * betaUnit;
    out.tau = (betaUnit - d) / betaUnit;
    long double denUnit = d - betaUnit;
    for (size_t i = 0; i < x2.size(); ++i) {
        out.v2[i] = (static_cast<long double>(x2[i]) / cmax) / denUnit;
    }
    return out;
}

int CheckCase(const char* name, float alphaIn, std::vector<float> x2In) {
    const int n = static_cast<int>(x2In.size()) + 1;
    std::vector<float> orig = x2In;
    float alpha = alphaIn;
    float tau = -1.0f;
    QrCore::Larfg(n, alpha, x2In.empty() ? nullptr : x2In.data(), tau);

    RefResult ref = ReferenceLarfg(n, static_cast<long double>(alphaIn), orig);
    if (!std::isfinite(tau)) {
        std::printf("FAIL %s: non-finite tau=%g\n", name, tau);
        return 1;
    }
    long double tauTol = 1e-5L * (ref.tau < 0 ? -ref.tau : ref.tau) + 1e-6L;
    if (std::fabs(static_cast<long double>(tau) - ref.tau) > tauTol) {
        std::printf("FAIL %s: tau got=%g exp=%Lg\n", name, tau, ref.tau);
        return 1;
    }
    for (size_t i = 0; i < x2In.size(); ++i) {
        if (!std::isfinite(x2In[i])) {
            std::printf("FAIL %s: non-finite v2[%zu]=%g\n", name, i, x2In[i]);
            return 1;
        }
        long double vTol = 1e-5L * std::fabs(ref.v2[i]) + 1e-6L;
        if (std::fabs(static_cast<long double>(x2In[i]) - ref.v2[i]) > vTol) {
            std::printf("FAIL %s: v2[%zu] got=%g exp=%Lg\n", name, i, x2In[i], ref.v2[i]);
            return 1;
        }
    }
    if (std::isfinite(static_cast<float>(ref.beta))) {
        if (!std::isfinite(alpha)) {
            std::printf("FAIL %s: expected finite alpha=%Lg, got=%g\n", name, ref.beta, alpha);
            return 1;
        }
        long double aTol = 1e-5L * std::fabs(ref.beta) + 1e-44L;
        if (std::fabs(static_cast<long double>(alpha) - ref.beta) > aTol) {
            std::printf("FAIL %s: alpha got=%g exp=%Lg\n", name, alpha, ref.beta);
            return 1;
        }
    } else if (ref.beta < 0 ? !(std::isinf(alpha) && alpha < 0) : !(std::isinf(alpha) && alpha > 0)) {
        std::printf("FAIL %s: expected signed Inf alpha=%Lg, got=%g\n", name, ref.beta, alpha);
        return 1;
    }
    return 0;
}

int CheckNanCase(const char* name, float alphaIn, std::vector<float> x2In) {
    const int n = static_cast<int>(x2In.size()) + 1;
    float alpha = alphaIn;
    float tau = 0.0f;
    QrCore::Larfg(n, alpha, x2In.data(), tau);
    if (!std::isnan(alpha) || !std::isnan(tau)) {
        std::printf("FAIL %s: expected NaN propagation, got alpha=%g tau=%g\n", name, alpha, tau);
        return 1;
    }
    return 0;
}

int CheckNanZeroTailCase(float alphaIn) {
    float alpha = alphaIn;
    float x2[2] = {0.0f, 0.0f};
    float tau = -1.0f;
    QrCore::Larfg(3, alpha, x2, tau);
    if (tau != 0.0f || x2[0] != 0.0f || x2[1] != 0.0f) {
        std::printf("FAIL nan_alpha_zero_tail: expected tau=0 and untouched tail, got tau=%g\n", tau);
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    int failures = 0;
    failures += CheckCase("n1_scalar", 3.5f, {});
    failures += CheckCase("normal_vec", 3.0f, {4.0f});
    failures += CheckCase("negative_alpha", -2.0f, {1.0f, 2.0f});
    failures += CheckCase("zero_tail", 5.0f, {0.0f, 0.0f});
    failures += CheckCase("finite_beta_den_overflow", 2.0e38f, {1.0e38f});
    failures += CheckCase("near_flt_max_beta_overflow", 2.5e38f, {2.5e38f});
    failures += CheckCase("tiny_normal_underflow", 1.0e-23f, {1.0e-23f, 2.0e-23f});
    failures += CheckCase("subnormal_zero_alpha", 0.0f, {1.0e-40f});
    failures += CheckCase("subnormal_both", 1.0e-40f, {1.0e-40f});
    failures += CheckNanZeroTailCase(qnan);
    failures += CheckNanCase("nan_alpha_nonzero_tail", qnan, {1.0f});
    failures += CheckNanCase("nan_tail", 1.0f, {qnan});

    // PREC-1: verify shared constants and upper den = norm2 + diag * alpha overflow case
    // (diag = 1.7e19, tail = 3.3e18 => norm2 ~= 3.0e38, 2*norm2 would overflow FLT_MAX if usable <= 3.0e38f)
    static_assert(QrCore::SGEQRF_NORM2_SAFE_MIN == 0x1p-120f, "shared min norm2 must match 2^-120");
    static_assert(QrCore::SGEQRF_NORM2_SAFE_MAX <= 1.7e38f, "shared max norm2 must keep 2*norm2 < FLT_MAX");
    failures += CheckCase("prec1_upper_den_overflow", 1.7e19f, {3.3e18f});
    {
        const float diag = 1.7e19f;
        const float tail = 3.3e18f;
        const float norm2 = diag * diag + tail * tail;
        const bool usable = (norm2 >= QrCore::SGEQRF_NORM2_SAFE_MIN) && (norm2 <= QrCore::SGEQRF_NORM2_SAFE_MAX);
        if (usable) {
            std::printf("FAIL prec1_gate_upper: norm2=%g should route to scaled path\n", norm2);
            ++failures;
        }
        const float subNorm2 = 1.0e-40f;
        const bool subUsable =
            (subNorm2 >= QrCore::SGEQRF_NORM2_SAFE_MIN) && (subNorm2 <= QrCore::SGEQRF_NORM2_SAFE_MAX);
        if (subUsable) {
            std::printf("FAIL subnormal_gate_lower: norm2=%g should route to scaled path\n", subNorm2);
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_sgeqrf_larfg_scaled_overflow_and_subnormal(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HEADER.is_file(), f"missing target header: {HEADER}"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "sgeqrf_larfg_test"

    compiled = compile_driver(compiler, driver, binary, optimization, (ROOT,))
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr


def test_sgeqrf_mix_guards_subnormal_norm2():
    source = MIX_HEADER.read_text(encoding="utf-8")
    assert "(norm2 >= 0.0f) && (norm2 <= 3.0e38f)" not in source
    assert "QrCore::SGEQRF_NORM2_SAFE_MIN" in source
    assert "QrCore::SGEQRF_NORM2_SAFE_MAX" in source
