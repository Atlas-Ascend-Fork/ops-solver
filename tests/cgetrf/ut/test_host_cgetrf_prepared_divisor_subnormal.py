# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for PrepareDivisor/PreparedDivide subnormal divisor prescaling."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
KERNEL_HPP = ROOT / "src/utils/complex_solver_kernel.hpp"
REG_HPP = ROOT / "src/utils/complex_solver_register.hpp"
CGETRF_CPP = ROOT / "src/cgetrf/cgetrf_kernel.cpp"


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


def _clean(snippet):
    return snippet.replace("__simt_callee__ ", "").replace("__aicore__ ", "")


def _extract_tiny_pivot_constants(kernel):
    lines = [
        line.strip()
        for line in kernel.splitlines()
        if "TINY_PIVOT_SCALE" in line and "constexpr" in line
    ]
    assert any("TINY_PIVOT_SCALE_EXP" in line for line in lines)
    assert any("TINY_PIVOT_SCALE " in line for line in lines)
    return lines


def _build_host_source():
    kernel = KERNEL_HPP.read_text(encoding="utf-8")
    reg = REG_HPP.read_text(encoding="utf-8")
    cgetrf = CGETRF_CPP.read_text(encoding="utf-8")
    parts = [
        _extract_block(kernel, "__simt_callee__ __aicore__ inline float Abs("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline bool Zero("),
        *_extract_tiny_pivot_constants(kernel),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline bool TinyPivot("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline aclFloatComplex ScalePivotOperand("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline float Quotient("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline float ScaledQuotient("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline bool NeedsScaledNumerator("),
        _extract_block(reg, "struct PreparedDivisor") + ";",
        _extract_block(reg, "__simt_callee__ __aicore__ inline PreparedDivisor PrepareDivisor("),
        _extract_block(reg, "__simt_callee__ __aicore__ inline float PreparedQuotient("),
        _extract_block(reg, "__simt_callee__ __aicore__ inline aclFloatComplex PreparedDivide("),
        _extract_block(cgetrf, "__simt_callee__ __aicore__ inline aclFloatComplex NormalizeCachedValue("),
    ]
    return "\n\n".join(_clean(p) for p in parts)


DRIVER_HEAD = r"""
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>

struct aclFloatComplex {
    float real;
    float imag;
};

namespace {
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckSubnormalMeta(aclFloatComplex b, const char* name) {
    const auto d = PrepareDivisor(b);
    if (d.prescaled != 1 || !(d.scale >= 0x1p-126f) || !std::isfinite(d.reciprocal)) {
        std::printf("FAIL meta %s: prescaled=%d scale=%a recip=%a\n", name, d.prescaled, d.scale, d.reciprocal);
        return 1;
    }
    return 0;
}

static int CheckDiv(aclFloatComplex a, aclFloatComplex b, const char* name) {
    const auto d = PrepareDivisor(b);
    const auto got = PreparedDivide(a, d);
    const std::complex<long double> ca(a.real, a.imag);
    const std::complex<long double> cb(b.real, b.imag);
    const auto exp = ca / cb;
    if (!std::isfinite(got.real) || !std::isfinite(got.imag)) {
        std::printf("FAIL %s: non-finite (%g,%g)\n", name, got.real, got.imag);
        return 1;
    }
    const long double mag = std::abs(exp);
    const long double tol = 1e-5L * mag + 1e-36L;
    const long double err = std::hypot(static_cast<long double>(got.real) - exp.real(),
                                       static_cast<long double>(got.imag) - exp.imag());
    if (err > tol) {
        std::printf("FAIL %s: got=(%g,%g) exp=(%Lg,%Lg)\n", name, got.real, got.imag, exp.real(), exp.imag());
        return 1;
    }
    return 0;
}

static bool ScalarMatches(float got, float ref) {
    if (std::isnan(ref)) return std::isnan(got);
    if (std::isinf(ref)) return std::isinf(got) && std::signbit(got) == std::signbit(ref);
    return got == ref;
}

static int CheckNormalizeCached(aclFloatComplex a, aclFloatComplex b, bool expectPrescaled, const char* name) {
    const auto d = PrepareDivisor(b);
    const float invScale = d.scale >= 0x1p-126f ? 1.0f / d.scale : 0.0f;
    if (expectPrescaled && (d.prescaled != 1 || invScale == 0.0f)) {
        std::printf("FAIL cached_meta %s: prescaled=%d invScale=%a\n", name, d.prescaled, invScale);
        return 1;
    }
    const auto got = NormalizeCachedValue(a, d, invScale);
    const auto ref = PreparedDivide(a, d);
    if (!ScalarMatches(got.real, ref.real) || !ScalarMatches(got.imag, ref.imag)) {
        std::printf("FAIL cached_match %s: got=(%a,%a) ref=(%a,%a)\n", name, got.real, got.imag, ref.real, ref.imag);
        return 1;
    }
    if (std::isfinite(ref.real) && std::isfinite(ref.imag)) {
        const std::complex<long double> ca(a.real, a.imag);
        const std::complex<long double> cb(b.real, b.imag);
        const auto exp = ca / cb;
        const long double tol = 1e-5L * std::abs(exp) + 1e-36L;
        const long double err = std::hypot(static_cast<long double>(got.real) - exp.real(),
                                           static_cast<long double>(got.imag) - exp.imag());
        if (err > tol) {
            std::printf("FAIL cached_acc %s: got=(%g,%g) exp=(%Lg,%Lg)\n", name, got.real, got.imag, exp.real(),
                        exp.imag());
            return 1;
        }
    }
    return 0;
}

int main() {
    int failures = 0;
    failures += CheckSubnormalMeta({0x1p-130f, 0.0f}, "sub_real");
    failures += CheckSubnormalMeta({0x1p-149f, 0.0f}, "min_sub");
    failures += CheckSubnormalMeta({0x1p-130f, -0x1p-131f}, "sub_complex");
    failures += CheckSubnormalMeta({0.0f, 0x1p-140f}, "sub_imag");

    failures += CheckDiv({0x1p-130f, 0.0f}, {0x1p-130f, 0.0f}, "sub_div_sub_eq");
    failures += CheckDiv({0x1p-131f, 0x1p-130f}, {0x1p-130f, -0x1p-131f}, "sub_div_sub_rot");
    failures += CheckDiv({0x1p-120f, 0.0f}, {0x1p-130f, 0.0f}, "normal_div_sub");
    failures += CheckDiv({0.0f, 0.0f}, {0x1p-130f, 0.0f}, "zero_div_sub");
    failures += CheckDiv({3.0f, -1.0f}, {2.0f, 1.0f}, "normal_div_normal");

    failures += CheckNormalizeCached({0x1p-130f, 0.0f}, {0x1p-130f, 0.0f}, true, "cached_sub_eq");
    failures += CheckNormalizeCached({0x1p-149f, 0.0f}, {0x1p-149f, 0.0f}, true, "cached_min_sub");
    failures += CheckNormalizeCached({0x1p-131f, 0x1p-130f}, {0x1p-130f, -0x1p-131f}, true, "cached_sub_rot");
    failures += CheckNormalizeCached({0x1p-120f, 0.0f}, {0x1p-130f, 0.0f}, true, "cached_normal_over_sub");
    failures += CheckNormalizeCached({0x1p100f, 0x1p-50f}, {0x1p-130f, 0.0f}, true, "cached_mixed_over_sub");
    failures += CheckNormalizeCached({3.0f, -1.0f}, {2.0f, 1.0f}, false, "cached_normal");
    failures += CheckNormalizeCached({1.0f, 2.0f}, {0.0f, 0.0f}, false, "cached_zero");

    const auto normDiv = PrepareDivisor({2.0f, 1.0f});
    if (normDiv.prescaled != 0) {
        std::printf("FAIL normal prescaled=%d\n", normDiv.prescaled);
        ++failures;
    }

    const auto hugeOverSub = PreparedDivide({0x1p110f, 0.0f}, PrepareDivisor({0x1p-130f, 0.0f}));
    if (!std::isinf(hugeOverSub.real) || std::signbit(hugeOverSub.real) || std::isnan(hugeOverSub.imag)) {
        std::printf("FAIL huge_over_sub: got=(%g,%g)\n", hugeOverSub.real, hugeOverSub.imag);
        ++failures;
    }

    const auto mixed = PreparedDivide({0x1p100f, 0x1p-50f}, PrepareDivisor({0x1p-130f, 0.0f}));
    if (!std::isinf(mixed.real) || std::signbit(mixed.real) ||
        !std::isfinite(mixed.imag) || std::fabs(mixed.imag - 0x1p80f) > 1e-5f * 0x1p80f) {
        std::printf("FAIL mixed_scale_sub: got=(%g,%g) exp_im=%g\n", mixed.real, mixed.imag, 0x1p80f);
        ++failures;
    }

    const auto zeroDiv = PreparedDivide({1.0f, 2.0f}, PrepareDivisor({0.0f, 0.0f}));
    if (!std::isnan(zeroDiv.real) || !std::isnan(zeroDiv.imag)) {
        std::printf("FAIL zero_div: got=(%g,%g)\n", zeroDiv.real, zeroDiv.imag);
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_broadcast_divisor_shuffles_prescaled():
    reg = REG_HPP.read_text(encoding="utf-8")
    fn = _extract_block(reg, "__simt_callee__ __aicore__ inline PreparedDivisor BroadcastDivisor(")
    assert "asc_shfl(divisor.prescaled, column, Width)" in fn


def test_shared_tiny_pivot_scale_constant():
    kernel = KERNEL_HPP.read_text(encoding="utf-8")
    reg = REG_HPP.read_text(encoding="utf-8")
    assert "constexpr int TINY_PIVOT_SCALE_EXP = 24;" in kernel
    assert "TINY_PIVOT_SCALE_EXP" in reg
    assert ", 24)" not in _extract_block(reg, "__simt_callee__ __aicore__ inline aclFloatComplex PreparedDivide(")


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_prepared_divisor_subnormal(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "prepared_divisor_subnormal_test"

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
