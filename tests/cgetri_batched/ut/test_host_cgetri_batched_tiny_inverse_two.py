# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for TinyInverseTwo off-diagonal overflow/underflow avoidance."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
KERNEL_HPP = ROOT / "src/utils/complex_solver_kernel.hpp"
REG_HPP = ROOT / "src/utils/complex_solver_register.hpp"
TINY_HPP = ROOT / "src/utils/complex_solver_tiny.hpp"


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
    return (
        snippet.replace("__simt_callee__ ", "")
        .replace("__aicore__ ", "")
        .replace("__attribute__((always_inline)) ", "")
    )


def _extract_tiny_pivot_constants(kernel):
    return [
        line.strip()
        for line in kernel.splitlines()
        if "TINY_PIVOT_SCALE" in line and "constexpr" in line
    ]


def _build_host_source():
    kernel = KERNEL_HPP.read_text(encoding="utf-8")
    reg = REG_HPP.read_text(encoding="utf-8")
    tiny = TINY_HPP.read_text(encoding="utf-8")
    parts = [
        _extract_block(kernel, "__simt_callee__ __aicore__ inline float Abs("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline aclFloatComplex SubMul("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline bool Zero("),
        *_extract_tiny_pivot_constants(kernel),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline bool TinyPivot("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline aclFloatComplex ScalePivotOperand("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline float Quotient("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline float ScaledQuotient("),
        _extract_block(kernel, "__simt_callee__ __aicore__ inline bool NeedsScaledNumerator("),
        _extract_block(reg, "template <int Order>\nstruct RegisterMatrix") + ";",
        _extract_block(reg, "struct PreparedDivisor") + ";",
        _extract_block(reg, "__simt_callee__ __aicore__ inline PreparedDivisor PrepareDivisor("),
        _extract_block(reg, "__simt_callee__ __aicore__ inline float PreparedQuotient("),
        _extract_block(reg, "__simt_callee__ __aicore__ inline aclFloatComplex PreparedDivide("),
        _extract_block(tiny, "__simt_callee__ __aicore__ inline bool IsFiniteComplex("),
        _extract_block(tiny, "__simt_callee__ __aicore__ inline aclFloatComplex ComputeTinyUpperInverseOffDiag("),
        _extract_block(tiny, "__simt_callee__ __aicore__ inline void TinyInverseTwo("),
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

static int CheckClose(aclFloatComplex got, std::complex<long double> expected, const char* name) {
    if (!std::isfinite(got.real) || !std::isfinite(got.imag)) {
        std::printf("FAIL %s: non-finite got=(%g,%g)\n", name, got.real, got.imag);
        return 1;
    }
    const long double mag = std::abs(expected);
    const long double tol = 1e-4L * mag + 1e-36L;
    const long double err = std::hypot(static_cast<long double>(got.real) - expected.real(),
                                       static_cast<long double>(got.imag) - expected.imag());
    if (err > tol) {
        std::printf("FAIL %s: got=(%g,%g) expect=(%Lg,%Lg) err=%Lg\n",
                    name, got.real, got.imag, expected.real(), expected.imag(), err);
        return 1;
    }
    return 0;
}

static int CheckCase(aclFloatComplex upper, aclFloatComplex u00, aclFloatComplex u11, const char* name) {
    const auto got = ComputeTinyUpperInverseOffDiag(upper, u00, u11, PrepareDivisor(u00), PrepareDivisor(u11));
    const std::complex<long double> cu(upper.real, upper.imag);
    const std::complex<long double> c0(u00.real, u00.imag);
    const std::complex<long double> c1(u11.real, u11.imag);
    return CheckClose(got, -cu / (c0 * c1), name);
}

static int CheckTinyInverseTwoFull(aclFloatComplex u00, aclFloatComplex lower, aclFloatComplex upper,
                                   aclFloatComplex u11, const char* name) {
    RegisterMatrix<4> mat;
    mat.Set(0, u00);
    mat.Set(1, lower);
    mat.Set(2, upper);
    mat.Set(3, u11);
    TinyInverseTwo(mat);
    const std::complex<long double> c00(u00.real, u00.imag);
    const std::complex<long double> cl(lower.real, lower.imag);
    const std::complex<long double> cu(upper.real, upper.imag);
    const std::complex<long double> c11(u11.real, u11.imag);
    const auto expFirst = 1.0L / c00;
    const auto expLast = 1.0L / c11;
    const auto expUpper = -cu / (c00 * c11);
    int failures = 0;
    failures += CheckClose(mat.Get(0), expFirst - expUpper * cl, name);
    failures += CheckClose(mat.Get(1), -expLast * cl, name);
    failures += CheckClose(mat.Get(2), expUpper, name);
    failures += CheckClose(mat.Get(3), expLast, name);
    return failures;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    int failures = 0;
    failures += CheckCase({3.0f, -1.0f}, {2.0f, 1.0f}, {4.0f, -2.0f}, "normal");
    failures += CheckCase({0.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}, "zero_upper");
    failures += CheckCase({1.0e20f, 0.0f}, {1.0e-20f, 0.0f}, {1.0e20f, 0.0f}, "overflow_avoid_a");
    failures += CheckCase({1.0e20f, 0.0f}, {1.0e20f, 0.0f}, {1.0e-20f, 0.0f}, "overflow_avoid_b");
    failures += CheckCase({1.0e20f, 1.0e20f}, {0.0f, 1.0e-20f}, {1.0e20f, 0.0f}, "overflow_avoid_imag");
    failures += CheckCase({1.0e-25f, 0.0f}, {1.0e25f, 0.0f}, {1.0e-25f, 0.0f}, "underflow_avoid_a");
    failures += CheckCase({1.0e-25f, 0.0f}, {1.0e-25f, 0.0f}, {1.0e25f, 0.0f}, "underflow_avoid_b");
    failures += CheckCase({1.0e35f, 0.0f}, {1.0e20f, 0.0f}, {1.0e20f, 0.0f}, "both_large");
    failures += CheckCase({1.0e-35f, 0.0f}, {1.0e-20f, 0.0f}, {1.0e-20f, 0.0f}, "both_small");
    failures += CheckCase({0.5f, 0.0f}, {1.0e-39f, 0.0f}, {1.0e35f, 0.0f}, "asymmetric_sub_huge_a");
    failures += CheckCase({0.5f, 0.0f}, {1.0e35f, 0.0f}, {1.0e-39f, 0.0f}, "asymmetric_sub_huge_b");
    const float t = 0x1p-126f;
    failures += CheckCase({28.0f * t, (44.0f - 0x1p-18f) * t}, {2.0f * t, t}, {4.0f * t, 4.0f * t},
                          "rounding_overflow_fallback");
    const auto nanA = ComputeTinyUpperInverseOffDiag(
        {qnan, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}, PrepareDivisor({1.0f, 0.0f}), PrepareDivisor({1.0f, 0.0f}));
    const auto nanB = ComputeTinyUpperInverseOffDiag(
        {1.0f, 0.0f}, {qnan, 0.0f}, {1.0f, 0.0f}, PrepareDivisor({qnan, 0.0f}), PrepareDivisor({1.0f, 0.0f}));
    const auto nanC = ComputeTinyUpperInverseOffDiag(
        {1.0f, 0.0f}, {1.0f, 0.0f}, {qnan, 0.0f}, PrepareDivisor({1.0f, 0.0f}), PrepareDivisor({qnan, 0.0f}));
    if (!std::isnan(nanA.real) && !std::isnan(nanA.imag)) {
        std::printf("FAIL nan_upper\n");
        ++failures;
    }
    if (!std::isnan(nanB.real) && !std::isnan(nanB.imag)) {
        std::printf("FAIL nan_u00\n");
        ++failures;
    }
    if (!std::isnan(nanC.real) && !std::isnan(nanC.imag)) {
        std::printf("FAIL nan_u11\n");
        ++failures;
    }
    const auto infUpper = ComputeTinyUpperInverseOffDiag(
        {inf, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}, PrepareDivisor({1.0f, 0.0f}), PrepareDivisor({1.0f, 0.0f}));
    const auto infU00 = ComputeTinyUpperInverseOffDiag(
        {1.0f, 0.0f}, {inf, 0.0f}, {1.0f, 0.0f}, PrepareDivisor({inf, 0.0f}), PrepareDivisor({1.0f, 0.0f}));
    const auto infU11 = ComputeTinyUpperInverseOffDiag(
        {1.0f, 0.0f}, {1.0f, 0.0f}, {-inf, 0.0f}, PrepareDivisor({1.0f, 0.0f}), PrepareDivisor({-inf, 0.0f}));
    if (IsFiniteComplex(infUpper) || IsFiniteComplex(infU00) || IsFiniteComplex(infU11)) {
        std::printf("FAIL inf_input_short_circuit\n");
        ++failures;
    }
    // Zero lower with overflowing last: neither Set(0) nor Set(1) may turn into NaN.
    RegisterMatrix<4> matLastInf;
    matLastInf.Set(0, {1.0e35f, 0.0f});
    matLastInf.Set(1, {0.0f, 0.0f});
    matLastInf.Set(2, {0.5f, 0.0f});
    matLastInf.Set(3, {1.0e-39f, 0.0f});
    TinyInverseTwo(matLastInf);
    failures += CheckClose(matLastInf.Get(0), {1.0e-35L, 0.0L}, "zero_lower_last_inf_00");
    if (matLastInf.Get(1).real != 0.0f || matLastInf.Get(1).imag != 0.0f) {
        std::printf("FAIL zero_lower_last_inf_10: (%g,%g)\n", matLastInf.Get(1).real, matLastInf.Get(1).imag);
        ++failures;
    }
    failures += CheckClose(matLastInf.Get(2), {-5000.0L, 0.0L}, "zero_lower_last_inf_01");
    if (!std::isinf(matLastInf.Get(3).real)) {
        std::printf("FAIL zero_lower_last_inf_11: (%g,%g)\n", matLastInf.Get(3).real, matLastInf.Get(3).imag);
        ++failures;
    }
    // Zero lower with both overflowing upper and overflowing last.
    RegisterMatrix<4> matBothInf;
    matBothInf.Set(0, {2.0f, 0.0f});
    matBothInf.Set(1, {0.0f, 0.0f});
    matBothInf.Set(2, {1.0e30f, 0.0f});
    matBothInf.Set(3, {1.0e-39f, 0.0f});
    TinyInverseTwo(matBothInf);
    failures += CheckClose(matBothInf.Get(0), {0.5L, 0.0L}, "zero_lower_both_inf_00");
    if (matBothInf.Get(1).real != 0.0f || matBothInf.Get(1).imag != 0.0f) {
        std::printf("FAIL zero_lower_both_inf_10: (%g,%g)\n", matBothInf.Get(1).real, matBothInf.Get(1).imag);
        ++failures;
    }
    failures += CheckTinyInverseTwoFull({2.0f, 1.0f}, {1.0f, -1.0f}, {3.0f, -1.0f}, {4.0f, -2.0f}, "full_normal");
    failures += CheckTinyInverseTwoFull({1.0e-20f, 0.0f}, {0.5f, 0.0f}, {1.0e20f, 0.0f}, {1.0e20f, 0.0f},
                                        "full_scaled");
    return failures == 0 ? 0 : 1;
}
"""


def test_tiny_inverse_two_uses_scaled_helper():
    text = TINY_HPP.read_text(encoding="utf-8")
    fn = _extract_block(text, "__simt_callee__ __aicore__ inline void TinyInverseTwo(")
    assert "ComputeTinyUpperInverseOffDiag(upper, u00, u11, firstDiv, lastDiv)" in fn
    assert "Zero(lower)" in fn


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_tiny_inverse_two_scale(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "tiny_inv2_scale_test"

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
