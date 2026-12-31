# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cheevj Sturm bisection overflow-safe ComputeMidpoint."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HPP = ROOT / "src/cheevj/arch22/kernel/cheevj_tridiag_sturm.hpp"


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
    text = HPP.read_text(encoding="utf-8")
    fn = _extract_block(text, "__aicore__ inline void ComputeMidpoint(")
    return fn.replace("__aicore__ ", "")


DRIVER_HEAD = r"""
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#define PIPE_V 0

namespace AscendC {
template <typename T>
struct LocalTensor {
    T* data = nullptr;
    LocalTensor() = default;
    explicit LocalTensor(T* ptr) : data(ptr) {}
};

template <int Pipe>
inline void PipeBarrier() {}

inline void Muls(const LocalTensor<float>& dst, const LocalTensor<float>& src, float scalar, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = src.data[i] * scalar;
}
inline void Add(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = a.data[i] + b.data[i];
}
}  // namespace AscendC

namespace {
constexpr int CHEEVJ_STURM_LANES = 64;
"""

DRIVER_TAIL = r"""
}  // namespace

int main() {
    std::vector<float> low(CHEEVJ_STURM_LANES, 0.0f);
    std::vector<float> high(CHEEVJ_STURM_LANES, 0.0f);
    std::vector<float> lambda(CHEEVJ_STURM_LANES, 0.0f);
    std::vector<float> scratch(CHEEVJ_STURM_LANES, 0.0f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    struct MidCase {
        float lo;
        float hi;
        float expect;
        const char* name;
    };
    const MidCase cases[] = {
        {-3.0f, 5.0f, 1.0f, "normal_bracket"},
        {1.0f, 2.0f, 1.5f, "normal_unit"},
        {2.0e38f, 2.5e38f, 2.25e38f, "large_pos_overflow"},
        {-3.0e38f, -2.0e38f, -2.5e38f, "large_neg_overflow"},
        {3.4e38f, 3.4e38f, 3.4e38f, "near_flt_max_same"},
        {-3.0e38f, 3.0e38f, 0.0f, "opposite_huge"},
    };
    for (int i = 0; i < 6; ++i) {
        low[i] = cases[i].lo;
        high[i] = cases[i].hi;
    }
    low[6] = qnan;
    high[6] = 1.0f;

    ComputeMidpoint(
        AscendC::LocalTensor<float>(low.data()),
        AscendC::LocalTensor<float>(high.data()),
        AscendC::LocalTensor<float>(lambda.data()),
        AscendC::LocalTensor<float>(scratch.data()));

    int failures = 0;
    for (int i = 0; i < 6; ++i) {
        const float got = lambda[i];
        const float tol = 1e-5f * std::fabs(cases[i].expect) + 1e-6f;
        if (!std::isfinite(got) || std::fabs(got - cases[i].expect) > tol) {
            std::printf("FAIL %s: got=%g expect=%g\n", cases[i].name, got, cases[i].expect);
            ++failures;
        }
    }
    if (!std::isnan(lambda[6])) {
        std::printf("FAIL nan_propagation: got=%g\n", lambda[6]);
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_sturm_process_uses_compute_midpoint():
    text = HPP.read_text(encoding="utf-8")
    proc = _extract_block(text, "__aicore__ inline void Process(")
    assert proc.count("ComputeMidpoint(") == 2
    assert "AscendC::Add(lambda, low, high" not in proc


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_sturm_midpoint(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HPP.is_file(), f"missing target header: {HPP}"
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cheevj_sturm_midpoint_test"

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
