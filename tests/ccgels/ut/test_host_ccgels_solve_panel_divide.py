# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: ccgels SolvePanel DividePanelEntry avoids intermediate overflow."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
KERNEL_SRC = ROOT / "src" / "ccgels" / "arch35" / "ccgels_kernel.cpp"

PREAMBLE = r"""#include <algorithm>
#include <cassert>
#include <cmath>
#include <math.h>
#define __simd_callee__
namespace CMPMODE {
enum Mode { GT, LT, GE };
}
namespace Reg {
template <typename T>
struct RegTensor { T v = 0; };
using MaskReg = bool;
inline void Abs(RegTensor<float>& d, const RegTensor<float>& a, MaskReg) {
    d.v = std::fabs(a.v);
}
inline void Max(RegTensor<float>& d, const RegTensor<float>& a,
                const RegTensor<float>& b, MaskReg) {
    d.v = std::fmax(a.v, b.v);
}
inline void Duplicate(RegTensor<float>& d, float c) { d.v = c; }
template <typename T, CMPMODE::Mode M>
inline void Compares(MaskReg& out, const RegTensor<T>& a, T c, MaskReg) {
    if (M == CMPMODE::GT) {
        out = a.v > c;
    } else if (M == CMPMODE::LT) {
        out = a.v < c;
    } else {
        out = a.v >= c;
    }
}
template <typename T, CMPMODE::Mode M>
inline void Compare(MaskReg& out, const RegTensor<T>& a, const RegTensor<T>& b,
                    MaskReg) {
    out = (M == CMPMODE::GT) ? (a.v > b.v) : (a.v >= b.v);
}
inline void And(MaskReg& d, MaskReg a, MaskReg b, MaskReg) { d = a && b; }
inline void Mul(RegTensor<float>& d, const RegTensor<float>& a,
                const RegTensor<float>& b, MaskReg) { d.v = a.v * b.v; }
inline void Div(RegTensor<float>& d, const RegTensor<float>& a,
                const RegTensor<float>& b, MaskReg) { d.v = a.v / b.v; }
inline void Add(RegTensor<float>& d, const RegTensor<float>& a,
                const RegTensor<float>& b, MaskReg) { d.v = a.v + b.v; }
inline void Sub(RegTensor<float>& d, const RegTensor<float>& a,
                const RegTensor<float>& b, MaskReg) { d.v = a.v - b.v; }
inline void Select(RegTensor<float>& d, const RegTensor<float>& s0,
                   const RegTensor<float>& s1, MaskReg m) {
    d.v = m ? s0.v : s1.v;
}
}  // namespace Reg
"""

DRIVER = r"""
static bool Near(float got, float expect, float tol = 1e-4f) {
    return std::isfinite(got) && std::fabs(got - expect) <= tol * std::fabs(expect);
}

static void Check(float a0, float a1, float b0, float b1, float e0, float e1,
                  float tol = 1e-4f) {
    Reg::RegTensor<float> ar{a0}, ai{a1}, br{b0}, bi{b1}, xr, xi;
    Reg::MaskReg full = true;
    DividePanelEntry(ar, ai, br, bi, xr, xi, full);
    assert(Near(xr.v, e0, tol));
    if (e1 == 0.0f) {
        assert(std::isfinite(xi.v) && std::fabs(xi.v) <= 1e32f);
    } else {
        assert(Near(xi.v, e1, tol));
    }
}

int main() {
    Check(1.785e38f, -1.06e37f, 0.3049f, 0.2439f, 3.40039e38f, -3.06774e38f, 1e-3f);
    // Subnormal cases assume IEEE-754 gradual underflow on Host; non-FTZ tiny follows.
    const float u = 1.40129846e-45f;
    Check(3.0e-7f, 0.0f, 2.0f * u, u, 8.56349e37f, -4.28174e37f, 1e-3f);
    Check(3.0e-7f, 0.0f, u, 2.0f * u, 4.28174e37f, -8.56349e37f, 1e-3f);
    Check(3.0e-3f, 0.0f, 2.0e-35f, 1.0e-35f, 1.2e32f, -6.0e31f, 1e-3f);
    Check(7.0f, 0.0f, 2.0e-38f, 2.0e-38f, 1.75e38f, -1.75e38f);
    Check(2.5e38f, 2.5e38f, 1.0f, 1.0f, 2.5e38f, 0.0f);
    Check(2.0e38f, 0.0f, 2.0e38f, 2.0e38f, 0.5f, -0.5f);
    Check(0.2f, 0.0f, 5.0e-40f, 5.0e-40f, 2.0e38f, -2.0e38f, 1e-2f);
    Check(1.0e-30f, 2.0e-30f, 3.0e-30f, 4.0e-30f, 0.44f, 0.08f);
    Check(3.0f, 4.0f, 1.0f, 2.0f, 2.2f, -0.4f);
    return 0;
}
"""


def test_solve_panel_uses_divide_helper():
    """Verify SolvePanel delegates complex division to DividePanelEntry."""
    text = KERNEL_SRC.read_text(encoding="utf-8")
    idx = text.index("SolvePanel(")
    end = text.index("\n}\n", idx)
    assert "DividePanelEntry(" in text[idx:end]


def test_ccgels_solve_panel_divide_range(tmp_path):
    """Extract PrescaleComplexPair and DividePanelEntry to verify finite ratios."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for ccgels DividePanelEntry test")
    text = KERNEL_SRC.read_text(encoding="utf-8")
    sig = (
        "template <typename Float, typename Mask>\n"
        "__simd_callee__ inline void PrescaleComplexPair"
    )
    anchor = "__simd_vf__ inline void SolvePanel"
    start = text.index(sig)
    end = text.index(anchor, start)
    src = tmp_path / "divide_panel.cpp"
    exe = tmp_path / "divide_panel"
    src.write_text(PREAMBLE + text[start:end] + DRIVER, encoding="utf-8")
    subprocess.run(
        [compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)], check=True
    )
    subprocess.run([str(exe)], check=True)
