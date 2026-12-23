# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify non-finite diagonal pivot rejection in complex Cholesky factor paths."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FACTOR_CPP = ROOT / "src/cpotrf/arch35/cholesky_factor.cpp"

STUB_PREAMBLE = r"""#include <cassert>
#include <cmath>
#include <limits>
namespace AscendC {
enum class CMPMODE { GT, LT };
namespace Reg {
using MaskReg = bool;
template <typename T, CMPMODE M>
inline void CompareScalar(MaskReg& dst, T src, T scalar, MaskReg) {
    if constexpr (M == CMPMODE::GT) {
        dst = (src > scalar);
    } else {
        dst = (src < scalar);
    }
}
inline void And(MaskReg& dst, MaskReg a, MaskReg b, MaskReg) { dst = (a && b); }
inline void Not(MaskReg& dst, MaskReg a, MaskReg) { dst = !a; }
}  // namespace Reg
}  // namespace AscendC
"""


def _extract_fn(text: str, marker: str) -> str:
    idx = text.find(marker)
    assert idx >= 0, f"missing marker: {marker}"
    start = text.find("{", idx)
    assert start >= 0, f"missing body start for: {marker}"
    depth = 0
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[idx:pos + 1]
    raise AssertionError(f"unclosed body for: {marker}")


def _extract_stmt_lines(fn_body: str, start_substr: str, end_substr: str) -> str:
    lines = fn_body.splitlines()
    start_idx = next((i for i, ln in enumerate(lines) if start_substr in ln), -1)
    assert start_idx >= 0, f"missing line containing {start_substr!r}"
    end_idx = next((i for i in range(start_idx, len(lines)) if end_substr in lines[i]), -1)
    assert end_idx >= start_idx, f"missing line containing {end_substr!r}"
    return "\n".join(lines[start_idx:end_idx + 1])


def _extract_if_cond(fn_body: str, var_name: str) -> str:
    for ln in fn_body.splitlines():
        s = ln.strip()
        if s.startswith("if (") and var_name in s and "INFINITY" in s:
            end = s.rfind(")")
            assert end > 4
            return s[4:end]
    raise AssertionError(f"missing non-finite if guard for {var_name}")


def _build_real_code_harness(text: str) -> str:
    small_cond = _extract_if_cond(_extract_fn(text, "FactorSmallPivot("), "p")
    diag_cond = _extract_if_cond(_extract_fn(text, "FactorDiagonalVF("), "pivot")
    whole_block = _extract_stmt_lines(
        _extract_fn(text, "WholeNormalizeColumn("),
        "AscendC::Reg::MaskReg positive, finite, bad, next;",
        "AscendC::Reg::And(bad, bad, active, components);",
    )
    lower_block = _extract_stmt_lines(
        _extract_fn(text, "FactorLowerVF("),
        "AscendC::Reg::MaskReg positive, finite, bad, next;",
        "AscendC::Reg::And(bad, bad, active, components);",
    )
    return (
        STUB_PREAMBLE
        + f"static bool SmallReject(float p) {{ return ({small_cond}); }}\n"
        + f"static bool DiagReject(float pivot) {{ return ({diag_cond}); }}\n"
        + "static bool WholeReject(float pivot) {\n"
        + "    AscendC::Reg::MaskReg active = true, components = true;\n"
        + whole_block + "\n    return bad;\n}\n"
        + "static bool LowerReject(float pivot) {\n"
        + "    AscendC::Reg::MaskReg active = true, components = true;\n"
        + lower_block + "\n    return bad;\n}\n"
        + r"""
int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float reject[] = {inf, -inf, nan, -nan, 0.0f, -0.0f, -1.0f};
    for (float v : reject) {
        assert(SmallReject(v) && DiagReject(v) && WholeReject(v) && LowerReject(v));
    }
    const float accept[] = {
        std::numeric_limits<float>::min(),
        1.0f,
        std::numeric_limits<float>::max(),
    };
    for (float v : accept) {
        assert(!SmallReject(v) && !DiagReject(v) && !WholeReject(v) && !LowerReject(v));
    }
    return 0;
}
"""
    )


def test_cpotrf_factor_paths_reject_nonfinite_pivots(tmp_path):
    """Extract and execute all four real pivot checks from cholesky_factor.cpp."""
    text = FACTOR_CPP.read_text(encoding="utf-8")
    harness = _build_real_code_harness(text)
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for executing extracted cpotrf pivot checks")
    src = tmp_path / "pivot_real.cpp"
    exe = tmp_path / "pivot_real"
    src.write_text(harness, encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
