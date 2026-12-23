# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: SmallFactorKernel rejects non-finite diagonal pivots."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "cholesky" / "arch35" / "cholesky_simt.cpp"

PREAMBLE = r"""#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <math.h>
#define __aicore__
#define __global__
#define __launch_bounds__(x)
struct Dim3 { int x; };
inline Dim3 blockIdx{0}, blockDim{1}, gridDim{1}, threadIdx{0};
namespace Cholesky {
"""

DRIVER = r"""
}
int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    int info = -1;

    float a1[1] = {inf};
    Cholesky::SmallFactorKernel(a1, nullptr, 1, 1, 0, 0, 1, &info);
    assert(info == 1 && !std::isnan(a1[0]));

    float a4[16] = {
        4.0f, 2.0f, 0.0f, 0.0f,
        2.0f, 5.0f, 1.0f, 0.0f,
        0.0f, 1.0f, inf, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    info = -1;
    Cholesky::SmallFactorKernel(a4, nullptr, 4, 4, 0, 0, 1, &info);
    assert(info == 3);

    float badVals[3] = {nan, 0.0f, -1.0f};
    for (float bad : badVals) {
        float a2[4] = {1.0f, 0.0f, 0.0f, bad};
        info = -1;
        Cholesky::SmallFactorKernel(a2, nullptr, 2, 2, 1, 0, 1, &info);
        assert(info == 2);
    }

    float spd[9] = {
        4.0f, 2.0f, 2.0f,
        2.0f, 5.0f, 3.0f,
        2.0f, 3.0f, 6.0f,
    };
    info = -1;
    Cholesky::SmallFactorKernel(spd, nullptr, 3, 3, 0, 0, 1, &info);
    assert(info == 0);
    assert(std::fabs(spd[0] - 2.0f) < 1e-6f);
    assert(std::fabs(spd[4] - 2.0f) < 1e-6f);
    assert(std::fabs(spd[8] - 2.0f) < 1e-6f);
    return 0;
}
"""


def _extract_small_factor_source() -> str:
    """Slice Pointer, Offset, Diagonal, and SmallFactorKernel from cholesky_simt.cpp."""
    lines = SRC.read_text(encoding="utf-8").splitlines()
    slice_lines = []
    skip_info = False
    for line in lines:
        if "Pointer(" in line and not slice_lines:
            slice_lines.append(line)
            continue
        if not slice_lines:
            continue
        if "void InfoKernel(" in line:
            skip_info = True
            continue
        if skip_info:
            if "void SmallFactorKernel(" in line:
                skip_info = False
                slice_lines.append(line)
            continue
        if "void SolveKernel(" in line:
            break
        slice_lines.append(line)
    return "\n".join(slice_lines) + "\n"


def test_small_factor_kernel_rejects_nonfinite_pivot(tmp_path):
    """Ensure +Inf, NaN, zero, and negative pivots report 1-based info failure."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for cholesky small kernel host test")
    src_file = tmp_path / "small_factor_test.cpp"
    bin_file = tmp_path / "small_factor_test"
    src_file.write_text(
        PREAMBLE + _extract_small_factor_source() + DRIVER,
        encoding="utf-8",
    )
    cmd = [compiler, "-std=c++17", "-O2", str(src_file), "-o", str(bin_file)]
    subprocess.run(cmd, check=True)
    subprocess.run([str(bin_file)], check=True)
