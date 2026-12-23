# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Sgetrs TRSM subnormal/zero diagonal row scaling."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HDR = ROOT / "src/sgetrs/kernel/trsm_diag_scale.hpp"
LOWER_HPP = ROOT / "src/sgetrs/kernel/trsm_custom.hpp"
UPPER_HPP = ROOT / "src/sgetrs/kernel/trsm_upper_custom.hpp"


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
    text = HDR.read_text(encoding="utf-8")
    fn = _extract_block(text, "template <typename T>\n__aicore__ inline void ScaleTrsmDiagRow(")
    return fn.replace("__aicore__ ", "")


DRIVER_HEAD = r"""
#include <cfloat>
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

template <typename T>
inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalar, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = src.data[i] * scalar;
}
}  // namespace AscendC

namespace {
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckSubnormal(float diag, const char* name) {
    float row[3] = {diag, -2.0f * diag, 0.0f};
    ScaleTrsmDiagRow(AscendC::LocalTensor<float>(row), diag, 3, 0);
    if (!std::isfinite(row[0]) || !std::isfinite(row[1]) || !std::isfinite(row[2]) ||
        std::fabs(row[0] + 1.0f) > 1e-5f || std::fabs(row[1] - 2.0f) > 1e-5f || row[2] != 0.0f) {
        std::printf("FAIL %s: got=(%g,%g,%g)\n", name, row[0], row[1], row[2]);
        return 1;
    }
    return 0;
}

int main() {
    int failures = 0;
    float unitRow[2] = {3.0f, -4.0f};
    ScaleTrsmDiagRow(AscendC::LocalTensor<float>(unitRow), 0.0f, 2, 1);
    if (unitRow[0] != -3.0f || unitRow[1] != 4.0f) {
        std::printf("FAIL unit\n");
        ++failures;
    }
    float normRow[2] = {4.0f, -8.0f};
    ScaleTrsmDiagRow(AscendC::LocalTensor<float>(normRow), 2.0f, 2, 0);
    if (std::fabs(normRow[0] + 2.0f) > 1e-5f || std::fabs(normRow[1] - 4.0f) > 1e-5f) {
        std::printf("FAIL normal_pos\n");
        ++failures;
    }
    float negRow[2] = {4.0f, -8.0f};
    ScaleTrsmDiagRow(AscendC::LocalTensor<float>(negRow), -4.0f, 2, 0);
    if (std::fabs(negRow[0] - 1.0f) > 1e-5f || std::fabs(negRow[1] + 2.0f) > 1e-5f) {
        std::printf("FAIL normal_neg\n");
        ++failures;
    }
    failures += CheckSubnormal(1.0e-40f, "subnormal_pos");
    failures += CheckSubnormal(-1.0e-40f, "subnormal_neg");
    failures += CheckSubnormal(std::numeric_limits<float>::denorm_min(), "subnormal_min");

    float zeroRow[3] = {1.0f, -2.0f, 0.0f};
    ScaleTrsmDiagRow(AscendC::LocalTensor<float>(zeroRow), 0.0f, 3, 0);
    if (!std::isinf(zeroRow[0]) || zeroRow[0] >= 0.0f ||
        !std::isinf(zeroRow[1]) || zeroRow[1] <= 0.0f || !std::isnan(zeroRow[2])) {
        std::printf("FAIL zero_diag: got=(%g,%g,%g)\n", zeroRow[0], zeroRow[1], zeroRow[2]);
        ++failures;
    }
    float nanRow[2] = {1.0f, 2.0f};
    ScaleTrsmDiagRow(AscendC::LocalTensor<float>(nanRow), std::numeric_limits<float>::quiet_NaN(), 2, 0);
    if (!std::isnan(nanRow[0]) || !std::isnan(nanRow[1])) {
        std::printf("FAIL nan_diag\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


def test_trsm_headers_use_scale_helper():
    for path in (LOWER_HPP, UPPER_HPP):
        text = path.read_text(encoding="utf-8")
        assert '#include "trsm_diag_scale.hpp"' in text
        assert text.count("ScaleTrsmDiagRow(") == 2
        assert "-1.f / triangularLocal.GetValue(" not in text


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_sgetrs_diag_scale(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HDR.is_file(), f"missing target header: {HDR}"
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "sgetrs_diag_scale_test"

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
