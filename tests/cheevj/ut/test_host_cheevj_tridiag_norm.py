# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cheevj tridiag inverse NormalizeBatch scaling."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HPP = ROOT / "src/cheevj/arch22/kernel/cheevj_tridiag_inverse.hpp"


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


def _build_methods():
    src = HPP.read_text(encoding="utf-8")
    scale_fn = _extract_block(src, "__aicore__ inline void ScaleBatchByColumnMax(")
    norm_fn = _extract_block(src, "__aicore__ inline void NormalizeBatch(")
    return "\n\n".join((scale_fn, norm_fn)).replace("__aicore__ ", "")


DRIVER_HEAD = r"""
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#define PIPE_V 0
#define PIPE_ALL 1

namespace AscendC {
template <typename T>
struct LocalTensor {
    T* data = nullptr;
    LocalTensor() = default;
    explicit LocalTensor(T* ptr) : data(ptr) {}
    LocalTensor<T> operator[](int offset) const { return LocalTensor<T>(data + offset); }
    T GetValue(int idx) const { return data[idx]; }
    void SetValue(int idx, T v) const { data[idx] = v; }
};

struct BufStub {
    std::vector<float> storage;
    template <typename U>
    LocalTensor<U> Get() { return LocalTensor<U>(storage.data()); }
};

template <int Pipe>
inline void PipeBarrier() {}

inline void Duplicate(const LocalTensor<float>& dst, float v, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = v;
}
inline void Abs(const LocalTensor<float>& dst, const LocalTensor<float>& src, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = std::fabs(src.data[i]);
}
inline void Max(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = a.data[i] > b.data[i] ? a.data[i] : b.data[i];
}
inline void Mul(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = a.data[i] * b.data[i];
}
inline void Add(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = a.data[i] + b.data[i];
}
inline void Sqrt(const LocalTensor<float>& dst, const LocalTensor<float>& src, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = std::sqrt(src.data[i]);
}
inline void Div(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, int n) {
    for (int i = 0; i < n; ++i) dst.data[i] = a.data[i] / b.data[i];
}
}  // namespace AscendC

namespace {
constexpr int CHEEVJ_TRIDIAG_INVERSE_COLUMNS = 8;
constexpr float CHEEVJ_TRIDIAG_INVERSE_MAX_FINITE = 3.402823466e38f;

struct Harness {
    int matrixOrder = 3;
    AscendC::BufStub workBuf;
    AscendC::BufStub denominatorBuf;
    AscendC::BufStub normBuf;
    AscendC::BufStub tempBuf;
"""

DRIVER_TAIL = r"""
};
}  // namespace

static int CheckUnitCol(const std::vector<float>& w, int rows, int col, const double expected[3], const char* name) {
    double normSq = 0.0;
    for (int r = 0; r < rows; ++r) {
        float val = w[r * CHEEVJ_TRIDIAG_INVERSE_COLUMNS + col];
        if (!std::isfinite(val)) {
            std::printf("FAIL %s: row=%d non-finite=%g\n", name, r, val);
            return 1;
        }
        normSq += static_cast<double>(val) * val;
        if (std::fabs(static_cast<double>(val) - expected[r]) > 1e-5) {
            std::printf("FAIL %s: row=%d got=%g expect=%g\n", name, r, val, expected[r]);
            return 1;
        }
    }
    if (std::fabs(normSq - 1.0) > 1e-5) {
        std::printf("FAIL %s: normSq=%g\n", name, normSq);
        return 1;
    }
    return 0;
}

int main() {
    Harness h;
    h.matrixOrder = 3;
    h.workBuf.storage.assign(3 * 8, 0.0f);
    h.denominatorBuf.storage.assign(8, 0.0f);
    h.normBuf.storage.assign(8, 0.0f);
    h.tempBuf.storage.assign(8, 0.0f);

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    auto setCol = [&](int col, float r0, float r1, float r2) {
        h.workBuf.storage[0 * 8 + col] = r0;
        h.workBuf.storage[1 * 8 + col] = r1;
        h.workBuf.storage[2 * 8 + col] = r2;
    };
    setCol(0, 1.0e25f, 3.0e25f, -4.0e25f);
    setCol(1, 2.0e38f, -2.0e38f, 0.0f);
    setCol(2, 3.0e-30f, 4.0e-30f, 0.0f);
    setCol(3, 3.0e-40f, 4.0e-40f, 0.0f);
    setCol(4, 0.0f, 0.0f, 0.0f);
    setCol(5, 1.0f, -2.0f, 2.0f);
    setCol(6, qnan, 1.0f, 2.0f);
    setCol(7, inf, 1.0f, 2.0f);

    h.NormalizeBatch(8);

    const double exp0[3] = {1.0 / std::sqrt(26.0), 3.0 / std::sqrt(26.0), -4.0 / std::sqrt(26.0)};
    const double exp1[3] = {1.0 / std::sqrt(2.0), -1.0 / std::sqrt(2.0), 0.0};
    const double exp2[3] = {0.6, 0.8, 0.0};
    const double exp5[3] = {1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0};
    int failures = 0;
    failures += CheckUnitCol(h.workBuf.storage, 3, 0, exp0, "huge_near_singular");
    failures += CheckUnitCol(h.workBuf.storage, 3, 1, exp1, "near_flt_max");
    failures += CheckUnitCol(h.workBuf.storage, 3, 2, exp2, "tiny_underflow");
    failures += CheckUnitCol(h.workBuf.storage, 3, 3, exp2, "subnormal_vector");
    failures += CheckUnitCol(h.workBuf.storage, 3, 5, exp5, "normal_vector");

    bool infColHasNonFinite = false;
    for (int r = 0; r < 3; ++r) {
        if (h.workBuf.storage[r * 8 + 4] != 0.0f) {
            std::printf("FAIL zero_col: row=%d val=%g\n", r, h.workBuf.storage[r * 8 + 4]);
            ++failures;
        }
        if (!std::isnan(h.workBuf.storage[r * 8 + 6])) {
            std::printf("FAIL nan_col: row=%d expected NaN, got=%g\n", r, h.workBuf.storage[r * 8 + 6]);
            ++failures;
        }
        if (!std::isfinite(h.workBuf.storage[r * 8 + 7])) {
            infColHasNonFinite = true;
        }
    }
    if (!infColHasNonFinite) {
        std::printf("FAIL inf_col: expected at least one non-finite entry\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_tridiag_normalize_batch(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HPP.is_file(), f"missing target header: {HPP}"
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_methods() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "cheevj_tridiag_norm_test"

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
