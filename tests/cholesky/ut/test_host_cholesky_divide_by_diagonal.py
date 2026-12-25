# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cholesky DivideByDiagonal subnormal denominator prescaling."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
SIMT_CPP = ROOT / "src/cholesky/arch35/cholesky_simt.cpp"
VEC_CPP = ROOT / "src/cholesky/arch35/cholesky_vector.cpp"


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


def _build_simt_source():
    text = SIMT_CPP.read_text(encoding="utf-8")
    fn = _extract_block(
        text,
        "__aicore__ __attribute__((always_inline)) inline float DivideByDiagonal(float x, float d)",
    )
    return fn.replace("__aicore__ __attribute__((always_inline)) ", "")


def _build_simt_ftz_source():
    src = _build_simt_source()
    src = src.replace("DivideByDiagonal(", "DivideByDiagonalFtz(")
    src = re.sub(r"\bfloat\b", "FtzFloat", src)
    src = src.replace("fabsf(", "FtzFabs(")
    return src


def _build_vec_source():
    text = VEC_CPP.read_text(encoding="utf-8")
    fn = _extract_block(text, "__simd_callee__ void DivideByDiagonal(")
    fn = fn.replace("__simd_callee__ ", "")
    return "template <typename FloatReg, typename VectorMask>\n" + fn


def _compile_and_run(source, optimization, tmp_path, name):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / f"{name}.cpp"
    driver.write_text(source, encoding="utf-8")
    binary = tmp_path / name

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


SIMT_DRIVER_HEAD = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
struct FtzFloat {
    float val;
    FtzFloat(float v) : val(v) {}
    bool operator==(float rhs) const { return val == rhs; }
    bool operator!=(float rhs) const { return val != rhs; }
    FtzFloat operator*(float rhs) const { return FtzFloat(val * rhs); }
    FtzFloat operator/(const FtzFloat& rhs) const {
        if (std::isfinite(val) && val != 0.0f && std::fabs(val) < 0x1p-126f) {
            std::printf("FAIL ftz_num: a=%a b=%a\n", val, rhs.val);
            std::abort();
        }
        if (std::isfinite(rhs.val) && rhs.val != 0.0f && std::fabs(rhs.val) < 0x1p-126f) {
            std::printf("FAIL ftz_den: a=%a b=%a\n", val, rhs.val);
            std::abort();
        }
        return FtzFloat(val / rhs.val);
    }
};

inline float FtzFabs(const FtzFloat& v) {
    return std::fabs(v.val);
}
"""

SIMT_DRIVER_TAIL = r"""
}  // namespace

static int CheckSimt(float x, float d, const char* name) {
    const float got = DivideByDiagonal(x, d);
    const float gotFtz = DivideByDiagonalFtz(FtzFloat(x), FtzFloat(d)).val;
    const float expF = static_cast<float>(static_cast<double>(x) / static_cast<double>(d));
    if (std::isinf(expF)) {
        if (std::isnan(got) || !std::isinf(got) || std::signbit(got) != std::signbit(expF) ||
            std::isnan(gotFtz) || !std::isinf(gotFtz) || std::signbit(gotFtz) != std::signbit(expF)) {
            std::printf("FAIL %s: expected inf=%a got=%a ftz=%a\n", name, expF, got, gotFtz);
            return 1;
        }
        return 0;
    }
    if (!std::isfinite(got) || !std::isfinite(gotFtz) ||
        std::fabs(got - expF) > 1e-6f * std::fabs(expF) + 0x1p-149f ||
        std::fabs(gotFtz - expF) > 1e-6f * std::fabs(expF) + 0x1p-149f) {
        std::printf("FAIL %s: got=%a ftz=%a expect=%a\n", name, got, gotFtz, expF);
        return 1;
    }
    return 0;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    int failures = 0;
    failures += CheckSimt(0x1p-130f, 0x1p-130f, "sub_sub_eq");
    failures += CheckSimt(0x1p-149f, 0x1p-149f, "min_sub_eq");
    failures += CheckSimt(-0x1p-130f, 0x1p-131f, "sub_sub_neg");
    failures += CheckSimt(0x1p-120f, 0x1p-130f, "normal_sub");
    failures += CheckSimt(1.0f, -0x1p-130f, "pos_neg_sub");
    failures += CheckSimt(0.0f, 0x1p-130f, "zero_sub");
    failures += CheckSimt(1.0e35f, 0x1p-130f, "huge_sub_pos_inf");
    failures += CheckSimt(-1.0e35f, 0x1p-130f, "huge_sub_neg_inf");
    failures += CheckSimt(0x1p-130f, 2.0f, "sub_normal");
    failures += CheckSimt(6.0f, 2.0f, "normal_normal");
    if (!std::isnan(DivideByDiagonal(1.0f, 0.0f)) ||
        !std::isnan(DivideByDiagonal(1.0f, -0.0f)) ||
        !std::isnan(DivideByDiagonal(0.0f, 0.0f)) ||
        !std::isnan(DivideByDiagonal(qnan, 1.0f)) ||
        !std::isnan(DivideByDiagonal(1.0f, qnan)) ||
        DivideByDiagonal(1.0f, inf) != 0.0f ||
        DivideByDiagonal(0x1p-130f, -inf) != 0.0f ||
        !std::isnan(DivideByDiagonal(inf, inf))) {
        std::printf("FAIL zero_nan_or_inf\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""

VEC_DRIVER_HEAD = r"""
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace AscendC {
enum class CMPMODE { EQ, GT, LT };
namespace MicroAPI {
static constexpr int kLanes = 8;

struct MaskReg {
    std::array<bool, kLanes> bits{};
};

template <typename T>
struct RegTensor {
    std::array<T, kLanes> data{};
};

inline void Duplicate(RegTensor<float>& dst, float val) {
    dst.data.fill(val);
}

inline void Abs(RegTensor<float>& dst, const RegTensor<float>& src, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (m.bits[i]) dst.data[i] = std::fabs(src.data[i]);
    }
}

template <typename T, CMPMODE Mode>
inline void Compares(MaskReg& dst, const RegTensor<T>& src, T val, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (!m.bits[i]) {
            dst.bits[i] = false;
            continue;
        }
        if (Mode == CMPMODE::EQ) {
            dst.bits[i] = (src.data[i] == val);
        } else if (Mode == CMPMODE::GT) {
            dst.bits[i] = (src.data[i] > val);
        } else {
            dst.bits[i] = (src.data[i] < val);
        }
    }
}

inline void And(MaskReg& dst, const MaskReg& a, const MaskReg& b, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) dst.bits[i] = m.bits[i] && a.bits[i] && b.bits[i];
}

inline void Not(MaskReg& dst, const MaskReg& a, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) dst.bits[i] = m.bits[i] && !a.bits[i];
}

inline void Muls(RegTensor<float>& dst, const RegTensor<float>& src, float val, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (m.bits[i]) dst.data[i] = src.data[i] * val;
    }
}

inline void Select(RegTensor<float>& dst, const RegTensor<float>& t, const RegTensor<float>& f, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) dst.data[i] = m.bits[i] ? t.data[i] : f.data[i];
}

inline void Div(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (!m.bits[i]) {
            // Match Ascend 950 MicroAPI::Div default ZEROING semantics on inactive lanes.
            dst.data[i] = 0.0f;
            continue;
        }
        if (std::isfinite(a.data[i]) && a.data[i] != 0.0f && std::fabs(a.data[i]) < 0x1p-126f) {
            std::printf("FAIL vec ftz_num lane %d: %a / %a\n", i, a.data[i], b.data[i]);
            std::abort();
        }
        if (std::isfinite(b.data[i]) && b.data[i] != 0.0f && std::fabs(b.data[i]) < 0x1p-126f) {
            std::printf("FAIL vec ftz_den lane %d: %a / %a\n", i, a.data[i], b.data[i]);
            std::abort();
        }
        dst.data[i] = a.data[i] / b.data[i];
    }
}
}  // namespace MicroAPI
}  // namespace AscendC

namespace {
"""

VEC_DRIVER_TAIL = r"""
}  // namespace

static int CheckVecBatch(const std::array<float, AscendC::MicroAPI::kLanes>& colInit,
                         const std::array<float, AscendC::MicroAPI::kLanes>& diagInit,
                         const std::array<bool, AscendC::MicroAPI::kLanes>& activeInit,
                         const std::array<float, AscendC::MicroAPI::kLanes>& expected, const char* name) {
    using namespace AscendC::MicroAPI;
    RegTensor<float> col, diag, origDiag;
    MaskReg active;
    col.data = colInit;
    diag.data = diagInit;
    origDiag = diag;
    active.bits = activeInit;

    DivideByDiagonal(col, diag, active);

    if (std::memcmp(diag.data.data(), origDiag.data.data(), sizeof(diag.data)) != 0) {
        std::printf("FAIL %s diag mutated\n", name);
        return 1;
    }
    for (int i = 0; i < kLanes; ++i) {
        if (std::isnan(expected[i])) {
            if (!std::isnan(col.data[i])) {
                std::printf("FAIL %s nan lane %d: got=%a\n", name, i, col.data[i]);
                return 1;
            }
        } else if (std::isinf(expected[i])) {
            if (!std::isinf(col.data[i]) || std::signbit(col.data[i]) != std::signbit(expected[i])) {
                std::printf("FAIL %s inf lane %d: got=%a\n", name, i, col.data[i]);
                return 1;
            }
        } else if (std::fabs(col.data[i] - expected[i]) > 1e-6f * std::fabs(expected[i]) + 0x1p-149f) {
            std::printf("FAIL %s lane %d: got=%a expect=%a\n", name, i, col.data[i], expected[i]);
            return 1;
        }
    }
    return 0;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    int failures = 0;
    failures += CheckVecBatch(
        {0x1p-130f, 0x1p-149f, 0x1p-130f, 6.0f, 0.0f, -0x1p-120f, 1.0e35f, 99.0f},
        {0x1p-130f, 0x1p-149f, 2.0f, 2.0f, 0x1p-130f, 0x1p-130f, 0x1p-130f, 0x1p-130f},
        {true, true, true, true, true, true, true, false},
        {1.0f, 1.0f, 0x1p-131f, 3.0f, 0.0f, -1024.0f, inf, 0.0f},
        "subnormal_and_zeroing");
    failures += CheckVecBatch(
        {1.0f, -2.0f, 0x1p-130f, 1.0f, 1.0f, 0x1p-130f, 1.0f, 42.0f},
        {0.0f, -0.0f, 0.0f, qnan, inf, -inf, -0x1p-130f, 0.0f},
        {true, true, true, true, true, true, true, false},
        {qnan, qnan, qnan, qnan, 0.0f, 0.0f, -0x1p130f, 0.0f},
        "special_denominators");
    return failures == 0 ? 0 : 1;
}
"""


def test_simt_divide_by_diagonal_structure():
    fn = _build_simt_source()
    assert "fabsf(d) < 0x1p-126f" in fn
    assert "d * 0x1p24f" in fn
    assert "scaledD == 0.f" not in fn


def test_vector_divide_by_diagonal_structure():
    fn = _build_vec_source()
    assert "zeroDen" in fn
    assert "__builtin_nanf" in fn
    assert "scaleDen" in fn
    assert "scaleNumOnly" in fn
    assert "diagWork" in fn
    assert "Or(" not in fn


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cholesky_divide_by_diagonal_simt(optimization, tmp_path):
    source = SIMT_DRIVER_HEAD + _build_simt_source() + "\n\n" + _build_simt_ftz_source() + SIMT_DRIVER_TAIL
    _compile_and_run(source, optimization, tmp_path, "cholesky_simt_div_test")


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cholesky_divide_by_diagonal_vec(optimization, tmp_path):
    source = VEC_DRIVER_HEAD + _build_vec_source() + VEC_DRIVER_TAIL
    _compile_and_run(source, optimization, tmp_path, "cholesky_vec_div_test")
