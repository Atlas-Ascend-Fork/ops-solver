# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for cpotrf SIMT/SIMD subnormal pivot prescaling under full DAZ/FTZ."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
CONFIG_H = ROOT / "src/utils/cholesky/cholesky_config.h"
UPDATE_H = ROOT / "src/utils/cholesky/cholesky_update.h"
FACTOR_CPP = ROOT / "src/cpotrf/arch35/cholesky_factor.cpp"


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


def _extract_constants():
    cfg = CONFIG_H.read_text(encoding="utf-8")
    factor = FACTOR_CPP.read_text(encoding="utf-8")
    lines = [
        line.strip()
        for line in cfg.splitlines()
        if "FINITE_ROOT_BOUND" in line and "constexpr" in line
    ]
    assert len(lines) == 1, "missing FINITE_ROOT_BOUND"
    subnormal_lines = [
        line.strip()
        for line in factor.splitlines()
        if line.strip().startswith("constexpr ") and "SUBNORMAL_" in line
    ]
    assert len(subnormal_lines) == 5, f"unexpected SUBNORMAL_* constants: {subnormal_lines}"
    return "\n".join(lines + subnormal_lines)


def _strip_device_attrs(text):
    return text.replace("__simt_callee__ ", "").replace("__simd_callee__ ", "")


def _build_scalar_source():
    update = UPDATE_H.read_text(encoding="utf-8")
    factor = FACTOR_CPP.read_text(encoding="utf-8")
    constants = _extract_constants()
    rem = _strip_device_attrs(_extract_block(update, "__simt_callee__ inline float RootRemainder("))
    prescale = _strip_device_attrs(_extract_block(factor, "__simt_callee__ inline bool PrescaleSubnormalPivot("))
    ref = _strip_device_attrs(_extract_block(factor, "__simt_callee__ inline float RefineScalarRoot("))

    ftz_prescale = prescale.replace("PrescaleSubnormalPivot(", "PrescaleSubnormalPivotFtz(")
    ftz_prescale = ftz_prescale.replace("bool PrescaleSubnormalPivotFtz(float pivot, float& scaledPivot)",
                                        "bool PrescaleSubnormalPivotFtz(const FtzFloat& pivot, FtzFloat& scaledPivot)")
    ftz_prescale = ftz_prescale.replace("raw{pivot};", "raw{pivot.val};")
    ftz_prescale = ftz_prescale.replace("raw.value - SUBNORMAL_BIAS_VALUE;",
                                        "FtzFloat(raw.value) - FtzFloat(SUBNORMAL_BIAS_VALUE);")
    ftz_prescale = ftz_prescale.replace("scaledPivot = pivot;", "scaledPivot = pivot;")

    ftz_ref = re.sub(r"\bfloat\b", "FtzFloat", ref.replace("RefineScalarRoot(", "RefineScalarRootFtz("))
    ftz_ref = ftz_ref.replace("PrescaleSubnormalPivot(", "PrescaleSubnormalPivotFtz(")
    ftz_ref = ftz_ref.replace("sqrtf(", "FtzSqrt(").replace("fmaf(", "FtzFma(").replace("RootRemainder(", "FtzRootRem(")
    return "\n\n".join((constants, rem, prescale, ref, ftz_prescale, ftz_ref))


def _build_simd_source():
    update = UPDATE_H.read_text(encoding="utf-8")
    factor = FACTOR_CPP.read_text(encoding="utf-8")
    constants = _extract_constants()
    rem = _strip_device_attrs(_extract_block(update, "__simt_callee__ inline float RootRemainder("))
    scalar_pre = _strip_device_attrs(_extract_block(factor, "__simt_callee__ inline bool PrescaleSubnormalPivot("))
    scalar_ref = _strip_device_attrs(_extract_block(factor, "__simt_callee__ inline float RefineScalarRoot("))
    vec_pre = "template <typename R, typename M>\n" + _strip_device_attrs(
        _extract_block(factor, "__simd_callee__ inline void PrescaleVectorSubnormalPivot(")
    )
    vec_ref = "template <typename R, typename M>\n" + _strip_device_attrs(
        _extract_block(factor, "__simd_callee__ inline void RefineFactorRoot(")
    )
    return "\n\n".join((constants, rem, scalar_pre, scalar_ref, vec_pre, vec_ref))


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


FTZ_CHECK_HEAD = r"""
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {
inline void CheckNotSubnormal(float v, const char* op) {
    if (std::isfinite(v) && v != 0.0f && std::fabs(v) < 0x1p-126f) {
        std::printf("FAIL ftz_%s: %a\n", op, v);
        std::abort();
    }
}

inline float CheckedBinOp(float a, float b, float r, const char* op) {
    CheckNotSubnormal(a, op);
    CheckNotSubnormal(b, op);
    CheckNotSubnormal(r, op);
    return r;
}

inline bool CheckedCmp(float a, float b, bool r, const char* op) {
    CheckNotSubnormal(a, op);
    CheckNotSubnormal(b, op);
    return r;
}
"""

SCALAR_DRIVER_HEAD = FTZ_CHECK_HEAD + r"""
struct FtzFloat {
    float val;
    FtzFloat(float v) : val(v) {}
    FtzFloat operator+(const FtzFloat& rhs) const { return FtzFloat(CheckedBinOp(val, rhs.val, val + rhs.val, "add")); }
    FtzFloat operator-(const FtzFloat& rhs) const { return FtzFloat(CheckedBinOp(val, rhs.val, val - rhs.val, "sub")); }
    FtzFloat operator*(float rhs) const { return FtzFloat(CheckedBinOp(val, rhs, val * rhs, "mul")); }
    FtzFloat operator*(const FtzFloat& rhs) const { return FtzFloat(CheckedBinOp(val, rhs.val, val * rhs.val, "mul")); }
    FtzFloat operator/(const FtzFloat& rhs) const { return FtzFloat(CheckedBinOp(val, rhs.val, val / rhs.val, "div")); }
    FtzFloat& operator+=(const FtzFloat& rhs) { val = CheckedBinOp(val, rhs.val, val + rhs.val, "addeq"); return *this; }
    FtzFloat& operator*=(float rhs) { val = CheckedBinOp(val, rhs, val * rhs, "muleq"); return *this; }
    FtzFloat operator-() const { CheckNotSubnormal(val, "neg"); return FtzFloat(-val); }
    bool operator==(float rhs) const { return CheckedCmp(val, rhs, val == rhs, "eq"); }
    bool operator==(int rhs) const { return CheckedCmp(val, static_cast<float>(rhs), val == rhs, "eq"); }
    bool operator>(float rhs) const { return CheckedCmp(val, rhs, val > rhs, "gt"); }
    bool operator>(int rhs) const { return CheckedCmp(val, static_cast<float>(rhs), val > rhs, "gt"); }
    bool operator<(float rhs) const { return CheckedCmp(val, rhs, val < rhs, "lt"); }
};

inline FtzFloat operator/(float lhs, const FtzFloat& rhs) {
    return FtzFloat(CheckedBinOp(lhs, rhs.val, lhs / rhs.val, "div"));
}

inline FtzFloat FtzSqrt(const FtzFloat& v) {
    CheckNotSubnormal(v.val, "sqrt_in");
    const float r = std::sqrt(v.val);
    CheckNotSubnormal(r, "sqrt_out");
    return FtzFloat(r);
}

inline FtzFloat FtzFma(const FtzFloat& a, const FtzFloat& b, const FtzFloat& c) {
    CheckNotSubnormal(a.val, "fma_a");
    CheckNotSubnormal(b.val, "fma_b");
    CheckNotSubnormal(c.val, "fma_c");
    const float r = std::fma(a.val, b.val, c.val);
    CheckNotSubnormal(r, "fma_out");
    return FtzFloat(r);
}

inline float RootRemainder(float input, float root);

inline FtzFloat FtzRootRem(const FtzFloat& p, const FtzFloat& r) {
    CheckNotSubnormal(p.val, "rem_p");
    CheckNotSubnormal(r.val, "rem_r");
    const float out = RootRemainder(p.val, r.val);
    CheckNotSubnormal(out, "rem_out");
    return FtzFloat(out);
}
"""

SCALAR_DRIVER_TAIL = r"""
}  // namespace

static int CheckPivot(float pivot, const char* name) {
    float inv = 0.0f;
    const float got = RefineScalarRoot(pivot, inv);
    FtzFloat invFtz(0.0f);
    const float gotFtz = RefineScalarRootFtz(FtzFloat(pivot), invFtz).val;
    const double expRoot = std::sqrt(static_cast<double>(pivot));
    const double expInv = 1.0 / expRoot;
    if (std::fabs(got - static_cast<float>(expRoot)) > 1e-6f * static_cast<float>(expRoot) + 0x1p-149f ||
        std::fabs(gotFtz - static_cast<float>(expRoot)) > 1e-6f * static_cast<float>(expRoot) + 0x1p-149f) {
        std::printf("FAIL %s root: got=%a ftz=%a exp=%a\n", name, got, gotFtz, static_cast<float>(expRoot));
        return 1;
    }
    if (std::fabs(inv - static_cast<float>(expInv)) > 1e-5f * static_cast<float>(expInv) ||
        std::fabs(invFtz.val - static_cast<float>(expInv)) > 1e-5f * static_cast<float>(expInv)) {
        std::printf("FAIL %s inv: got=%a ftz=%a exp=%a\n", name, inv, invFtz.val, static_cast<float>(expInv));
        return 1;
    }
    return 0;
}

int main() {
    int failures = 0;
    failures += CheckPivot(0x1p-149f, "min_sub");
    failures += CheckPivot(0x1p-148f, "sub_148");
    failures += CheckPivot(0x1p-140f, "sub_140");
    failures += CheckPivot(0x1p-127f, "sub_127");
    failures += CheckPivot(0x0.fffffep-126f, "max_sub");
    failures += CheckPivot(0x1p-126f, "min_norm");
    failures += CheckPivot(1.0f, "one");
    failures += CheckPivot(2.0f, "two");
    failures += CheckPivot(0x1.fffffep127f, "flt_max");
    for (float z : {0.0f, -0.0f}) {
        float zInv = 0.0f;
        const float zRoot = RefineScalarRoot(z, zInv);
        FtzFloat zInvFtz(0.0f);
        const float zRootFtz = RefineScalarRootFtz(FtzFloat(z), zInvFtz).val;
        if (zRoot != 0.0f || zRootFtz != 0.0f || !std::isinf(zInv) || std::signbit(zInv) || !std::isinf(zInvFtz.val)) {
            std::printf("FAIL zero=%a\n", z);
            ++failures;
        }
    }
    float nInv = 0.0f;
    if (!std::isnan(RefineScalarRoot(std::numeric_limits<float>::quiet_NaN(), nInv))) {
        std::printf("FAIL nan\n");
        ++failures;
    }
    float negInv = 0.0f;
    if (!std::isnan(RefineScalarRoot(-1.0f, negInv))) {
        std::printf("FAIL neg\n");
        ++failures;
    }
    float infInv = 0.0f;
    const float infRoot = RefineScalarRoot(std::numeric_limits<float>::infinity(), infInv);
    if (!std::isinf(infRoot) || std::signbit(infRoot) || infInv != 0.0f) {
        std::printf("FAIL inf: root=%a inv=%a\n", infRoot, infInv);
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""

SIMD_DRIVER_HEAD = FTZ_CHECK_HEAD + r"""
}  // namespace

namespace AscendC {
enum class CMPMODE { GT, LT };
namespace Reg {
static constexpr int kLanes = 8;

struct MaskReg {
    std::array<bool, kLanes> bits{};
};

template <typename T>
struct RegTensor {
    alignas(4) std::array<unsigned char, kLanes * 4> raw{};
    T Get(int i) const {
        T val{};
        std::memcpy(&val, raw.data() + i * 4, 4);
        return val;
    }
    void Set(int i, T val) {
        std::memcpy(raw.data() + i * 4, &val, 4);
    }
};

template <typename T, CMPMODE Mode>
inline void CompareScalar(MaskReg& dst, const RegTensor<T>& src, T val, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (!m.bits[i]) {
            dst.bits[i] = false;
            continue;
        }
        const T s = src.Get(i);
        if constexpr (std::is_same_v<T, float>) {
            CheckNotSubnormal(s, "vcmp_in");
            CheckNotSubnormal(val, "vcmp_scalar");
        }
        dst.bits[i] = (Mode == CMPMODE::GT) ? (s > val) : (s < val);
    }
}

inline void And(MaskReg& dst, const MaskReg& a, const MaskReg& b, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) dst.bits[i] = m.bits[i] && a.bits[i] && b.bits[i];
}

inline void Adds(RegTensor<uint32_t>& dst, const RegTensor<uint32_t>& src, uint32_t val, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (m.bits[i]) dst.Set(i, src.Get(i) + val);
    }
}

inline void Duplicate(RegTensor<float>& dst, float val) {
    CheckNotSubnormal(val, "vdup");
    for (int i = 0; i < kLanes; ++i) dst.Set(i, val);
}

inline void Move(RegTensor<float>& dst, const RegTensor<float>& src) {
    dst.raw = src.raw;
}

inline void Select(RegTensor<float>& dst, const RegTensor<float>& t, const RegTensor<float>& f, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) dst.Set(i, m.bits[i] ? t.Get(i) : f.Get(i));
}

inline void Neg(RegTensor<float>& dst, const RegTensor<float>& src, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (!m.bits[i]) continue;
        const float s = src.Get(i);
        CheckNotSubnormal(s, "vneg");
        dst.Set(i, -s);
    }
}

inline void Sqrt(RegTensor<float>& dst, const RegTensor<float>& src, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (!m.bits[i]) continue;
        const float s = src.Get(i);
        CheckNotSubnormal(s, "vsqrt_in");
        const float r = std::sqrt(s);
        CheckNotSubnormal(r, "vsqrt_out");
        dst.Set(i, r);
    }
}

inline void Add(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (m.bits[i]) dst.Set(i, CheckedBinOp(a.Get(i), b.Get(i), a.Get(i) + b.Get(i), "vadd"));
    }
}

inline void Sub(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (m.bits[i]) dst.Set(i, CheckedBinOp(a.Get(i), b.Get(i), a.Get(i) - b.Get(i), "vsub"));
    }
}

inline void Mul(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (m.bits[i]) dst.Set(i, CheckedBinOp(a.Get(i), b.Get(i), a.Get(i) * b.Get(i), "vmul"));
    }
}

inline void Muls(RegTensor<float>& dst, const RegTensor<float>& a, float val, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (m.bits[i]) dst.Set(i, CheckedBinOp(a.Get(i), val, a.Get(i) * val, "vmuls"));
    }
}

inline void Div(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (m.bits[i]) dst.Set(i, CheckedBinOp(a.Get(i), b.Get(i), a.Get(i) / b.Get(i), "vdiv"));
    }
}

inline void MulAddDst(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& m) {
    for (int i = 0; i < kLanes; ++i) {
        if (!m.bits[i]) continue;
        const float d = dst.Get(i), x = a.Get(i), y = b.Get(i);
        CheckNotSubnormal(d, "vfma_d");
        CheckNotSubnormal(x, "vfma_a");
        CheckNotSubnormal(y, "vfma_b");
        const float r = std::fma(x, y, d);
        CheckNotSubnormal(r, "vfma_out");
        dst.Set(i, r);
    }
}
}  // namespace Reg
}  // namespace AscendC

namespace {
"""

SIMD_DRIVER_TAIL = r"""
}  // namespace

static bool ValuesMatch(float got, float ref) {
    if (std::isnan(ref)) return std::isnan(got);
    if (std::isinf(ref)) return std::isinf(got) && std::signbit(got) == std::signbit(ref);
    if (ref == 0.0f) return got == 0.0f;
    return std::fabs(got - ref) <= 1e-5f * std::fabs(ref) + 0x1p-149f;
}

static int CheckSimdBatch(const std::array<float, AscendC::Reg::kLanes>& inputs,
                          const std::array<bool, AscendC::Reg::kLanes>& maskBits, const char* name) {
    using namespace AscendC::Reg;
    RegTensor<float> diag, inv, pivot, origPivot;
    MaskReg components;
    components.bits = maskBits;
    for (int i = 0; i < kLanes; ++i) pivot.Set(i, inputs[i]);
    origPivot = pivot;
    RefineFactorRoot(diag, inv, pivot, components);
    if (std::memcmp(pivot.raw.data(), origPivot.raw.data(), pivot.raw.size()) != 0) {
        std::printf("FAIL %s pivot mutated\n", name);
        return 1;
    }
    for (int i = 0; i < kLanes; ++i) {
        if (!maskBits[i]) continue;
        float refInv = 0.0f;
        const float refRoot = RefineScalarRoot(inputs[i], refInv);
        // RefineFactorRoot keeps negative-zero on the raw 1.0f / sqrt(-0.0f) = -Inf exceptional path.
        if (inputs[i] == 0.0f && std::signbit(inputs[i])) {
            refInv = -std::numeric_limits<float>::infinity();
        }
        const float gotRoot = diag.Get(i);
        const float gotInv = inv.Get(i);
        if (!ValuesMatch(gotRoot, refRoot) || !ValuesMatch(gotInv, refInv)) {
            std::printf("FAIL %s lane %d in=%a root=%a(ref=%a) inv=%a(ref=%a)\n",
                        name, i, inputs[i], gotRoot, refRoot, gotInv, refInv);
            return 1;
        }
    }
    return 0;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    int failures = 0;
    failures += CheckSimdBatch(
        {0x1p-149f, 0x1p-140f, 0x1p-127f, 0x0.fffffep-126f, 0x1p-126f, 1.0f, 2.0f, 0x1.fffffep127f},
        {true, true, true, true, true, true, true, true},
        "subnormal_and_normal");
    failures += CheckSimdBatch(
        {0.0f, -0.0f, -1.0f, inf, qnan, 0x1p-149f, 4.0f, 0x1p-149f},
        {true, true, true, true, true, true, true, false},
        "special_and_inactive");
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cpotrf_refine_scalar_root(optimization, tmp_path):
    _compile_and_run(SCALAR_DRIVER_HEAD + _build_scalar_source() + SCALAR_DRIVER_TAIL,
                     optimization, tmp_path, "cpotrf_refine_scalar_root_test")


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cpotrf_refine_factor_root_simd(optimization, tmp_path):
    _compile_and_run(SIMD_DRIVER_HEAD + _build_simd_source() + SIMD_DRIVER_TAIL,
                     optimization, tmp_path, "cpotrf_refine_factor_root_simd_test")
