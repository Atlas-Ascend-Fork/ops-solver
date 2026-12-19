# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: large-m panel pivot selection avoids 8192.0f sentinel."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REAL_LU_HPP = ROOT / "src" / "utils" / "kernel" / "real_lu.hpp"
BLOCKED_CPP = ROOT / "src" / "sgetrf" / "real_lu_blocked_kernel.cpp"

PREAMBLE = r"""#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#define REAL_LU_REGISTER_LAYOUT_950 1
#define __NPU_ARCH__ 3510
#define __DAV_VEC__ 1
#define __aicore__
#define __ubuf__
#define __VEC_SCOPE__
template <typename T>
struct LocalTensor {
    T* ptr = nullptr;
    uintptr_t GetPhyAddr() const { return reinterpret_cast<uintptr_t>(ptr); }
};
enum class CMPMODE { GE, GT, EQ, NE };
namespace MicroAPI {
enum class DataCopyMode { DATA_BLOCK_COPY };
enum class ReduceType { MAX, MIN };
enum class HighLowPart { LOWEST };
enum class MemType { VEC_STORE, VEC_LOAD };
template <typename T>
struct RegTensor { T lane[64]{}; };
struct MaskReg { bool bit[64]{}; };
enum class MaskPattern { ALL, VL1 };
template <typename T, MaskPattern P = MaskPattern::ALL>
inline MaskReg CreateMask() {
    MaskReg m{};
    if (P == MaskPattern::VL1) { m.bit[0] = true; }
    else { for (int i = 0; i < 64; ++i) { m.bit[i] = true; } }
    return m;
}
template <typename T>
inline MaskReg UpdateMask(uint32_t& rem) {
    MaskReg m{};
    uint32_t n = rem < 64U ? rem : 64U;
    for (uint32_t i = 0; i < n; ++i) { m.bit[i] = true; }
    rem -= n;
    return m;
}
template <typename T>
inline void Duplicate(RegTensor<T>& dst, T val, MaskReg m) {
    for (int i = 0; i < 64; ++i) { if (m.bit[i]) { dst.lane[i] = val; } }
}
template <typename T, HighLowPart>
inline void Duplicate(RegTensor<T>& dst, const RegTensor<T>& src, MaskReg m) {
    for (int i = 0; i < 64; ++i) { if (m.bit[i]) { dst.lane[i] = src.lane[0]; } }
}
template <typename T>
inline void Arange(RegTensor<T>& dst, T start) {
    for (int i = 0; i < 64; ++i) { dst.lane[i] = start + static_cast<T>(i); }
}
template <typename T, DataCopyMode>
inline void LoadAlign(RegTensor<T>& dst, const T* src, uint32_t, MaskReg m) {
    for (int i = 0; i < 64; ++i) { if (m.bit[i]) { dst.lane[i] = src[i]; } }
}
template <typename T>
inline void StoreAlign(T* dst, const RegTensor<T>& src, MaskReg m) {
    for (int i = 0; i < 64; ++i) { if (m.bit[i]) { dst[i] = src.lane[i]; } }
}
template <typename T>
inline void Abs(RegTensor<T>& dst, const RegTensor<T>& src, MaskReg m) {
    for (int i = 0; i < 64; ++i) {
        if (m.bit[i]) { dst.lane[i] = std::fabs(src.lane[i]); }
    }
}
template <typename T, CMPMODE M>
inline void CompareScalar(MaskReg& out, const RegTensor<T>& a, T val, MaskReg mask) {
    for (int i = 0; i < 64; ++i) {
        if (!mask.bit[i]) { out.bit[i] = false; continue; }
        if (M == CMPMODE::GE) { out.bit[i] = a.lane[i] >= val; }
        else if (M == CMPMODE::EQ) { out.bit[i] = a.lane[i] == val; }
        else if (M == CMPMODE::GT) { out.bit[i] = a.lane[i] > val; }
    }
}
template <typename T, CMPMODE M>
inline void Compare(MaskReg& out, const RegTensor<T>& a, const RegTensor<T>& b,
                    MaskReg mask) {
    for (int i = 0; i < 64; ++i) {
        if (!mask.bit[i]) { out.bit[i] = false; continue; }
        if (M == CMPMODE::GT) { out.bit[i] = a.lane[i] > b.lane[i]; }
        else if (M == CMPMODE::EQ) { out.bit[i] = a.lane[i] == b.lane[i]; }
        else if (M == CMPMODE::NE) { out.bit[i] = a.lane[i] != b.lane[i]; }
    }
}
inline void MaskAnd(MaskReg& out, MaskReg a, MaskReg b, MaskReg m) {
    for (int i = 0; i < 64; ++i) { out.bit[i] = m.bit[i] && a.bit[i] && b.bit[i]; }
}
template <typename T>
inline void Select(RegTensor<T>& dst, const RegTensor<T>& a, const RegTensor<T>& b,
                   MaskReg m) {
    for (int i = 0; i < 64; ++i) { dst.lane[i] = m.bit[i] ? a.lane[i] : b.lane[i]; }
}
template <typename T>
inline void Adds(RegTensor<T>& dst, const RegTensor<T>& src, T v, MaskReg m) {
    for (int i = 0; i < 64; ++i) { if (m.bit[i]) { dst.lane[i] = src.lane[i] + v; } }
}
template <ReduceType R>
inline void Reduce(RegTensor<float>& dst, const RegTensor<float>& src, MaskReg m) {
    float acc = src.lane[0];
    for (int i = 1; i < 64; ++i) {
        if (!m.bit[i]) { continue; }
        const float v = src.lane[i];
        if (std::isnan(acc) || std::isnan(v)) {
            acc = std::numeric_limits<float>::quiet_NaN();
        } else {
            acc = (R == ReduceType::MAX) ? std::max(acc, v) : std::min(acc, v);
        }
    }
    dst.lane[0] = acc;
}
template <MemType, MemType> inline void LocalMemBar() {}
}
"""

DRIVER = r"""
int main() {
    const int rows = 10000;
    std::vector<float> col(rows + 64, 0.5f);
    std::vector<float> out(64, -1.0f);
    col[9000] = 9.0f;
    FactorLocalArgMaximum({out.data()}, {col.data()}, 0, rows);
    assert(out[0] == 9000.0f);

    col[9500] = 9.0f;
    FactorLocalArgMaximum({out.data()}, {col.data()}, 0, rows);
    assert(out[0] == 9000.0f);

    col[9000] = std::numeric_limits<float>::quiet_NaN();
    FactorLocalArgMaximum({out.data()}, {col.data()}, 0, rows);
    assert(out[0] == static_cast<float>(rows));

    std::vector<float> scratch(1040, -1.0f);
    std::fill(col.begin(), col.end(), 1.0f);
    col[9000] = 7.0f;
    col[9100] = 7.0f;
    PanelMaximumIndices({scratch.data()}, {col.data()}, 8960, 8960, 1040, 7.0f);
    assert(scratch[40] == 9000.0f);
    assert(scratch[140] == 9100.0f);
    assert(scratch[0] == 10000.0f);
    return 0;
}
"""


def _slice_function(path: Path, signature_prefix: str) -> str:
    """Extract a top-level function definition by brace matching."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out, depth, started = [], 0, False
    for line in lines:
        if not started and signature_prefix in line:
            started = True
        if started:
            out.append(line)
            depth += line.count("{") - line.count("}")
            if depth == 0 and "}" in line:
                break
    assert out and depth == 0, f"Failed to slice {signature_prefix}"
    return "\n".join(out) + "\n"


def test_panel_pivot_handles_rows_above_8192(tmp_path):
    """Verify FactorLocalArgMaximum and PanelMaximumIndices work for rows > 8192."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for large-m panel pivot test")
    fn1 = _slice_function(REAL_LU_HPP, "void FactorLocalArgMaximum(")
    fn2 = _slice_function(BLOCKED_CPP, "void PanelMaximumIndices(")
    src = tmp_path / "panel_pivot.cpp"
    exe = tmp_path / "panel_pivot"
    src.write_text(PREAMBLE + fn1 + fn2 + DRIVER, encoding="utf-8")
    cmd = [compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
