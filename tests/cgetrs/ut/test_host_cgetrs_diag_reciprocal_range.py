# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile verbatim src/cgetrs/kernel/trsm_column_ops.hpp on Host and verify TrsmScaleDiagRow."""

import shutil
import subprocess
from pathlib import Path

import pytest

from common.cpp_source import CASES_RUNNER_TAIL, compile_driver

ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "src/cgetrs/kernel/trsm_column_ops.hpp"

KERNEL_OPERATOR_STUB = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef __aicore__
#define __aicore__
#endif

namespace AscendC {
enum class TPosition { VECCALC };
enum class QuePosition { VECIN };
enum class HardEvent { V_MTE3 };
struct BrcbRepeatParams { int a; int b; };
struct DataCopyParams { uint16_t a; uint16_t b; uint16_t c; uint16_t d; };

struct TPipe {
    uint32_t FetchEventID(HardEvent) { return 0; }
};
inline TPipe* GetTPipePtr() {
    static TPipe pipe;
    return &pipe;
}

template <typename T>
struct LocalTensor {
    T* data = nullptr;
    size_t len = 0;

    LocalTensor() = default;
    LocalTensor(T* ptr, size_t count) : data(ptr), len(count) {}

    LocalTensor operator[](size_t offset) const {
        return LocalTensor(data + offset, len > offset ? len - offset : 0);
    }
    T GetValue(size_t offset) const { return data[offset]; }
    template <typename U>
    LocalTensor<U> ReinterpretCast() const {
        return LocalTensor<U>(reinterpret_cast<U*>(data), len);
    }
};

template <typename T>
struct GlobalTensor {
    GlobalTensor operator[](uint64_t) const { return *this; }
};

template <QuePosition, int>
struct TQue {
    template <typename T>
    LocalTensor<T> AllocTensor() { return {}; }
    template <typename T>
    void EnQue(LocalTensor<T>&) {}
    template <typename T>
    void FreeTensor(LocalTensor<T>&) {}
};

template <TPosition>
struct TBuf {
    template <typename T>
    LocalTensor<T> Get() { return {}; }
};

template <TPosition, int>
struct TBufPool {
    template <typename Q>
    void InitBuffer(Q&, int, size_t) {}
    template <typename B>
    void InitBuffer(B&, size_t) {}
};

template <HardEvent>
inline void SetFlag(int32_t) {}
template <HardEvent>
inline void WaitFlag(int32_t) {}

template <typename T>
inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalar, int32_t count) {
    for (int32_t i = 0; i < count; ++i) {
        dst.data[i] = src.data[i] * scalar;
    }
}

template <typename T>
inline void Axpy(const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalar, int32_t count) {
    for (int32_t i = 0; i < count; ++i) {
        dst.data[i] += src.data[i] * scalar;
    }
}

template <typename T>
inline void DataCopy(const LocalTensor<T>&, const GlobalTensor<T>&, const DataCopyParams&) {}
template <typename T>
inline void DataCopy(const GlobalTensor<T>&, const LocalTensor<T>&, const DataCopyParams&) {}
template <typename T>
inline void Brcb(const LocalTensor<T>&, const LocalTensor<T>&, int, const BrcbRepeatParams&) {}
}  // namespace AscendC
"""

DRIVER = (
    r"""
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <vector>

#include "kernel_operator.h"
using namespace AscendC;
#include "src/cgetrs/kernel/trsm_column_ops.hpp"

namespace {
struct DiagCase {
    float sReal;
    float sImag;
    float aReal;
    float aImag;
    int unit;
    const char* name;
};

int CheckCase(const DiagCase& tc) {
    constexpr int blockM = 4;
    constexpr int blockN = 4;
    constexpr int rowIdx = 1;
    std::vector<float> triRealBuf(blockM * blockM, 0.0f);
    std::vector<float> triImagBuf(blockM * blockM, 0.0f);
    std::vector<float> aRealBuf(blockM * blockN, 0.0f);
    std::vector<float> aImagBuf(blockM * blockN, 0.0f);
    std::vector<float> aImagNegBuf(blockM * blockN, 0.0f);

    triRealBuf[rowIdx * blockM + rowIdx] = tc.sReal;
    triImagBuf[rowIdx * blockM + rowIdx] = tc.sImag;
    for (int col = 0; col < blockN; ++col) {
        aRealBuf[rowIdx * blockN + col] = tc.aReal;
        aImagBuf[rowIdx * blockN + col] = tc.aImag;
    }

    AscendC::LocalTensor<float> triReal(triRealBuf.data(), triRealBuf.size());
    AscendC::LocalTensor<float> triImag(triImagBuf.data(), triImagBuf.size());
    AscendC::LocalTensor<float> matAReal(aRealBuf.data(), aRealBuf.size());
    AscendC::LocalTensor<float> matAImag(aImagBuf.data(), aImagBuf.size());
    AscendC::LocalTensor<float> matAImagNeg(aImagNegBuf.data(), aImagNegBuf.size());

    TrsmScaleDiagRow(rowIdx, blockN, blockM, tc.unit, triReal, triImag, matAReal, matAImag, matAImagNeg);

    const float gotReal = aRealBuf[rowIdx * blockN];
    const float gotImag = aImagBuf[rowIdx * blockN];
    const bool expectNan = (tc.unit == 0) &&
        ((tc.sReal == 0.0f && tc.sImag == 0.0f) || std::isnan(tc.sReal) || std::isnan(tc.sImag) ||
         (std::isinf(tc.sReal) && std::isinf(tc.sImag)));
    if (expectNan) {
        if (!std::isnan(gotReal) || !std::isnan(gotImag)) {
            std::printf("FAIL nan/singular %s: got=(%g,%g)\n", tc.name, gotReal, gotImag);
            return 1;
        }
        return 0;
    }
    if (tc.unit == 0 && (std::isinf(tc.sReal) || std::isinf(tc.sImag))) {
        if (gotReal != 0.0f || gotImag != 0.0f) {
            std::printf("FAIL single-inf %s: got=(%g,%g)\n", tc.name, gotReal, gotImag);
            return 1;
        }
        return 0;
    }

    std::complex<double> expected = tc.unit == 1
        ? -std::complex<double>(tc.aReal, tc.aImag)
        : -std::complex<double>(tc.aReal, tc.aImag) / std::complex<double>(tc.sReal, tc.sImag);

    const double expMag = std::hypot(expected.real(), expected.imag());
    const double errMag = std::hypot(static_cast<double>(gotReal) - expected.real(),
                                     static_cast<double>(gotImag) - expected.imag());
    const double tol = 1e-5 * std::max(expMag, 1e-30) + 1e-36;
    if (!std::isfinite(gotReal) || !std::isfinite(gotImag) || errMag > tol) {
        std::printf("FAIL %s: s=(%g,%g) a=(%g,%g) exp=(%g,%g) got=(%g,%g) err=%g\n",
                    tc.name, tc.sReal, tc.sImag, tc.aReal, tc.aImag,
                    expected.real(), expected.imag(), gotReal, gotImag, errMag);
        return 1;
    }
    return 0;
}
}  // namespace

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float dmin = std::numeric_limits<float>::denorm_min();
    const float fmax = std::numeric_limits<float>::max();
    const DiagCase cases[] = {
        {0.0f, 0.0f, 3.0f, -4.0f, 1, "unit_diag"},
        {3.0f, 4.0f, 1.0f, -2.0f, 0, "normal_complex"},
        {-2.5f, 0.0f, 5.0f, 7.5f, 0, "normal_real"},
        {0.0f, -5.0f, 10.0f, -15.0f, 0, "normal_imag"},
        {1.85e19f, 0.0f, 1.85e19f, -1.85e19f, 0, "large_real_overflow_sq"},
        {0.0f, 2.0e19f, 2.0e19f, 4.0e19f, 0, "large_imag_overflow_sq"},
        {1.5e19f, 1.5e19f, 3.0e19f, 0.0f, 0, "large_balanced_overflow_sq"},
        {2.5e38f, 2.5e38f, 2.5e38f, -2.5e38f, 0, "near_flt_max_balanced"},
        {fmax, 0.0f, fmax, -fmax, 0, "flt_max_real_diag"},
        {0.0f, -fmax, fmax, fmax, 0, "flt_max_imag_diag"},
        {1.0e-23f, 0.0f, 2.0e-23f, -3.0e-23f, 0, "tiny_real_underflow_sq"},
        {0.0f, -1.0e-24f, 1.0e-24f, 2.0e-24f, 0, "tiny_imag_underflow_sq"},
        {1.0e-23f, 1.0e-23f, 2.0e-23f, 0.0f, 0, "tiny_balanced_underflow_sq"},
        {1.0e-37f, 2.0e-37f, 5.0e-37f, 0.0f, 0, "near_flt_min_scale"},
        {1.0e-40f, 0.0f, 0.0f, 0.0f, 0, "subnormal_real_zero_rhs"},
        {1.0e-40f, 2.0e-40f, 5.0e-40f, 0.0f, 0, "subnormal_complex_matching_rhs"},
        {0.0f, -1.0e-42f, 3.0e-42f, 4.0e-42f, 0, "subnormal_imag_diag"},
        {dmin, 0.0f, 2.0f * dmin, -dmin, 0, "denorm_min_real_diag"},
        {dmin, dmin, 2.0f * dmin, 0.0f, 0, "denorm_min_balanced_diag"},
        {0.0f, 0.0f, 1.0f, 2.0f, 0, "zero_diag_propagates_nan"},
        {qnan, 1.0f, 1.0f, 2.0f, 0, "nan_real_propagates"},
        {1.0f, qnan, 1.0f, 2.0f, 0, "nan_imag_propagates"},
        {qnan, 1.0e-40f, 1.0f, 2.0f, 0, "nan_real_subnormal_imag_propagates"},
        {inf, inf, 1.0f, 2.0f, 0, "both_inf_nan"},
        {inf, 1.0f, 1.0f, 2.0f, 0, "single_inf_zero"},
        {inf, 1.0e-40f, 1.0f, 2.0f, 0, "inf_real_subnormal_imag_zero"},
    };
"""
    + CASES_RUNNER_TAIL
)


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_trsm_scale_diag_row_reciprocal_range(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert HEADER.is_file(), f"missing target header: {HEADER}"
    assert compiler is not None, "a C++17 host compiler is required"

    (tmp_path / "kernel_operator.h").write_text(KERNEL_OPERATOR_STUB, encoding="utf-8")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "cgetrs_diag_test"

    compiled = compile_driver(compiler, driver, binary, optimization, (tmp_path, ROOT))
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
