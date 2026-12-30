# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: ComplexBatchVector::NormalizePivot avoids 1/score overflow and FTZ underflow NaN."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

DRIVER = r"""#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

#define __NPU_ARCH__ 3510
#define __simd_vf__
#define __simd_callee__
#define __aicore__
#define __ubuf__
#define __gm__

struct ComplexSolverShape {
    int n;
    int batch;
};

constexpr int EVENT_ID0 = 0;
enum PipeType { PIPE_V };

namespace AscendC {
enum class CMPMODE { EQ, GT, LT };
enum class TPosition { VECCALC };
enum class HardEvent { V_MTE2, MTE2_V, V_S, V_MTE3, MTE3_V };

inline bool& FtzMode()
{
    static bool enabled = false;
    return enabled;
}

inline float Flush(float v)
{
    if (FtzMode() && std::isfinite(v) && v != 0.0f && std::fabs(v) < FLT_MIN) {
        return std::copysign(0.0f, v);
    }
    return v;
}

namespace Reg {
constexpr int LANES = 64;

enum class MemType { VEC_STORE, VEC_LOAD };

struct MaskReg {
    uint32_t count = LANES;
    std::array<bool, LANES> active{};
};

template <typename T>
struct RegTensor {
    std::array<T, LANES> v{};
};

template <typename T>
inline MaskReg UpdateMask(uint32_t count)
{
    MaskReg m;
    m.count = count > LANES ? LANES : count;
    for (uint32_t k = 0; k < LANES; ++k) m.active[k] = k < m.count;
    return m;
}

template <MemType, MemType>
inline void LocalMemBar() {}

template <typename T>
inline void LoadAlign(RegTensor<T>& dst, const T* src)
{
    for (int k = 0; k < LANES; ++k) dst.v[k] = src[k];
}

template <typename T>
inline void StoreAlign(T* dst, const RegTensor<T>& src, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst[k] = src.v[k];
    }
}

template <typename T>
inline void Duplicate(RegTensor<T>& dst, T val)
{
    for (int k = 0; k < LANES; ++k) dst.v[k] = val;
}

inline void Arange(RegTensor<int32_t>& dst, int32_t start)
{
    for (int k = 0; k < LANES; ++k) dst.v[k] = start + k;
}

inline void Abs(RegTensor<float>& dst, const RegTensor<float>& src, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = std::fabs(src.v[k]);
    }
}

inline void Max(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = a.v[k] >= b.v[k] ? a.v[k] : b.v[k];
    }
}

template <typename T>
inline void Add(RegTensor<T>& dst, const RegTensor<T>& a, const RegTensor<T>& b, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = a.v[k] + b.v[k];
    }
}

template <typename T>
inline void Adds(RegTensor<T>& dst, const RegTensor<T>& a, T s, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = a.v[k] + s;
    }
}

template <typename T>
inline void Sub(RegTensor<T>& dst, const RegTensor<T>& a, const RegTensor<T>& b, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = a.v[k] - b.v[k];
    }
}

inline void Mul(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = Flush(Flush(a.v[k]) * Flush(b.v[k]));
    }
}

inline void MulAddDst(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = Flush(Flush(dst.v[k]) + Flush(Flush(a.v[k]) * Flush(b.v[k])));
    }
}

template <typename T>
inline void Muls(RegTensor<T>& dst, const RegTensor<T>& a, T s, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = a.v[k] * s;
    }
}

inline int& FloatDivCount()
{
    static int count = 0;
    return count;
}

inline void Div(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& mask)
{
    ++FloatDivCount();
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = Flush(Flush(a.v[k]) / Flush(b.v[k]));
    }
}

inline void Div(RegTensor<int32_t>& dst, const RegTensor<int32_t>& a, const RegTensor<int32_t>& b, const MaskReg& mask)
{
    for (int k = 0; k < LANES; ++k) {
        if (mask.active[k]) dst.v[k] = a.v[k] / b.v[k];
    }
}

template <typename T, CMPMODE M>
inline void Compares(MaskReg& dst, const RegTensor<T>& a, T s, const MaskReg& mask)
{
    dst.count = mask.count;
    for (int k = 0; k < LANES; ++k) {
        if (!mask.active[k]) {
            dst.active[k] = false;
        } else if constexpr (M == CMPMODE::EQ) {
            dst.active[k] = (a.v[k] == s);
        } else if constexpr (M == CMPMODE::LT) {
            dst.active[k] = (a.v[k] < s);
        } else {
            dst.active[k] = (a.v[k] > s);
        }
    }
}

template <typename T, CMPMODE M>
inline void Compare(MaskReg& dst, const RegTensor<T>& a, const RegTensor<T>& b, const MaskReg& mask)
{
    dst.count = mask.count;
    for (int k = 0; k < LANES; ++k) {
        if (!mask.active[k]) {
            dst.active[k] = false;
        } else if constexpr (M == CMPMODE::EQ) {
            dst.active[k] = (a.v[k] == b.v[k]);
        } else {
            dst.active[k] = (a.v[k] > b.v[k]);
        }
    }
}

inline void And(MaskReg& dst, const MaskReg& a, const MaskReg& b, const MaskReg& mask)
{
    dst.count = mask.count;
    for (int k = 0; k < LANES; ++k) dst.active[k] = mask.active[k] && a.active[k] && b.active[k];
}

template <typename T>
inline void Select(RegTensor<T>& dst, const RegTensor<T>& a, const RegTensor<T>& b, const MaskReg& cond)
{
    for (int k = 0; k < LANES; ++k) dst.v[k] = cond.active[k] ? a.v[k] : b.v[k];
}

template <typename T>
inline void Gather(RegTensor<T>&, const T*, const RegTensor<uint32_t>&, const MaskReg&) {}

template <typename T>
inline void Scatter(T*, const RegTensor<T>&, const RegTensor<uint32_t>&, const MaskReg&) {}
}  // namespace Reg

template <typename T>
struct LocalTensor {
    LocalTensor() = default;
    LocalTensor(TPosition, uint32_t, int) {}
    LocalTensor operator[](int) const { return {}; }
    uintptr_t GetPhyAddr() const { return 0; }
    T GetValue(int) const { return T(0); }
};

template <typename T>
struct GlobalTensor {
    void SetGlobalBuffer(T*) {}
    GlobalTensor operator[](int) const { return {}; }
};

struct DataCopyExtParams {
    uint16_t a;
    uint32_t b;
    uint32_t c;
    uint32_t d;
    uint32_t e;
};

template <typename T>
struct DataCopyPadExtParams {
    bool a;
    uint8_t b;
    uint8_t c;
    T d;
};

template <HardEvent>
inline void SetFlag(int) {}
template <HardEvent>
inline void WaitFlag(int) {}
template <PipeType>
inline void PipeBarrier() {}
template <typename T>
inline void Duplicate(LocalTensor<T>, T, int) {}
template <typename T>
inline void DataCopyPad(LocalTensor<T>, GlobalTensor<T>, DataCopyExtParams, DataCopyPadExtParams<T>) {}
template <typename T>
inline void DataCopyPad(GlobalTensor<T>, LocalTensor<T>, DataCopyExtParams) {}
template <typename T>
inline void Gather(LocalTensor<T>, LocalTensor<T>, LocalTensor<uint32_t>, size_t, int) {}
template <typename T>
inline void Scatter(LocalTensor<T>, LocalTensor<T>, LocalTensor<uint32_t>, size_t, int) {}
inline int GetBlockIdx() { return 0; }
inline int GetBlockNum() { return 1; }
}  // namespace AscendC

template <auto Fn, typename... Args>
inline void asc_vf_call(Args&&...) {}

#include "src/utils/complex_solver_batch_vector.hpp"

static void VerifyCase(bool ftz, const std::array<float, 8>& rIn, const std::array<float, 8>& iIn,
                       const std::array<double, 8>& expR, const std::array<double, 8>& expI,
                       const std::array<int, 8>& expStatus, const std::array<bool, 8>& exactTol)
{
    AscendC::FtzMode() = ftz;
    std::array<float, 64> realBuf{};
    std::array<float, 64> imagBuf{};
    std::array<float, 128> divBuf{};
    std::array<int, 64> statusBuf{};
    for (int g = 0; g < 8; ++g) {
        realBuf[g] = rIn[g];
        imagBuf[g] = iIn[g];
    }
    auto mask = AscendC::Reg::UpdateMask<float>(8);
    AscendC::Reg::FloatDivCount() = 0;
    ComplexBatchVector::NormalizePivot<8>(1, 0, realBuf.data(), imagBuf.data(), divBuf.data(), statusBuf.data(), mask);
    assert(AscendC::Reg::FloatDivCount() == 2);

    for (int g = 0; g < 8; ++g) {
        assert(statusBuf[g] == expStatus[g]);
        assert(std::isfinite(divBuf[g]));
        assert(std::isfinite(divBuf[8 + g]));
        if (exactTol[g]) {
            const double absR = std::fabs(expR[g]);
            const double absI = std::fabs(expI[g]);
            if (absR == 0.0) {
                assert(divBuf[g] == 0.0f);
            } else {
                assert(std::fabs(static_cast<double>(divBuf[g]) - expR[g]) <= 1e-4 * absR);
            }
            if (absI == 0.0) {
                assert(divBuf[8 + g] == 0.0f);
            } else {
                assert(std::fabs(static_cast<double>(divBuf[8 + g]) - expI[g]) <= 1e-4 * absI);
            }
        }
    }
}

int main()
{
    // IEEE-754 mode: subnormal pivots, normal/zero pivots, boundary 2^+-64 pivots,
    // and extreme large pivots in (FLT_MAX/2, FLT_MAX] whose exact reciprocal is a finite subnormal.
    const std::array<int, 8> expStatus = {0, 0, 0, 0, 0, 1, 0, 0};
    const std::array<float, 8> rIeee = {2.0e-39f, 1.5e-39f, 3.0e38f, FLT_MAX, 0x1p64f, 0.0f, 0x1p-64f, 3.0f};
    const std::array<float, 8> iIeee = {2.0e-39f, 2.5e-39f, 3.0e38f, FLT_MAX, 0x1p64f, 0.0f, -0x1p-64f, 4.0f};
    std::array<double, 8> expR{};
    std::array<double, 8> expI{};
    for (int g = 0; g < 8; ++g) {
        if (expStatus[g] != 0) {
            expR[g] = 1.0;
            expI[g] = 0.0;
        } else {
            const double r = rIeee[g];
            const double i = iIeee[g];
            const double denom = r * r + i * i;
            expR[g] = r / denom;
            expI[g] = -i / denom;
        }
    }
    const std::array<bool, 8> allExact = {true, true, true, true, true, true, true, true};
    VerifyCase(false, rIeee, iIeee, expR, expI, expStatus, allExact);

    // FTZ mode: normal large pivots including (FLT_MAX/2, FLT_MAX] and 8.5e37 (normal reciprocal > FLT_MIN)
    // must stay finite (never 0 * Inf = NaN) and keep exact accuracy whenever the true reciprocal is normal.
    const std::array<float, 8> rFtz = {8.5e37f, 2.0e38f, 3.0e38f, 3.0f, FLT_MAX, 0.0f, 1.0e20f, 1.0e-20f};
    const std::array<float, 8> iFtz = {0.0f, 2.0e38f, 3.0e38f, 4.0f, FLT_MAX, 0.0f, -1.0e20f, 2.0e-20f};
    std::array<double, 8> expRFtz{};
    std::array<double, 8> expIFtz{};
    for (int g = 0; g < 8; ++g) {
        if (expStatus[g] != 0) {
            expRFtz[g] = 1.0;
            expIFtz[g] = 0.0;
        } else {
            const double r = rFtz[g];
            const double i = iFtz[g];
            const double denom = r * r + i * i;
            expRFtz[g] = r / denom;
            expIFtz[g] = -i / denom;
        }
    }
    const std::array<bool, 8> ftzExact = {true, false, false, true, false, true, true, true};
    VerifyCase(true, rFtz, iFtz, expRFtz, expIFtz, expStatus, ftzExact);
    return 0;
}
"""


def test_cmatinv_batched_normalize_pivot_avoids_reciprocal_nan(tmp_path):
    """Verify NormalizePivot preserves finite inverses on subnormal and large FTZ pivots."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for cmatinv_batched pivot host test")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER, encoding="utf-8")
    exe = tmp_path / "cmatinv_batched_pivot"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Werror",
            "-I" + str(ROOT),
            str(driver),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)
