# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify Complex LU DMA transfers avoid 16-bit DataCopyExtParams stride truncation."""

import shutil
import subprocess
from pathlib import Path

import pytest

from common.cpp_source import compile_driver

ROOT = Path(__file__).resolve().parents[3]
DMA_HEADER = ROOT / "src/utils/complex_solver_dma.hpp"

KERNEL_OPERATOR_STUB = r"""
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef __aicore__
#define __aicore__
#endif

namespace AscendC {
enum class TPosition { VECCALC, VECIN };
enum class HardEvent { V_MTE2, MTE2_V, V_MTE3, MTE3_V };

struct DataCopyExtParams {
    uint16_t blockCount = 0;
    uint32_t blockLen = 0;
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    uint32_t rsv = 0;
};

template <typename T>
struct DataCopyPadExtParams {
    bool isPad = false;
    uint8_t leftPadding = 0;
    uint8_t rightPadding = 0;
    T paddingValue = 0;
};

template <typename T>
struct LocalTensor {
    T* base = nullptr;
    uint32_t len = 0;

    LocalTensor() = default;
    LocalTensor(TPosition, uint32_t phyAddr, uint32_t count)
        : base(reinterpret_cast<T*>(static_cast<uintptr_t>(phyAddr))), len(count) {}
    LocalTensor(T* ptr, uint32_t count) : base(ptr), len(count) {}

    LocalTensor operator[](size_t offset) const {
        return LocalTensor(base + offset, len > offset ? static_cast<uint32_t>(len - offset) : 0U);
    }
    uintptr_t GetPhyAddr() const { return reinterpret_cast<uintptr_t>(base); }
};

template <typename T>
struct GlobalTensor {
    T* base = nullptr;

    void SetGlobalBuffer(T* ptr) { base = ptr; }
    T GetValue(uint64_t index) const { return base[index]; }
    GlobalTensor operator[](uint64_t offset) const {
        GlobalTensor next;
        next.base = base + offset;
        return next;
    }
};

template <HardEvent>
inline void SetFlag(uint32_t) {}
template <HardEvent>
inline void WaitFlag(uint32_t) {}

inline uint32_t g_dataCopyPadCalls = 0;
inline uint16_t g_lastBlockCount = 0;

inline void ResetDmaStats() {
    g_dataCopyPadCalls = 0;
    g_lastBlockCount = 0;
}

// Model real NPU DataCopyPad hardware behavior: srcStride/dstStride registers truncate to 16 bits.
template <typename T>
inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                        const DataCopyExtParams& cp, const DataCopyPadExtParams<T>&) {
    ++g_dataCopyPadCalls;
    g_lastBlockCount = cp.blockCount;
    const uint16_t hwSrcGapBytes = static_cast<uint16_t>(cp.srcStride);
    const uint16_t hwDstGapBlocks = static_cast<uint16_t>(cp.dstStride);
    const size_t colBytes = cp.blockLen;
    const size_t colElems = colBytes / sizeof(T);
    const size_t ubStrideBytes = ((colBytes + 31) / 32) * 32 + static_cast<size_t>(hwDstGapBlocks) * 32;
    const size_t gmStrideBytes = colBytes + hwSrcGapBytes;
    const auto* srcBytes = reinterpret_cast<const uint8_t*>(src.base);
    auto* dstBytes = reinterpret_cast<uint8_t*>(dst.base);
    for (uint16_t col = 0; col < cp.blockCount; ++col) {
        std::memcpy(dstBytes + static_cast<size_t>(col) * ubStrideBytes,
                    srcBytes + static_cast<size_t>(col) * gmStrideBytes,
                    colElems * sizeof(T));
    }
}

template <typename T>
inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                        const DataCopyExtParams& cp) {
    ++g_dataCopyPadCalls;
    g_lastBlockCount = cp.blockCount;
    const uint16_t hwSrcGapBlocks = static_cast<uint16_t>(cp.srcStride);
    const uint16_t hwDstGapBytes = static_cast<uint16_t>(cp.dstStride);
    const size_t colBytes = cp.blockLen;
    const size_t colElems = colBytes / sizeof(T);
    const size_t ubStrideBytes = ((colBytes + 31) / 32) * 32 + static_cast<size_t>(hwSrcGapBlocks) * 32;
    const size_t gmStrideBytes = colBytes + hwDstGapBytes;
    const auto* srcBytes = reinterpret_cast<const uint8_t*>(src.base);
    auto* dstBytes = reinterpret_cast<uint8_t*>(dst.base);
    for (uint16_t col = 0; col < cp.blockCount; ++col) {
        std::memcpy(dstBytes + static_cast<size_t>(col) * gmStrideBytes,
                    srcBytes + static_cast<size_t>(col) * ubStrideBytes,
                    colElems * sizeof(T));
    }
}
}  // namespace AscendC
"""

HARNESS_PREAMBLE = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernel_operator.h"

#ifndef __gm__
#define __gm__
#endif
#ifndef __ubuf__
#define __ubuf__
#endif

struct aclFloatComplex {
    float real;
    float imag;
};

struct ComplexSolverShape {
    int n = 0;
    int lda = 0;
    int ldc = 0;
    int batch = 1;
};

struct ComplexSolverUpdateGeometry {
    int lastRow = 0;
};

struct dim3 {
    uint32_t x, y, z;
};

constexpr int COMPLEX_SOLVER_LU_VECTOR_BYTES = 128 * 1024;
constexpr uint32_t EVENT_ID0 = 0;
constexpr uint32_t EVENT_ID1 = 1;

namespace ComplexSolverKernel {
inline __gm__ aclFloatComplex* MatrixPointer(__gm__ uint8_t* ptr, int) {
    return reinterpret_cast<__gm__ aclFloatComplex*>(reinterpret_cast<__gm__ uint64_t*>(ptr)[0]);
}
}  // namespace ComplexSolverKernel

template <typename Ptr>
inline __ubuf__ const float* PtrFn(Ptr p) { return reinterpret_cast<const float*>(p.GetPhyAddr()); }
#define Ptr PtrFn
"""

WRAPPERS_TEMPLATE = """
namespace TestDiagonalVector {{
namespace A = AscendC;
constexpr int MAX_COLUMNS = 32;
{diag_transfer}
}}

namespace TestLuVector {{
namespace A = AscendC;
struct Pack {{}};
struct Unpack {{}};
inline int g_vecUnpackCalls = 0;
inline int g_vecUnpackCols = 0;
inline int g_vecUnpackRows = 0;
inline std::vector<float> g_vecCaptured;
template <typename Kernel, typename... Args>
inline void asc_vf_call(dim3, Args...) {{}}
template <>
inline void asc_vf_call<Pack>(dim3, const float*, const float* xr, const float*, const int*,
                                int, int) {{
    // Pack mock: StoreInverseTile reads ar directly, pre-populated in caller.
    (void)xr;
}}
template <>
inline void asc_vf_call<Unpack>(dim3, const float* stage, const float*, const float*, int n, int,
                                  int rows, int rowBase, int live) {{
    ++g_vecUnpackCalls;
    g_vecUnpackCols = n;
    g_vecUnpackRows = std::max(g_vecUnpackRows, rowBase + live);
    if (g_vecCaptured.size() < static_cast<size_t>(n) * n * 2) {{
        g_vecCaptured.assign(static_cast<size_t>(n) * n * 2, -1.0f);
    }}
    for (int col = 0; col < n; ++col) {{
        for (int r = 0; r < live; ++r) {{
            const size_t src = (static_cast<size_t>(col) * rows + r) * 2;
            const size_t dst = (static_cast<size_t>(col) * n + rowBase + r) * 2;
            g_vecCaptured[dst] = stage[src];
            g_vecCaptured[dst + 1] = stage[src + 1];
        }}
    }}
}}
{store_inverse_tile}
template <int Rows>
struct Wrapper {{
    {lu_vec_inverse_load}
}};
}}

namespace TestLuTriangle {{
namespace A = AscendC;
template <bool Upper>
struct Unpack {{}};
inline int g_triUnpackCalls = 0;
inline std::vector<float> g_triCaptured;
template <typename Kernel, typename... Args>
inline void asc_vf_call(dim3, const float* stage, const float*, const float*, int n, int pitch,
                        int columnBase, int columns) {{
    ++g_triUnpackCalls;
    g_triCaptured.resize(static_cast<size_t>(n) * n * 2, -1.0f);
    for (int c = 0; c < columns; ++c) {{
        for (int r = 0; r < n; ++r) {{
            const size_t src = (static_cast<size_t>(c) * pitch + r) * 2;
            const size_t dst = (static_cast<size_t>(columnBase + c) * n + r) * 2;
            g_triCaptured[dst] = stage[src];
            g_triCaptured[dst + 1] = stage[src + 1];
        }}
    }}
}}
{lu_tri_inverse_load}
}}

namespace TestCube {{
using namespace ComplexSolverKernel;
static constexpr int CM = 32;
static constexpr int CN = 64;
static constexpr int STAGE_OFFSET = 0;
static constexpr int STAGE_FLOATS = 32 * 32 * 2;
static constexpr int RESULT_OFFSET = 4096 * sizeof(float);
struct StoreCubeVf {{}};
inline __gm__ aclFloatComplex* CubeMatrix(__gm__ uint8_t* c, int, bool) {{
    return reinterpret_cast<__gm__ aclFloatComplex*>(c);
}}
inline float g_cubeStorePattern[32 * 32 * 2] = {{0}};
template <typename Kernel>
inline void asc_vf_call(dim3, float* stage, float*, int rows, int cols) {{
    for (int col = 0; col < cols; ++col) {{
        for (int row = 0; row < rows; ++row) {{
            const size_t idx = (static_cast<size_t>(col) * CM + row) * 2;
            stage[idx] = g_cubeStorePattern[idx];
            stage[idx + 1] = g_cubeStorePattern[idx + 1];
        }}
    }}
}}
struct CubeWrapper {{
    {copy_cube_panel}
    {write_cube_result}
}};
}}

struct CachedPermuteTestWrap {{
    static {cached_permute_load}
}};
"""

DRIVER_MAIN = r"""
namespace {
float EncodeVal(int col, int row, int imagPart) {
    return static_cast<float>(col * 1000 + row * 2 + imagPart + 1);
}

int VerifyStageLoaded(const std::vector<float>& stage, int ubPitch, int rows, int cols,
                      int firstCol, int firstRow, const char* tag) {
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            const size_t idx = (static_cast<size_t>(col) * ubPitch + row) * 2;
            const float expR = EncodeVal(firstCol + col, firstRow + row, 0);
            const float expI = EncodeVal(firstCol + col, firstRow + row, 1);
            if (stage[idx] != expR || stage[idx + 1] != expI) {
                std::printf("FAIL load %s (col=%d, row=%d): exp=(%g,%g) got=(%g,%g)\n",
                            tag, col, row, expR, expI, stage[idx], stage[idx + 1]);
                return 1;
            }
        }
    }
    return 0;
}

int VerifyGmStored(const std::vector<aclFloatComplex>& gm, int ld, int rows, int cols,
                   int firstCol, int firstRow, const char* tag) {
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            const size_t idx = static_cast<size_t>(firstCol + col) * ld + (firstRow + row);
            const float expR = EncodeVal(col, row, 0);
            const float expI = EncodeVal(col, row, 1);
            if (gm[idx].real != expR || gm[idx].imag != expI) {
                std::printf("FAIL store %s (col=%d, row=%d): exp=(%g,%g) got=(%g,%g)\n",
                            tag, col, row, expR, expI, gm[idx].real, gm[idx].imag);
                return 1;
            }
        }
    }
    return 0;
}

void FillGm(std::vector<aclFloatComplex>& gm, int ld, int cols) {
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < ld; ++row) {
            gm[static_cast<size_t>(col) * ld + row] = {EncodeVal(col, row, 0), EncodeVal(col, row, 1)};
        }
    }
}

void FillStage(std::vector<float>& stage, int ubPitch, int rows, int cols) {
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            const size_t idx = (static_cast<size_t>(col) * ubPitch + row) * 2;
            stage[idx] = EncodeVal(col, row, 0);
            stage[idx + 1] = EncodeVal(col, row, 1);
        }
    }
}

int CheckStrideCase(int rows, int cols, int ldGap, int firstCol, int firstRow) {
    const int ld = rows + ldGap;
    const bool expectSingleShot = static_cast<uint64_t>(ldGap) * 8ULL <= 0xffffULL && cols > 1;
    std::vector<aclFloatComplex> gm(static_cast<size_t>(firstCol + cols + rows) * ld, {-9.0f, -9.0f});
    FillGm(gm, ld, firstCol + cols);
    AscendC::GlobalTensor<float> gmTensor;
    gmTensor.SetGlobalBuffer(reinterpret_cast<float*>(gm.data()) +
                             (static_cast<uint64_t>(firstCol) * ld + firstRow) * 2);

    int failures = 0;

    // 1. ComplexDiagonalVector::Transfer (load & store)
    {
        std::vector<float> stage(cols * 32 * 2, -1.0f);
        AscendC::LocalTensor<float> stageTensor(stage.data(), static_cast<uint32_t>(stage.size()));
        AscendC::ResetDmaStats();
        TestDiagonalVector::Transfer(stageTensor, gmTensor, cols, rows, ld, true);
        failures += VerifyStageLoaded(stage, 32, rows, cols, firstCol, firstRow, "DiagVecLoad");
        if (expectSingleShot && AscendC::g_lastBlockCount != cols) {
            std::printf("FAIL DiagVecLoad fast path expected blockCount=%d got=%d\n", cols, AscendC::g_lastBlockCount);
            ++failures;
        }
        if (static_cast<uint64_t>(ldGap) * 8ULL > 0xffffULL &&
            (AscendC::g_lastBlockCount != 1 || AscendC::g_dataCopyPadCalls != static_cast<uint32_t>(cols))) {
            std::printf("FAIL DiagVecLoad fallback expected %d single-col calls, got calls=%u last=%u\n",
                        cols, AscendC::g_dataCopyPadCalls, AscendC::g_lastBlockCount);
            ++failures;
        }

        std::vector<aclFloatComplex> outGm(static_cast<size_t>(firstCol + cols) * ld, {-7.0f, -7.0f});
        AscendC::GlobalTensor<float> outTensor;
        outTensor.SetGlobalBuffer(reinterpret_cast<float*>(outGm.data()) +
                                  (static_cast<uint64_t>(firstCol) * ld + firstRow) * 2);
        FillStage(stage, 32, rows, cols);
        AscendC::ResetDmaStats();
        TestDiagonalVector::Transfer(stageTensor, outTensor, cols, rows, ld, false);
        failures += VerifyGmStored(outGm, ld, rows, cols, firstCol, firstRow, "DiagVecStore");
    }

    // 2. ComplexLuVector::Inverse::Load & StoreInverseTile
    {
        constexpr int ubRows = 32;
        std::vector<float> stage(cols * ubRows * 2, -1.0f);
        std::vector<float> ar(cols * ubRows, 0.0f);
        std::vector<float> ai(cols * ubRows, 0.0f);
        std::vector<float> xr(cols * ubRows * 2, -1.0f);
        std::vector<int> targets(cols, 0);
        AscendC::LocalTensor<float> stageTensor(stage.data(), static_cast<uint32_t>(stage.size()));
        AscendC::LocalTensor<float> arTensor(ar.data(), static_cast<uint32_t>(ar.size()));
        AscendC::LocalTensor<float> aiTensor(ai.data(), static_cast<uint32_t>(ai.size()));
        AscendC::LocalTensor<float> xrTensor(xr.data(), static_cast<uint32_t>(xr.size()));
        AscendC::LocalTensor<int> targetsTensor(targets.data(), static_cast<uint32_t>(targets.size()));
        ComplexSolverShape shape{cols, ld, ld, 1};
        uint64_t inPtrs[1] = {reinterpret_cast<uint64_t>(gm.data())};
        AscendC::ResetDmaStats();
        TestLuVector::Wrapper<ubRows> luWrapper;
        luWrapper.Load(shape, reinterpret_cast<uint8_t*>(inPtrs), 0, stageTensor, arTensor, aiTensor, cols);
        failures += VerifyStageLoaded(stage, ubRows, std::min(ubRows, cols), cols, 0, 0, "LuVecLoad");

        std::vector<aclFloatComplex> outGm(static_cast<size_t>(cols) * ld, {-7.0f, -7.0f});
        uint64_t outPtrs[1] = {reinterpret_cast<uint64_t>(outGm.data())};
        FillStage(xr, ubRows, std::min(ubRows, cols), cols);
        AscendC::ResetDmaStats();
        TestLuVector::StoreInverseTile<ubRows>(shape, reinterpret_cast<uint8_t*>(outPtrs), 0, 0,
                                               xrTensor, arTensor, aiTensor, targetsTensor);
        failures += VerifyGmStored(outGm, ld, std::min(ubRows, cols), cols, 0, 0, "LuVecStore");
    }

    // 3. ComplexLuTriangle::Inverse::Load
    {
        const int pitch = ((rows + 3) / 4) * 4 + 4;
        std::vector<float> stage(32 * pitch * 2, -1.0f);
        std::vector<float> ar(rows * rows, 0.0f), ai(rows * rows, 0.0f);
        AscendC::LocalTensor<float> stageTensor(stage.data(), static_cast<uint32_t>(stage.size()));
        AscendC::LocalTensor<float> arTensor(ar.data(), static_cast<uint32_t>(ar.size()));
        AscendC::LocalTensor<float> aiTensor(ai.data(), static_cast<uint32_t>(ai.size()));
        ComplexSolverShape shape{rows, ld, ld, 1};
        uint64_t inPtrs[1] = {reinterpret_cast<uint64_t>(gm.data())};
        AscendC::ResetDmaStats();
        auto* rawPtrs = reinterpret_cast<uint8_t*>(inPtrs);
        TestLuTriangle::Load<true>(shape, rawPtrs, 0, stageTensor, arTensor, aiTensor, pitch);
        failures += VerifyStageLoaded(stage, pitch, rows, rows, 0, 0, "LuTriLoad");
    }

    // 4. CubePipeline::CopyCubePanel & WriteCubeResult
    {
        constexpr int cap = 32;
        std::vector<float> stage(cols * cap * 2, -1.0f);
        AscendC::LocalTensor<float> stageTensor(stage.data(), static_cast<uint32_t>(stage.size()));
        AscendC::ResetDmaStats();
        TestCube::CubeWrapper::CopyCubePanel(stageTensor, gm.data(), firstRow, firstCol, rows, cols, ld, cap);
        failures += VerifyStageLoaded(stage, cap, rows, cols, firstCol, firstRow, "CubeCopyPanel");

        std::vector<aclFloatComplex> outGm(static_cast<size_t>(firstCol + cols) * ld, {-7.0f, -7.0f});
        std::vector<float> storage(8192, -1.0f);
        for (int col = 0; col < cols; ++col) {
            for (int row = 0; row < rows; ++row) {
                const size_t idx = (static_cast<size_t>(col) * cap + row) * 2;
                TestCube::g_cubeStorePattern[idx] = EncodeVal(col, row, 0);
                TestCube::g_cubeStorePattern[idx + 1] = EncodeVal(col, row, 1);
            }
        }
        ComplexSolverShape shape{firstCol + cols, ld, ld, 1};
        ComplexSolverUpdateGeometry geometry{firstRow + rows};
        AscendC::ResetDmaStats();
        TestCube::CubeWrapper::WriteCubeResult(shape, geometry, reinterpret_cast<uint8_t*>(outGm.data()),
                                               false, 0, firstRow, firstCol, 0, storage.data());
        failures += VerifyGmStored(outGm, ld, rows, cols, firstCol, firstRow, "CubeWriteResult");
    }

    // 5. CachedPermuteMatrix DMA Load (via wrapper using vector stage)
    {
        const int pitch = ((rows + 3) / 4) * 4;
        std::vector<float> stage(rows * pitch * 2, -1.0f);
        int infoArr[1] = {0};
        uint64_t ptrs[1] = {reinterpret_cast<uint64_t>(gm.data())};
        ComplexSolverShape shape{rows, ld, ld, 1};
        AscendC::ResetDmaStats();
        CachedPermuteTestWrap::CachedPermuteMatrix(shape, nullptr, reinterpret_cast<uint8_t*>(ptrs),
                                                   infoArr, true, 0, stage.data());
        failures += VerifyStageLoaded(stage, pitch, rows, rows, 0, 0, "CachedPermuteLoad");
    }

    return failures;
}

int CheckMultiTileAndAlignment(int order, int ldGap) {
    const int ld = order + ldGap;
    std::vector<aclFloatComplex> gm(static_cast<size_t>(order) * ld, {-9.0f, -9.0f});
    FillGm(gm, ld, order);
    uint64_t inPtrs[1] = {reinterpret_cast<uint64_t>(gm.data())};
    int failures = 0;

    // Exercise n > 32 multi-iteration Load in ComplexLuVector (row += 32) & partial-tile StoreInverseTile.
    constexpr int ubRows = 32;
    std::vector<float> stage(order * ubRows * 2, -1.0f);
    std::vector<float> ar(order * order, 0.0f), ai(order * order, 0.0f);
    AscendC::LocalTensor<float> stageTensor(stage.data(), static_cast<uint32_t>(stage.size()));
    AscendC::LocalTensor<float> arTensor(ar.data(), static_cast<uint32_t>(ar.size()));
    AscendC::LocalTensor<float> aiTensor(ai.data(), static_cast<uint32_t>(ai.size()));
    ComplexSolverShape shape{order, ld, ld, 1};

    TestLuVector::g_vecUnpackCalls = 0;
    TestLuVector::g_vecUnpackRows = 0;
    TestLuVector::g_vecCaptured.clear();
    TestLuVector::Wrapper<ubRows> luVec;
    luVec.Load(shape, reinterpret_cast<uint8_t*>(inPtrs), 0, stageTensor, arTensor, aiTensor, order);
    const int expVecCalls = (order + ubRows - 1) / ubRows;
    if (TestLuVector::g_vecUnpackCalls != expVecCalls) {
        std::printf("FAIL LuVecMulti calls=%d exp=%d\n", TestLuVector::g_vecUnpackCalls, expVecCalls);
        ++failures;
    }
    for (int col = 0; col < order; ++col) {
        for (int row = 0; row < order; ++row) {
            const size_t idx = (static_cast<size_t>(col) * order + row) * 2;
            if (TestLuVector::g_vecCaptured[idx] != EncodeVal(col, row, 0) ||
                TestLuVector::g_vecCaptured[idx + 1] != EncodeVal(col, row, 1)) {
                std::printf("FAIL LuVecMulti (order=%d col=%d row=%d): exp=(%g,%g) got=(%g,%g)\n",
                            order, col, row, EncodeVal(col, row, 0), EncodeVal(col, row, 1),
                            TestLuVector::g_vecCaptured[idx], TestLuVector::g_vecCaptured[idx + 1]);
                ++failures;
                break;
            }
        }
    }

    // StoreInverseTile across every 32-row tile including trailing partial tile (live = order - first).
    std::vector<aclFloatComplex> outGm(static_cast<size_t>(order) * ld, {-7.0f, -7.0f});
    uint64_t outPtrs[1] = {reinterpret_cast<uint64_t>(outGm.data())};
    std::vector<float> xr(order * ubRows * 2, -1.0f);
    std::vector<int> targets(order, 0);
    AscendC::LocalTensor<float> xrTensor(xr.data(), static_cast<uint32_t>(xr.size()));
    AscendC::LocalTensor<int> targetsTensor(targets.data(), static_cast<uint32_t>(targets.size()));
    for (int first = 0; first < order; first += ubRows) {
        const int live = std::min(ubRows, order - first);
        for (int col = 0; col < order; ++col) {
            for (int r = 0; r < live; ++r) {
                const size_t idx = (static_cast<size_t>(col) * ubRows + r) * 2;
                xr[idx] = EncodeVal(col, first + r, 0);
                xr[idx + 1] = EncodeVal(col, first + r, 1);
            }
        }
        TestLuVector::StoreInverseTile<ubRows>(
            shape, reinterpret_cast<uint8_t*>(outPtrs), 0, first, xrTensor, arTensor, aiTensor, targetsTensor);
    }
    failures += VerifyGmStored(outGm, ld, order, order, 0, 0, "LuVecMultiStore");

    // Exercise n > 32 multi-iteration Load in ComplexLuTriangle (column += 32).
    const int triPitch = ComplexSolverKernel::AlignedComplexRows(order) + 4;
    std::vector<float> triStage(32 * triPitch * 2, -1.0f);
    AscendC::LocalTensor<float> triStageTensor(triStage.data(), static_cast<uint32_t>(triStage.size()));
    TestLuTriangle::g_triUnpackCalls = 0;
    TestLuTriangle::g_triCaptured.clear();
    TestLuTriangle::Load<true>(
        shape, reinterpret_cast<uint8_t*>(inPtrs), 0, triStageTensor, arTensor, aiTensor, triPitch);
    if (TestLuTriangle::g_triUnpackCalls != expVecCalls) {
        std::printf("FAIL LuTriMulti calls=%d exp=%d\n", TestLuTriangle::g_triUnpackCalls, expVecCalls);
        ++failures;
    }
    failures += VerifyStageLoaded(TestLuTriangle::g_triCaptured, order, order, order, 0, 0, "LuTriMulti");

    // Unaligned ubPitch (not multiple of 4) must bypass strided /4 truncation via per-column fallback.
    const int oddRows = 5;
    const int unalignedPitch = 6;
    std::vector<float> oddStage(order * unalignedPitch * 2, -1.0f);
    AscendC::LocalTensor<float> oddStageTensor(oddStage.data(), static_cast<uint32_t>(oddStage.size()));
    AscendC::GlobalTensor<float> gmStart;
    gmStart.SetGlobalBuffer(reinterpret_cast<float*>(gm.data()));
    AscendC::ResetDmaStats();
    ComplexSolverKernel::LoadComplexColumns(oddStageTensor, gmStart, 4, oddRows, ld, unalignedPitch);
    if (AscendC::g_lastBlockCount != 1) {
        std::printf("FAIL unaligned ubPitch expected fallback blockCount=1 got=%u\n", AscendC::g_lastBlockCount);
        ++failures;
    }
    failures += VerifyStageLoaded(oddStage, unalignedPitch, oddRows, 4, 0, 0, "UnalignedUbPitchLoad");
    return failures;
}
}  // namespace

int main() {
    int failures = 0;
    failures += CheckStrideCase(5, 5, 0, 0, 0);
    failures += CheckStrideCase(7, 7, 8191, 2, 3);
    failures += CheckStrideCase(5, 5, 8192, 1, 2);
    failures += CheckStrideCase(13, 13, 8200, 3, 5);
    failures += CheckMultiTileAndAlignment(33, 8191);
    failures += CheckMultiTileAndAlignment(33, 8192);
    failures += CheckMultiTileAndAlignment(65, 8200);
    return failures == 0 ? 0 : 1;
}
"""


def extract_function_block(text: str, signature_prefix: str) -> str:
    """Extract a function or method definition starting from an optional template<> line."""
    sig_pos = text.index(signature_prefix)
    line_start = text.rfind("\n", 0, sig_pos) + 1
    prev_end = text.rfind("\n", 0, max(line_start - 1, 0)) + 1
    start = (
        prev_end
        if text[prev_end:line_start].strip().startswith("template")
        else line_start
    )
    brace = text.index("{", sig_pos)
    depth = 0
    for idx in range(brace, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = idx + 1
                return text[start:end_idx]
    raise AssertionError(f"Unclosed brace for {signature_prefix}")


def _adapt_host_stage(block: str, old_expr: str, new_expr: str) -> str:
    """Replace UB phyAddr constructor calls for 64-bit Host execution."""
    return block.replace(old_expr, new_expr).replace(
        old_expr.replace("\n", "\r\n"), new_expr
    )


def _read_source(rel_path):
    """Read a production source file as UTF-8 text."""
    return (ROOT / rel_path).read_text(encoding="utf-8")


def _extract_cached_permute_load(cgetri_blocked):
    """Extract CachedPermuteMatrix and adapt its VECCALC stage for 64-bit Host."""
    cached_full = extract_function_block(
        cgetri_blocked, "__aicore__ inline void CachedPermuteMatrix("
    )
    cut_marker = "AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);"
    cut_end = cached_full.index(cut_marker) + len(cut_marker)
    return _adapt_host_stage(
        cached_full[:cut_end] + "\n}",
        "AscendC::LocalTensor<float> stage(AscendC::TPosition::VECCALC,\n"
        "                                      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(memory)),\n"
        "                                      COMPLEX_SOLVER_LU_VECTOR_BYTES / sizeof(float));",
        "AscendC::LocalTensor<float> stage(memory, COMPLEX_SOLVER_LU_VECTOR_BYTES / sizeof(float));",
    )


def _extract_production_blocks() -> dict[str, str]:
    """Read and extract all 7 Complex LU strided DMA call sites from production files."""
    cgetri_blocked = _read_source("src/cgetri/cgetri_blocked_kernel.cpp")
    cube = _read_source("src/utils/complex_solver_cube.cpp")
    diag = _read_source("src/utils/complex_solver_diagonal_vector.hpp")
    tri = _read_source("src/utils/complex_solver_lu_triangle.hpp")
    lu_vec = _read_source("src/utils/complex_solver_lu_vector.hpp")

    old_cube_stage = (
        "AscendC::LocalTensor<float> stage(AscendC::TPosition::VECIN,\n"
        "                                          "
        "static_cast<uint32_t>(reinterpret_cast<uintptr_t>(storage + STAGE_OFFSET)),\n"
        "                                          STAGE_FLOATS);"
    )
    write_cube = _adapt_host_stage(
        extract_function_block(
            cube,
            "static __aicore__ inline void WriteCubeResult(ComplexSolverShape shape",
        ),
        old_cube_stage,
        "AscendC::LocalTensor<float> stage(storage + STAGE_OFFSET, STAGE_FLOATS);",
    )
    cached_load = _extract_cached_permute_load(cgetri_blocked)
    lu_vec_pos = lu_vec.index("class Inverse")
    lu_tri_pos = tri.index("class Inverse")
    lu_vec_tail = lu_vec[lu_vec_pos:]
    lu_tri_tail = tri[lu_tri_pos:]
    load_sig = "__aicore__ inline void Load(ComplexSolverShape shape"
    store_sig = "__aicore__ inline void StoreInverseTile(ComplexSolverShape shape"
    return {
        "diag_transfer": extract_function_block(
            diag, "__aicore__ inline void Transfer(A::LocalTensor<float> stage"
        ),
        "store_inverse_tile": extract_function_block(lu_vec, store_sig),
        "lu_vec_inverse_load": extract_function_block(lu_vec_tail, load_sig),
        "lu_tri_inverse_load": extract_function_block(lu_tri_tail, load_sig),
        "copy_cube_panel": extract_function_block(
            cube, "static __aicore__ inline void CopyCubePanel("
        ),
        "write_cube_result": write_cube,
        "cached_permute_load": cached_load,
    }


def build_extracted_sources() -> str:
    """Assemble the standalone Host C++ driver source containing all extracted sites."""
    dma_include = (
        '#include "src/utils/complex_solver_dma.hpp"\n' if DMA_HEADER.is_file() else ""
    )
    blocks = _extract_production_blocks()
    return HARNESS_PREAMBLE + "\n" + dma_include + WRAPPERS_TEMPLATE.format(**blocks)


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_complex_lu_16bit_dma_stride_fallback(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    (tmp_path / "kernel_operator.h").write_text(KERNEL_OPERATOR_STUB, encoding="utf-8")
    driver = tmp_path / "driver.cpp"
    driver.write_text(build_extracted_sources() + DRIVER_MAIN, encoding="utf-8")
    binary = tmp_path / "complex_lu_dma_test"

    compiled = compile_driver(compiler, driver, binary, optimization, (tmp_path, ROOT))
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
