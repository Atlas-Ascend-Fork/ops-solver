/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cfloat>
#include <cstdint>

namespace Xsytrs
{
constexpr int LANES = 32;
constexpr int WARP_MAX_ROWS = 4096;
// A full complex tile and its shared pivot indices occupy 128 KiB + 16 KiB in UB.
constexpr uint32_t MAX_WARPS = 16;
constexpr int RHS_TILE_ELEMENTS = 16384;
static_assert(RHS_TILE_ELEMENTS >= 2 * WARP_MAX_ROWS, "Grouped tiles require at least two columns");

struct RhsPlan
{
    uint32_t blocks;
    uint32_t warps;
};

inline constexpr bool UseTiledSolve(int64_t n) { return n > WARP_MAX_ROWS; }

inline constexpr uint32_t RhsWarpCapacity(uint64_t rows)
{
    if (rows == 0)
    {
        return 0;
    }
    // Reduce the column count only when a full group would exceed the UB tile.
    if (rows > WARP_MAX_ROWS)
    {
        return 1;
    }
    if (rows <= RHS_TILE_ELEMENTS / MAX_WARPS)
    {
        return MAX_WARPS;
    }
    return static_cast<uint32_t>(RHS_TILE_ELEMENTS / rows);
}

inline constexpr RhsPlan PlanRhs(int64_t n, int64_t nrhs, uint32_t cores)
{
    const uint32_t capacity = n < 0 ? 0U : RhsWarpCapacity(static_cast<uint64_t>(n));
    if (capacity == 0 || nrhs <= 0)
    {
        return {0, 0};
    }
    const uint32_t available = cores == 0 ? LANES : cores;
    const uint32_t blocks = nrhs < available ? static_cast<uint32_t>(nrhs) : available;
    const int64_t warps = 1 + (nrhs - 1) / blocks;
    return {blocks, warps > capacity ? capacity : static_cast<uint32_t>(warps)};
}

inline constexpr bool UseWarpSolve(int64_t n, int64_t nrhs) { return n >= LANES && nrhs > 0; }

constexpr int SINGLE_MIN_ROWS = 512;
constexpr int MAX_PANEL_RHS = 8;
constexpr int SINGLE_PANEL = 64;
constexpr int UPDATE_LANES = 128;

inline constexpr bool UseSingleRhs(int64_t n, int64_t nrhs, uint32_t cores)
{
    return nrhs == 1 && n >= SINGLE_MIN_ROWS && cores != 1;
}

// Divide the AIV budget evenly. A column must have at least two blocks to benefit.
inline constexpr uint32_t PanelCores(int64_t nrhs, uint32_t cores)
{
    if (nrhs < 1 || nrhs > MAX_PANEL_RHS)
    {
        return 0;
    }
    return (cores == 0 ? LANES : cores) / static_cast<uint32_t>(nrhs);
}

inline constexpr bool UseFewRhs(int64_t n, int64_t nrhs, uint32_t cores)
{
    return n >= SINGLE_MIN_ROWS && nrhs >= 2 && PanelCores(nrhs, cores) >= 2;
}

inline constexpr uint32_t SingleBlocks(int64_t rows, uint32_t cores)
{
    if (rows <= 0)
    {
        return 0;
    }
    const int64_t needed = 1 + (rows - 1) / UPDATE_LANES;
    const uint32_t capacity = cores == 0 ? LANES : cores;
    return needed < capacity ? static_cast<uint32_t>(needed) : capacity;
}

#ifdef OPS_SOLVER_BK_SIMT
#define PANEL_INLINE __simt_callee__ inline
#else
#define PANEL_INLINE inline
#endif
// The low bits of info select full-column solves. The next bits mark deferred
// tail sums for the ordered panel solve, one bit per RHS.
PANEL_INLINE int DeferredBit(int column) { return 1 << (MAX_PANEL_RHS + column); }

PANEL_INLINE bool DeferTail(float re, float im)
{
    // Leave room for the unmodified RHS. Unordered comparisons also defer NaNs.
    constexpr float limit = FLT_MAX * 0.5F;
    return !(re >= -limit && re <= limit && im >= -limit && im <= limit);
}

// Leave room for INT_MAX complex terms with individually representable products.
// Scale before multiplying, preferring the factor when its magnitude exceeds one.
constexpr float DOT_DOWN = 0x1p-33F;
constexpr float DOT_UP = 0x1p33F;

PANEL_INLINE float ScaledProduct(float a, float b)
{
    return (a < -1.0F || a > 1.0F) ? (a * DOT_DOWN) * b : a * (b * DOT_DOWN);
}

// A product of two finite floats may exceed FLT_MAX before it cancels.
// Keep those terms at 2^-160 (two 2^-80 operands). The ratio to the
// ordinary 2^-33 accumulator is 2^127, exactly representable in FP32.
struct PanelSum
{
    float regular;
    float wide;

    PANEL_INLINE void Add(float a, float b)
    {
        const float term = ScaledProduct(a, b);
        constexpr float limit = FLT_MAX * DOT_DOWN;
        if (term >= -limit && term <= limit)
        {
            regular += term;
        }
        else
        {
            wide += (a * 0x1p-80F) * (b * 0x1p-80F);
        }
    }

    PANEL_INLINE float SubtractFrom(float rhs) const
    {
        const float sum = regular + wide * 0x1p127F;
        return sum == 0.0F ? rhs : (rhs * DOT_DOWN - sum) * DOT_UP;
    }
};

// Interleave columns so adjacent blocks work on the same part of the factor.
struct PanelGroup
{
    int column;
    int rank;
    int size;
};

PANEL_INLINE PanelGroup PanelAssignment(int block, int blocks, int columns)
{
    if (columns == 1)
    {
        return {0, block, blocks};
    }
    if (columns <= 0)
    {
        return {0, 0, 0};
    }
    return {block % columns, block / columns, blocks / columns};
}

// A run of equal negative pivots may describe more than one pair.
template <class Column>
PANEL_INLINE int PanelBoundary(const Column& col, int cut)
{
    if (cut <= 0 || cut >= col.a.n)
    {
        return cut;
    }
    const int64_t p = col.Pivot(cut);
    int first = cut;
    while (p < 0 && first > 0 && col.Pivot(first - 1) == p)
    {
        --first;
    }
    return cut + (cut - first) % 2;
}

#undef PANEL_INLINE

void LaunchPack(void* stream, bool upper, bool complexData, int64_t n, const void* a, int64_t lda, void* packed,
                int64_t first, int64_t count);

void Launch(void* stream, bool upper, bool complexData, int64_t n, int64_t nrhs, const float* a, int64_t lda,
            const int64_t* pivots, float* b, int64_t ldb, int* info);
}  // namespace Xsytrs
