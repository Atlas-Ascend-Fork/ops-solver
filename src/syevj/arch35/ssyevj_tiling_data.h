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

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace Syevj
{
constexpr int THREADS = 256;
constexpr int TILE = 16;
constexpr int PANEL = 2 * TILE;
constexpr int LOCAL_LIMIT = 64;
// One 32 x 256 FP32 strip of Q occupies 32 KiB in L0B.
constexpr int VECTOR_WIDTH = 256;

struct WorkerPlan
{
    int perGroup;
    int extraGroups;  // The first extraGroups matrices each get one more worker.
};

struct WavePlan
{
    int groups;
    WorkerPlan cube;
    WorkerPlan vector;

    constexpr int Blocks() const { return groups * cube.perGroup + cube.extraGroups; }
};

struct MixedPlan
{
    WavePlan full;
    WavePlan tail;

    constexpr int LaunchBlocks() const { return std::max(full.Blocks(), tail.Blocks()); }
};

// Keep the quotient and remainder together. Empty or invalid counts have no work to distribute.
constexpr std::div_t DivideCounts(int count, int divisor)
{
    if (count < 0 || divisor < 0) return {};
    if (divisor == 0) return {};
    std::div_t result{};
    result.quot = count / divisor;
    result.rem = count % divisor;
    return result;
}

constexpr WavePlan PlanWave(int groups, int available, int limitPerGroup)
{
    if (groups <= 0) return {};
    const int blocks = std::min(available, groups * limitPerGroup);
    // All workers meet at the same barriers, so the two AIVs in a block may serve different matrices.
    const auto cube = DivideCounts(blocks, groups);
    const auto vector = DivideCounts(2 * blocks, groups);
    return {groups, {cube.quot, cube.rem}, {vector.quot, vector.rem}};
}

constexpr int CeilDiv(int n, int d)
{
    const auto parts = DivideCounts(n, d);
    return parts.quot + (parts.rem != 0);
}

// Every stage waits for the slowest group. Estimate its panel passes and Cube updates in units
// of a Q strip update. Relative weights come from varying group sizes on Ascend 950.
constexpr int WaveCost(WavePlan wave, int panels, bool vectors)
{
    if (wave.groups == 0) return 0;
    const int passes = CeilDiv(panels, wave.vector.perGroup);
    const int pairs = panels * (panels - 1) / 2;
    const int strips = vectors ? panels * CeilDiv(panels * PANEL, VECTOR_WIDTH) : 0;
    const int updates = 2 * CeilDiv(pairs, wave.cube.perGroup) + CeilDiv(strips, wave.cube.perGroup);
    const int sync = wave.cube.extraGroups ? 3 : 1;
    return 12 * passes + updates + sync;
}

constexpr MixedPlan PlanMixedWaves(int panels, int batchSize, int available, bool vectors, int maxGroups)
{
    const int blocksPerMatrix = CeilDiv(panels, 2);
    if (batchSize <= 0 || blocksPerMatrix <= 0 || maxGroups <= 0) return {};
    const int limit = panels * panels;
    const auto plan = [=](int groups) -> MixedPlan
    {
        const int tailGroups = DivideCounts(batchSize, groups).rem;
        return {PlanWave(groups, available, limit), PlanWave(tailGroups, available, limit)};
    };
    // Start with one AIV per panel. Skip the search if the batch fits or one matrix uses all AIVs.
    const int capacity = std::min(batchSize, maxGroups);
    const int groups = std::clamp(DivideCounts(available, blocksPerMatrix).quot, 1, capacity);
    const MixedPlan initial = plan(groups);
    if (groups == capacity || panels >= 2 * available) return initial;

    const auto cost = [=](MixedPlan waves)
    {
        const int64_t fullWaves = DivideCounts(batchSize, waves.full.groups).quot;
        return fullWaves * WaveCost(waves.full, panels, vectors) + WaveCost(waves.tail, panels, vectors);
    };
    // Try at most one candidate per available block. Prefer fewer waves on a tie.
    MixedPlan best = initial;
    const int64_t initialCost = cost(initial);
    int64_t bestCost = initialCost;
    for (int g = std::min(available, capacity); g > 0; --g)
    {
        const MixedPlan candidate = plan(g);
        const int64_t candidateCost = cost(candidate);
        if (candidateCost < bestCost)
        {
            bestCost = candidateCost;
            best = candidate;
        }
    }
    // A balanced wave already runs without a short Cube group. Require a larger predicted
    // saving before trading it for multiple panel passes on the same AIV.
    const bool balanced = groups > 1 && initial.full.cube.extraGroups == 0;
    const int minSavingPct = balanced && best.full.vector.perGroup < panels ? 10 : 5;
    return bestCost * 100 <= initialCost * (100 - minSavingPct) ? best : initial;
}

// A nonnegative value represented as (fraction / 2^64) * 2^exponent.
struct Scaled
{
    uint64_t fraction;
    int exponent;
};

struct LaunchParams
{
    int n;               // Original matrix order.
    int lda;             // Column stride in A.
    int order;           // Padded to an even order or a whole number of tile pairs.
    int upper;           // Read the upper triangle when set.
    int vectors;         // Accumulate eigenvectors when set.
    int sortEig;         // Always enabled for the single-matrix API.
    int batchSize;       // Number of matrices in the batch.
    int groupCount;      // Concurrent mixed groups. Zero selects the vector-only kernel.
    int workStride;      // Workspace floats per matrix.
    int reuseWorkspace;  // Reuse one wave only if the full mixed workspace cannot fit in lwork.
    int rotationOffset;  // Offset of the block rotations in work. Zero for a UB-only solve.
    int workers;         // Number of workers of this core type assigned to this matrix.
    int worker;          // Local AIV or AIC index within a matrix, set on device.
    int maxSweeps;
    Scaled toleranceSquared;
};

// Reuse the rotation storage after the last sweep. The Host reconstructs the
// absolute residual in double precision, including values outside FP32 range.
struct Result
{
    float offScale;
    float offSum;
    float scale;
    int sweeps;
};

constexpr int RESULT_FLOATS = sizeof(Result) / sizeof(float);

void Launch(LaunchParams shape, float* a, float* w, float* work, int* info, uint32_t blocks, MixedPlan plan,
            void* stream);
}  // namespace Syevj
