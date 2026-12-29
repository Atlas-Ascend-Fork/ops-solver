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

#include <cstdint>

namespace Syevj
{
constexpr int THREADS = 256;
constexpr int TILE = 16;
constexpr int PANEL = 2 * TILE;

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
    int rotationOffset;  // Offset of the block rotations in work. Zero for a UB-only solve.
    int vectorCores;     // AIV workers, including both sub-blocks per mixed block.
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

void Launch(LaunchParams shape, float* a, float* w, float* work, int* info, uint32_t blocks, void* stream);
}  // namespace Syevj
