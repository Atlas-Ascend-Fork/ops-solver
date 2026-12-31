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

#include "../../utils/jacobi/jacobi_batch_plan.h"
#include "../../utils/jacobi/jacobi_convergence.h"

namespace Syevj
{
constexpr int THREADS = 256;
constexpr int TILE = 16;
constexpr int PANEL = 2 * TILE;
constexpr int LOCAL_LIMIT = 64;
// One 32 x 256 FP32 strip of Q occupies 32 KiB in L0B.
constexpr int VECTOR_WIDTH = 256;

using Jacobi::Result;
using Jacobi::Scaled;
using JacobiBatch::CeilDiv;
using JacobiBatch::DivideCounts;
using JacobiBatch::MixedPlan;
using JacobiBatch::PlanWave;
using JacobiBatch::WavePlan;
using JacobiBatch::WorkerPlan;

constexpr MixedPlan PlanMixedWaves(int panels, int batchSize, int available, bool vectors, int maxGroups)
{
    const int strips = vectors ? panels * CeilDiv(panels * PANEL, VECTOR_WIDTH) : 0;
    return JacobiBatch::PlanMixedWaves(panels, batchSize, available, strips, maxGroups);
}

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

constexpr int RESULT_FLOATS = sizeof(Result) / sizeof(float);

void Launch(LaunchParams shape, float* a, float* w, float* work, int* info, uint32_t blocks, MixedPlan plan,
            void* stream);
}  // namespace Syevj
