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
#include "../../utils/jacobi/jacobi_batch_plan.h"
#include "../../utils/jacobi/jacobi_convergence.h"
#include "cann_ops_solver_common.h"

namespace Cheevj
{
using Jacobi::Result;
using Jacobi::Scaled;

constexpr int THREADS = 256;
constexpr int TILE = 16;
constexpr int PANEL = 2 * TILE;
constexpr int VECTOR_WIDTH = 128;

struct LaunchParams
{
    int n;
    int lda;
    int order;  // Even in UB, multiple of PANEL in GM.
    int upper;
    int vectors;
    int sortEig;
    int batchSize;
    int workStride;           // Complex elements per matrix, zero for a batch of scalars.
    int reuseWorkspace;       // When set, only one wave of workspace is allocated.
    uint32_t rotationOffset;  // Float offset after the split planes and diagonal corrections.
    int worker;
    int workers;
    int maxSweeps;
    Scaled toleranceSquared;
};

void Launch(LaunchParams shape, aclsolverFloatComplex* a, float* w, aclsolverFloatComplex* work, int* info,
            uint32_t blocks, JacobiBatch::MixedPlan mixed, void* stream);
}  // namespace Cheevj
