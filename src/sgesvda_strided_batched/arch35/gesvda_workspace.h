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
#include <climits>
#include <cstdint>

namespace GesvdaLayout
{
constexpr int localFloats = 128 * 1024 / sizeof(float);
struct Plan
{
    int blocks;
    int64_t stride;
    int64_t errors;
};

// Called on the host after checking that one slot fits in the public int lwork.
inline Plan Make(int64_t floats, int width, int batches, int capacity)
{
    int blocks = batches < 32 ? batches : 32;
    if (floats <= localFloats) return {blocks, 0, floats};
    // Leave a cache line between private slots even for an offset workspace.
    const int64_t stride = ((floats + 15) / 16 + 1) * 16;
    const int64_t available = int64_t(capacity) * width - batches;
    if (blocks > available / stride) blocks = static_cast<int>(available / stride);
    if (blocks <= 1) return {1, 0, floats};
    return {blocks, stride, blocks * stride};
}
}  // namespace GesvdaLayout
