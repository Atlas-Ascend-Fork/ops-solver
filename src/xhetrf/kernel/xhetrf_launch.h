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

namespace Xhetrf
{
// Leave a short tail to the cooperative block, including the last ipiv slot.
inline constexpr int64_t ParallelSteps(int64_t n) { return n > 128 ? n - 64 : 0; }

inline constexpr uint32_t UpdateBlocks(int64_t remaining, uint32_t cores)
{
    if (remaining <= 0)
    {
        return 0;
    }
    constexpr int64_t columnsPerBlock = 16;
    const uint32_t available = cores == 0 ? 32U : cores;
    const int64_t needed = 1 + (remaining - 1) / columnsPerBlock;
    return needed < available ? static_cast<uint32_t>(needed) : available;
}

void Launch(void* stream, bool upper, int64_t n, float* a, int64_t lda, int64_t* ipiv, int* info);
}  // namespace Xhetrf
