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

#include "ssyevj_tiling_data.h"
#include "kernel_operator.h"

namespace Syevj
{
namespace
{
constexpr int WARP = 32;

struct Pair
{
    int p;
    int q;
};

// Fix the last index and rotate the other m-1 positions around the circle.
// Every unordered pivot pair occurs once in m-1 rounds.
template <int STRIDE = 1>
__aicore__ inline constexpr Pair Pivot(int m, int round, int index)
{
    if (index == 0) return {round * STRIDE, (m - 1) * STRIDE};
    const int left = round + index;
    const int right = round - index;
    return {(left >= m - 1 ? left - (m - 1) : left) * STRIDE, (right < 0 ? right + (m - 1) : right) * STRIDE};
}

template <AscendC::HardEvent EVENT>
__aicore__ inline void SyncPipes(int eventId = EVENT_ID0)
{
    AscendC::SetFlag<EVENT>(eventId);
    AscendC::WaitFlag<EVENT>(eventId);
}
}  // namespace
}  // namespace Syevj
