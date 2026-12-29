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

namespace Sorgtr
{
constexpr int PANEL_COLUMNS = 16;
constexpr int COLUMNS_PER_BLOCK = 4;

inline constexpr bool UsePanels(int n) { return n > 64; }

inline constexpr int PanelWidth(int remaining)
{
    if (remaining <= 0)
    {
        return 0;
    }
    return remaining < PANEL_COLUMNS ? remaining : PANEL_COLUMNS;
}

inline constexpr uint32_t UpdateBlocks(int previous, uint32_t cores)
{
    if (previous <= 0)
    {
        return 0;
    }
    const uint32_t available = cores == 0 ? 32U : cores;
    const uint32_t needed = 1U + static_cast<uint32_t>(previous - 1) / COLUMNS_PER_BLOCK;
    return needed < available ? needed : available;
}

void Launch(void* stream, bool upper, int n, float* a, int lda, const float* tau, float* work, int* info);
}  // namespace Sorgtr
