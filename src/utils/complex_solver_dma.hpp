/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file complex_solver_dma.hpp
 * \brief Shared column-strided DMA load/store helpers with 16-bit DataCopyExtParams stride fallback.
 */

#pragma once

#include <cstdint>

#include "kernel_operator.h"

namespace ComplexSolverKernel
{
constexpr uint64_t MAX_EXT_DMA_STRIDE_BYTES = 0xffffULL;

// Round complex row count up to a multiple of 4 (32-byte UB datablock alignment).
__aicore__ inline int AlignedComplexRows(int rows) { return ((rows + 3) / 4) * 4; }

// Check whether strided DataCopyExtParams matches both hardware 16-bit stride bounds and 4-complex UB pitch alignment.
__aicore__ inline bool CanUseStridedDma(int gmLeading, int ubPitch, int rows, uint64_t& gmGapBytes,
                                        uint32_t& ubGapBlocks)
{
    const int paddedRows = AlignedComplexRows(rows);
    gmGapBytes = gmLeading > rows ? static_cast<uint64_t>(gmLeading - rows) * 8ULL : 0ULL;
    if (gmGapBytes > MAX_EXT_DMA_STRIDE_BYTES || ubPitch < paddedRows || (ubPitch % 4) != 0)
    {
        return false;
    }
    const uint64_t ubGap = static_cast<uint64_t>(ubPitch - paddedRows) / 4ULL;
    if (ubGap > MAX_EXT_DMA_STRIDE_BYTES)
    {
        return false;
    }
    ubGapBlocks = static_cast<uint32_t>(ubGap);
    return true;
}

// Load cols columns (each rows aclFloatComplex) from GM (stride gmLeading) into UB (stride ubPitch),
// falling back to per-column DMA when GM/UB strides exceed 16-bit limits or ubPitch is unaligned.
__aicore__ inline void LoadComplexColumns(const AscendC::LocalTensor<float>& stage,
                                          const AscendC::GlobalTensor<float>& gm, int cols, int rows,
                                          int gmLeading, int ubPitch)
{
    if (cols <= 0 || rows <= 0)
    {
        return;
    }
    uint64_t gmGapBytes = 0;
    uint32_t ubGapBlocks = 0;
    const AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    if (CanUseStridedDma(gmLeading, ubPitch, rows, gmGapBytes, ubGapBlocks))
    {
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(cols), static_cast<uint32_t>(rows * 8),
                                      static_cast<uint32_t>(gmGapBytes), ubGapBlocks, 0};
        AscendC::DataCopyPad(stage, gm, cp, pad);
        return;
    }
    AscendC::DataCopyExtParams columnCopy{1, static_cast<uint32_t>(rows * 8), 0, 0, 0};
    for (int col = 0; col < cols; ++col)
    {
        AscendC::DataCopyPad(stage[static_cast<uint32_t>(col) * static_cast<uint32_t>(ubPitch) * 2U],
                             gm[static_cast<uint64_t>(col) * static_cast<uint64_t>(gmLeading) * 2ULL],
                             columnCopy, pad);
    }
}

// Store cols columns (each rows aclFloatComplex) from UB (stride ubPitch) to GM (stride gmLeading),
// falling back to per-column DMA when GM/UB strides exceed 16-bit limits or ubPitch is unaligned.
__aicore__ inline void StoreComplexColumns(const AscendC::GlobalTensor<float>& gm,
                                           const AscendC::LocalTensor<float>& stage, int cols, int rows,
                                           int gmLeading, int ubPitch)
{
    if (cols <= 0 || rows <= 0)
    {
        return;
    }
    uint64_t gmGapBytes = 0;
    uint32_t ubGapBlocks = 0;
    if (CanUseStridedDma(gmLeading, ubPitch, rows, gmGapBytes, ubGapBlocks))
    {
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(cols), static_cast<uint32_t>(rows * 8),
                                      ubGapBlocks, static_cast<uint32_t>(gmGapBytes), 0};
        AscendC::DataCopyPad(gm, stage, cp);
        return;
    }
    AscendC::DataCopyExtParams columnCopy{1, static_cast<uint32_t>(rows * 8), 0, 0, 0};
    for (int col = 0; col < cols; ++col)
    {
        AscendC::DataCopyPad(gm[static_cast<uint64_t>(col) * static_cast<uint64_t>(gmLeading) * 2ULL],
                             stage[static_cast<uint32_t>(col) * static_cast<uint32_t>(ubPitch) * 2U],
                             columnCopy);
    }
}
}  // namespace ComplexSolverKernel
