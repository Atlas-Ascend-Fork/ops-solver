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

#include "cholesky_config.h"
#include "kernel_operator.h"

namespace Cholesky
{
// Per-row fallback for blocked transfers whose GM row gap exceeds the 16-bit MTE stride
// limit (issue #1744): row i reads global[first + i * rowStride] and lands at
// local[i * localRowStride], reproducing the layout of the equivalent blocked copy.
__aicore__ inline void LoadRowsIndividually(AscendC::GlobalTensor<float>& global, int64_t first, int64_t rowStride,
                                            int rows, uint32_t rowBytes, AscendC::LocalTensor<float>& local,
                                            int localRowStride, const AscendC::DataCopyPadExtParams<float>& padding)
{
    AscendC::DataCopyExtParams rowCopy{1, rowBytes, 0, 0, 0};
    for (int i = 0; i < rows; ++i)
    {
        AscendC::DataCopyPad(local[i * localRowStride], global[first + static_cast<int64_t>(i) * rowStride], rowCopy,
                             padding);
    }
}

// Store side of the per-row fallback: local[i * localRowStride] returns to
// global[first + i * rowStride] without any blocked GM stride.
__aicore__ inline void StoreRowsIndividually(AscendC::GlobalTensor<float>& global, int64_t first, int64_t rowStride,
                                             int rows, uint32_t rowBytes, AscendC::LocalTensor<float>& local,
                                             int localRowStride)
{
    AscendC::DataCopyExtParams rowCopy{1, rowBytes, 0, 0, 0};
    for (int i = 0; i < rows; ++i)
    {
        AscendC::DataCopyPad(global[first + static_cast<int64_t>(i) * rowStride], local[i * localRowStride], rowCopy);
    }
}

// Square n-by-n tile copy with a complex GM row gap of (lda - n) * COMPLEX_BYTES and UB rows
// spaced ubStride complex elements apart; falls back to per-row copies when the gap exceeds
// the 16-bit MTE stride limit (issue #1744).
__aicore__ inline void LoadTileRows(AscendC::GlobalTensor<float>& global, int64_t first, int n, int lda, int ubStride,
                                    AscendC::LocalTensor<float>& local,
                                    const AscendC::DataCopyPadExtParams<float>& padding)
{
    int64_t gapBytes = (static_cast<int64_t>(lda) - n) * COMPLEX_BYTES;
    AscendC::DataCopyExtParams copy{
        static_cast<uint16_t>(n), static_cast<uint32_t>(static_cast<size_t>(n) * COMPLEX_BYTES),
        static_cast<uint32_t>(n > 1 ? gapBytes : 0), static_cast<uint32_t>(UbPaddingBlocks(ubStride, n)), 0};
    if (GmRowStrideOverflows(gapBytes, n))
    {
        LoadRowsIndividually(global, first, static_cast<int64_t>(lda) * COMPLEX_COMPONENTS, n, copy.blockLen, local,
                             ubStride * COMPLEX_COMPONENTS, padding);
        return;
    }
    AscendC::DataCopyPad(local, global[first], copy, padding);
}

// Store side of the square tile copy with the same guarded gap handling.
__aicore__ inline void StoreTileRows(AscendC::GlobalTensor<float>& global, int64_t first, int n, int lda, int ubStride,
                                     AscendC::LocalTensor<float>& local)
{
    int64_t gapBytes = (static_cast<int64_t>(lda) - n) * COMPLEX_BYTES;
    AscendC::DataCopyExtParams copyOut{
        static_cast<uint16_t>(n), static_cast<uint32_t>(static_cast<size_t>(n) * COMPLEX_BYTES),
        static_cast<uint32_t>(UbPaddingBlocks(ubStride, n)), static_cast<uint32_t>(n > 1 ? gapBytes : 0), 0};
    if (GmRowStrideOverflows(gapBytes, n))
    {
        StoreRowsIndividually(global, first, static_cast<int64_t>(lda) * COMPLEX_COMPONENTS, n, copyOut.blockLen, local,
                              ubStride * COMPLEX_COMPONENTS);
        return;
    }
    AscendC::DataCopyPad(global[first], local, copyOut);
}
}  // namespace Cholesky
