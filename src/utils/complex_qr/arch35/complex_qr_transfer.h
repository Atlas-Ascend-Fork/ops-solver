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

#include "kernel_operator.h"

namespace ComplexQrTransfer
{
using namespace AscendC;
template <HardEvent Event>
__aicore__ inline void Sync()
{
    const auto id = GetTPipePtr()->AllocEventID<Event>();
    SetFlag<Event>(static_cast<event_t>(id));
    WaitFlag<Event>(static_cast<event_t>(id));
    GetTPipePtr()->ReleaseEventID<Event>(id);
}

struct CopyLayout
{
    uint32_t aligned;
    uint32_t blockBytes;
    uint32_t gmStride;
    uint32_t ubStride;
    bool strided;
};

__aicore__ inline CopyLayout BuildCopyLayout(uint32_t blocks, uint32_t width, uint64_t gmPitch, uint32_t ubPitch)
{
    const uint32_t aligned = (width + 7U) / 8U * 8U;
    const uint32_t blockBytes = width * static_cast<uint32_t>(sizeof(float));
    const bool pitchValid = gmPitch >= static_cast<uint64_t>(width) && ubPitch >= aligned;
    const uint64_t gmGapBytes = pitchValid ? (gmPitch - width) * static_cast<uint64_t>(sizeof(float)) : 0U;
    const uint32_t ubGapBlocks = pitchValid ? (ubPitch - aligned) / 8U : 0U;
    const bool strided =
        blocks == 1U || (pitchValid && blocks <= 0xffffU && gmGapBytes <= 0xffffULL && ubGapBlocks <= 0xffffU);
    return {
        aligned,
        blockBytes,
        (strided && blocks > 1U) ? static_cast<uint32_t>(gmGapBytes) : 0U,
        (strided && blocks > 1U) ? ubGapBlocks : 0U,
        strided,
    };
}

// Strides use bytes on GM and 32-byte blocks on UB in Normal padding mode.
__aicore__ inline void Read(LocalTensor<float> dst, GlobalTensor<float> src, uint64_t offset, uint32_t blocks,
                            uint32_t width, uint64_t gmPitch, uint32_t ubPitch)
{
    if (blocks == 0U || width == 0U)
    {
        return;
    }
    const CopyLayout layout = BuildCopyLayout(blocks, width, gmPitch, ubPitch);
    const DataCopyPadExtParams<float> padding{true, 0, static_cast<uint8_t>(layout.aligned - width), 0.0f};
    if (layout.strided)
    {
        DataCopyExtParams params(static_cast<uint16_t>(blocks), layout.blockBytes, layout.gmStride, layout.ubStride,
                                 0U);
        DataCopyPad(dst, src[offset], params, padding);
        return;
    }
    const DataCopyExtParams single(1U, layout.blockBytes, 0U, 0U, 0U);
    for (uint32_t b = 0U; b < blocks; ++b)
    {
        DataCopyPad(dst[static_cast<size_t>(b) * ubPitch], src[offset + static_cast<uint64_t>(b) * gmPitch], single,
                    padding);
    }
}

__aicore__ inline void Write(GlobalTensor<float> dst, uint64_t offset, LocalTensor<float> src, uint32_t blocks,
                             uint32_t width, uint64_t gmPitch, uint32_t ubPitch)
{
    if (blocks == 0U || width == 0U)
    {
        return;
    }
    const CopyLayout layout = BuildCopyLayout(blocks, width, gmPitch, ubPitch);
    if (layout.strided)
    {
        DataCopyExtParams params(static_cast<uint16_t>(blocks), layout.blockBytes, layout.ubStride, layout.gmStride,
                                 0U);
        DataCopyPad(dst[offset], src, params);
        return;
    }
    const DataCopyExtParams single(1U, layout.blockBytes, 0U, 0U, 0U);
    for (uint32_t b = 0U; b < blocks; ++b)
    {
        DataCopyPad(dst[offset + static_cast<uint64_t>(b) * gmPitch], src[static_cast<size_t>(b) * ubPitch], single);
    }
}

}  // namespace ComplexQrTransfer
