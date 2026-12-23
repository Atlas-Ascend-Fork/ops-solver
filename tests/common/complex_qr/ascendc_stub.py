# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared minimal AscendC header stub for Complex QR Host unit tests."""

_KERNEL_OP_PREFIX = r"""#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>
#define __aicore__
#define __gm__ volatile
#define __ubuf__
namespace AscendC {
enum class HardEvent { MTE2_V, MTE3_V, V_MTE2, V_MTE3 };
inline int g_event_allocs = 0;
inline int g_event_releases = 0;
struct TPipe {
    uint32_t FetchEventID(HardEvent) { return 0U; }
    template <HardEvent>
    uint32_t AllocEventID() { return static_cast<uint32_t>(g_event_allocs++); }
    template <HardEvent>
    void ReleaseEventID(uint32_t) { ++g_event_releases; }
};
inline TPipe g_pipe;
inline TPipe* GetTPipePtr() { return &g_pipe; }
template <HardEvent> inline void SetFlag(uint32_t) {}
template <HardEvent> inline void WaitFlag(uint32_t) {}
using event_t = uint32_t;
struct DataCopyExtParams {
    uint16_t blockCount;
    uint32_t blockLen;
    uint32_t srcStride;
    uint32_t dstStride;
    uint32_t rsv;
    DataCopyExtParams(uint16_t bc, uint32_t bl, uint32_t ss, uint32_t ds, uint32_t r)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds), rsv(r) {}
};
template <typename T>
struct DataCopyPadExtParams {
    bool isPad;
    uint8_t leftPadding;
    uint8_t rightPadding;
    T paddingValue;
};
template <typename T>
struct LocalTensor {
    T* ptr = nullptr;
    LocalTensor operator[](size_t off) const { return {ptr + off}; }
};
template <typename T>
struct GlobalTensor {
    T* ptr = nullptr;
    GlobalTensor operator[](uint64_t off) const { return {ptr + off}; }
};
"""


def build_kernel_op_header(tail: str) -> str:
    """Build a synthetic kernel_operator.h with caller-provided AscendC tail."""
    return _KERNEL_OP_PREFIX + tail + "\n}\n"
