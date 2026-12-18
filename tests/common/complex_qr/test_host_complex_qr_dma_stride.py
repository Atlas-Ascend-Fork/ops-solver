# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: ComplexQrTransfer avoids 16-bit DataCopyExtParams stride wrap."""

import shutil
import subprocess
from pathlib import Path

import pytest

from ascendc_stub import build_kernel_op_header

ROOT = Path(__file__).resolve().parents[3]

_KERNEL_OP_TAIL = r"""inline uint32_t g_copy_calls = 0;
template <typename T>
inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                        const DataCopyExtParams& cp,
                        const DataCopyPadExtParams<T>& pad) {
    ++g_copy_calls;
    const uint16_t hwSrcGap = static_cast<uint16_t>(cp.srcStride);
    const uint16_t hwDstBlocks = static_cast<uint16_t>(cp.dstStride);
    const size_t len = cp.blockLen;
    const size_t elems = len / sizeof(T);
    const size_t ubStride = ((len + 31) / 32) * 32 + size_t(hwDstBlocks) * 32;
    const size_t gmStride = len + hwSrcGap;
    for (uint16_t b = 0; b < cp.blockCount; ++b) {
        T* d = reinterpret_cast<T*>(reinterpret_cast<uint8_t*>(dst.ptr) + b * ubStride);
        const T* s = reinterpret_cast<const T*>(
            reinterpret_cast<const uint8_t*>(src.ptr) + b * gmStride);
        std::memcpy(d, s, len);
        if (pad.isPad) {
            for (uint8_t p = 0; p < pad.rightPadding; ++p) {
                d[elems + p] = pad.paddingValue;
            }
        }
    }
}
template <typename T>
inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                        const DataCopyExtParams& cp) {
    ++g_copy_calls;
    const uint16_t hwSrcBlocks = static_cast<uint16_t>(cp.srcStride);
    const uint16_t hwDstGap = static_cast<uint16_t>(cp.dstStride);
    const size_t len = cp.blockLen;
    const size_t ubStride = ((len + 31) / 32) * 32 + size_t(hwSrcBlocks) * 32;
    const size_t gmStride = len + hwDstGap;
    for (uint16_t b = 0; b < cp.blockCount; ++b) {
        const T* s = reinterpret_cast<const T*>(
            reinterpret_cast<const uint8_t*>(src.ptr) + b * ubStride);
        T* d = reinterpret_cast<T*>(
            reinterpret_cast<uint8_t*>(dst.ptr) + b * gmStride);
        std::memcpy(d, s, len);
    }
}
"""

KERNEL_OP_STUB = build_kernel_op_header(_KERNEL_OP_TAIL)

DRIVER = r"""#include <cassert>
#include <cstdint>
#include <vector>
#include "src/utils/complex_qr/arch35/complex_qr_transfer.h"

int main() {
    {
        const uint64_t pitch = 2ULL * 8193ULL;
        std::vector<float> gm(4ULL * pitch + 16ULL, -9.0f);
        std::vector<float> ub(4ULL * 8ULL, 7.0f);
        for (uint32_t b = 0; b < 4U; ++b) {
            gm[b * pitch + 0U] = static_cast<float>(b * 10U + 1U);
            gm[b * pitch + 1U] = static_cast<float>(b * 10U + 2U);
        }
        AscendC::g_copy_calls = 0;
        ComplexQrTransfer::Read({ub.data()}, {gm.data()}, 0ULL, 4U, 2U, pitch, 8U);
        assert(AscendC::g_copy_calls == 4U);
        for (uint32_t b = 0; b < 4U; ++b) {
            assert(ub[b * 8U + 0U] == static_cast<float>(b * 10U + 1U));
            assert(ub[b * 8U + 1U] == static_cast<float>(b * 10U + 2U));
            assert(ub[b * 8U + 2U] == 0.0f);
        }
        for (uint32_t b = 0; b < 4U; ++b) {
            ub[b * 8U + 0U] = static_cast<float>(b * 100U + 3U);
            ub[b * 8U + 1U] = static_cast<float>(b * 100U + 4U);
        }
        std::fill(gm.begin(), gm.end(), -5.0f);
        ComplexQrTransfer::Write({gm.data()}, 0ULL, {ub.data()}, 4U, 2U, pitch, 8U);
        for (uint32_t b = 0; b < 4U; ++b) {
            assert(gm[b * pitch + 0U] == static_cast<float>(b * 100U + 3U));
            assert(gm[b * pitch + 1U] == static_cast<float>(b * 100U + 4U));
            assert(gm[b * pitch + 2U] == -5.0f);
        }
    }
    {
        const uint64_t pitch = 2ULL * 8320ULL;
        std::vector<float> gm(2ULL * pitch + 64ULL, -1.0f);
        std::vector<float> ub(2ULL * 64ULL, 0.0f);
        for (uint32_t i = 0; i < 128U; ++i) { ub[i] = static_cast<float>(i + 1U); }
        ComplexQrTransfer::Write({gm.data()}, 0ULL, {ub.data()}, 2U, 64U, pitch, 64U);
        for (uint32_t i = 0; i < 64U; ++i) {
            assert(gm[i] == static_cast<float>(i + 1U));
            assert(gm[pitch + i] == static_cast<float>(65U + i));
        }
    }
    {
        std::vector<float> gm(64ULL, 1.0f);
        std::vector<float> ub(32ULL, 0.0f);
        AscendC::g_copy_calls = 0;
        ComplexQrTransfer::Read({ub.data()}, {gm.data()}, 0ULL, 4U, 6U, 16ULL, 8U);
        assert(AscendC::g_copy_calls == 1U);
    }
    return 0;
}
"""


def test_complex_qr_transfer_guards_large_strides(tmp_path):
    """Ensure 16-bit DataCopyExtParams strides fall back safely without wrap."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for complex_qr DMA stride test")
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "kernel_operator.h").write_text(KERNEL_OP_STUB, encoding="utf-8")
    drv = tmp_path / "driver.cpp"
    drv.write_text(DRIVER, encoding="utf-8")
    exe = tmp_path / "cqr_dma_stride"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(ROOT),
        str(drv),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
