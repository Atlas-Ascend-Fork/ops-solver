# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: ComplexQrTransfer pitch guard and paired event alloc/release (issue #1679)."""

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
    assert(static_cast<uint16_t>(cp.srcStride) == cp.srcStride);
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
    assert(static_cast<uint16_t>(cp.srcStride) == cp.srcStride);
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
    // Degenerate GM pitch (gmPitch < width, blocks > 1): gap math must not wrap
    // and the transfer must degrade to per-block copies with intact data.
    {
        std::vector<float> gm(20U, 0.0f);
        std::vector<float> ub(24U, 0.0f);
        for (uint32_t j = 0; j < 16U; ++j) {
            gm[j] = static_cast<float>(j + 1U);
        }
        AscendC::g_copy_calls = 0;
        ComplexQrTransfer::Read({ub.data()}, {gm.data()}, 0ULL, 3U, 8U, 4ULL, 8U);
        assert(AscendC::g_copy_calls == 3U);
        for (uint32_t b = 0; b < 3U; ++b) {
            for (uint32_t i = 0; i < 8U; ++i) {
                assert(ub[b * 8U + i] == static_cast<float>(b * 4U + i + 1U));
            }
        }
        AscendC::g_copy_calls = 0;
        std::fill(gm.begin(), gm.end(), -9.0f);
        ComplexQrTransfer::Write({gm.data()}, 0ULL, {ub.data()}, 3U, 8U, 4ULL, 8U);
        assert(AscendC::g_copy_calls == 3U);
        for (uint32_t j = 0; j < 16U; ++j) {
            assert(gm[j] == static_cast<float>(j + 1U));
        }
    }
    // Degenerate UB pitch (aligned > ubPitch >= width, blocks > 1): blocks stay
    // disjoint on UB, the transfer degrades to per-block copies.
    {
        std::vector<float> gm(2U * 16U + 8U, 0.0f);
        std::vector<float> ub(16U, 0.0f);
        for (uint32_t b = 0; b < 2U; ++b) {
            for (uint32_t i = 0; i < 5U; ++i) {
                gm[b * 16U + i] = static_cast<float>(b * 5U + i + 1U);
            }
        }
        AscendC::g_copy_calls = 0;
        ComplexQrTransfer::Read({ub.data()}, {gm.data()}, 0ULL, 2U, 5U, 16ULL, 6U);
        assert(AscendC::g_copy_calls == 2U);
        for (uint32_t b = 0; b < 2U; ++b) {
            for (uint32_t i = 0; i < 5U; ++i) {
                assert(ub[b * 6U + i] == static_cast<float>(b * 5U + i + 1U));
            }
        }
    }
    // Valid pitch with small gaps stays on the strided fast path.
    {
        const uint64_t pitch = 32ULL;
        std::vector<float> gm(3U * pitch + 4U, 0.0f);
        std::vector<float> ub(24U, 0.0f);
        for (uint32_t b = 0; b < 3U; ++b) {
            for (uint32_t i = 0; i < 4U; ++i) {
                gm[b * pitch + i] = static_cast<float>(b * 10U + i + 2U);
            }
        }
        AscendC::g_copy_calls = 0;
        ComplexQrTransfer::Read({ub.data()}, {gm.data()}, 0ULL, 3U, 4U, pitch, 8U);
        assert(AscendC::g_copy_calls == 1U);
        for (uint32_t b = 0; b < 3U; ++b) {
            for (uint32_t i = 0; i < 4U; ++i) {
                assert(ub[b * 8U + i] == static_cast<float>(b * 10U + i + 2U));
            }
        }
    }
    // ComplexQrTransfer::Sync pairs AllocEventID with ReleaseEventID.
    {
        AscendC::g_event_allocs = 0;
        AscendC::g_event_releases = 0;
        ComplexQrTransfer::Sync<AscendC::HardEvent::V_MTE3>();
        ComplexQrTransfer::Sync<AscendC::HardEvent::MTE2_V>();
        assert(AscendC::g_event_allocs == 2);
        assert(AscendC::g_event_releases == 2);
    }
    return 0;
}
"""


def test_complex_qr_transfer_pitch_guard_and_event_pairing(tmp_path):
    """Degenerate pitches degrade to per-block copies; Sync releases every event."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for complex_qr pitch guard test")
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "kernel_operator.h").write_text(KERNEL_OP_STUB, encoding="utf-8")
    drv = tmp_path / "driver.cpp"
    drv.write_text(DRIVER, encoding="utf-8")
    exe = tmp_path / "cqr_pitch_guard"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I" + str(inc),
        "-I" + str(ROOT),
        str(drv),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
