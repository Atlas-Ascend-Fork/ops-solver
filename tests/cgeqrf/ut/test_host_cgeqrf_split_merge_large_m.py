# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""cgeqrf SplitRealImag/MergeRealImag 大 M 分条与 16 位步长守卫回归测试。"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KERNEL_CPP = ROOT / "src" / "cgeqrf" / "cgeqrf_kernel.cpp"
PAD_HPP = ROOT / "src" / "cgeqrf" / "kernel" / "pad.hpp"

HARNESS_HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define __aicore__
#define __DAV_C220_VEC__
#define PIPE_MTE3 0
#define ceil(x, y) (((x) + (y) - 1) / (y) * (y))
#define floor(x, y) ((x) / (y) * (y))

using std::max;
using std::min;

namespace AscendC {

enum class QuePosition { VECIN, VECOUT };
enum class TPosition { VECCALC };

struct DataCopyParams {
    uint16_t blockCount = 0;
    uint16_t blockLen = 0;
    uint16_t srcStride = 0;
    uint16_t dstStride = 0;
};

struct DataCopyExtParams {
    uint16_t blockCount = 0;
    uint32_t blockLen = 0;
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    uint32_t rsv = 0;
};

template <typename T>
struct DataCopyPadExtParams {
    bool isPad = false;
    uint8_t leftPadding = 0;
    uint8_t rightPadding = 0;
    T paddingValue = 0;
};

struct GatherMaskParams {
    uint16_t repeatTimes = 1;
    uint16_t blockNumber = 1;
    uint16_t dstGap = 0;
    uint16_t srcGap = 0;
};

template <typename T>
struct GlobalTensor {
    T* data = nullptr;
    size_t cap = 0;
    void SetGlobalBuffer(T* ptr, size_t n = 0) {
        data = ptr;
        cap = n;
    }
    GlobalTensor<T> operator[](int64_t idx) const {
        assert(idx >= 0 && static_cast<size_t>(idx) <= cap);
        return GlobalTensor<T>{data + idx, cap - static_cast<size_t>(idx)};
    }
};

template <typename T>
struct LocalTensor {
    T* data = nullptr;
    size_t cap = 0;
    LocalTensor<T> operator[](int idx) const {
        assert(idx >= 0 && static_cast<size_t>(idx) <= cap);
        return LocalTensor<T>{data + idx, cap - static_cast<size_t>(idx)};
    }
};

template <QuePosition Pos, int Depth>
struct TQue {
    size_t bufBytes = 0;
    std::vector<std::vector<uint8_t>> slots;
    template <typename T>
    LocalTensor<T> AllocTensor() {
        assert(bufBytes > 0);
        slots.emplace_back(bufBytes, 0);
        size_t elems = bufBytes / sizeof(T);
        return LocalTensor<T>{reinterpret_cast<T*>(slots.back().data()), elems};
    }
    template <typename T>
    void EnQue(LocalTensor<T>) {}
    template <typename T>
    LocalTensor<T> DeQue() {
        assert(!slots.empty());
        size_t elems = slots.front().size() / sizeof(T);
        return LocalTensor<T>{reinterpret_cast<T*>(slots.front().data()), elems};
    }
    template <typename T>
    void FreeTensor(LocalTensor<T>) {
        assert(!slots.empty());
        slots.erase(slots.begin());
    }
};

template <TPosition Pos, int Depth>
struct TBufPool {
    template <typename Q>
    void InitBuffer(Q& que, int, size_t bytes) {
        que.bufBytes = bytes;
    }
    void Reset() {}
};

template <int Pipe, int Mode>
inline void CrossCoreSetFlag(int) {}
inline void CrossCoreWaitFlag(int) {}

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, int len) {
    assert(len >= 0 && static_cast<size_t>(len) <= dst.cap);
    assert(static_cast<size_t>(len) <= src.cap);
    std::memcpy(dst.data, src.data, static_cast<size_t>(len) * sizeof(T));
}

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyParams p) {
    size_t elemsPerBlock = 32 / sizeof(T);
    size_t blkElems = static_cast<size_t>(p.blockLen) * elemsPerBlock;
    size_t srcStep = (p.blockLen + p.srcStride) * elemsPerBlock;
    size_t dstStep = (p.blockLen + p.dstStride) * elemsPerBlock;
    for (uint16_t i = 0; i < p.blockCount; ++i) {
        assert(i * dstStep + blkElems <= dst.cap);
        assert(i * srcStep + blkElems <= src.cap);
        std::memcpy(
            dst.data + i * dstStep, src.data + i * srcStep, blkElems * sizeof(T));
    }
}

template <typename T>
inline void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src,
                        DataCopyExtParams p, DataCopyPadExtParams<T> pad) {
    size_t lineElems = p.blockLen / sizeof(T);
    size_t alignedLine = ((p.blockLen + 31) / 32) * (32 / sizeof(T));
    size_t dstStep = alignedLine + static_cast<size_t>(p.dstStride) * (32 / sizeof(T));
    size_t srcStep = lineElems + p.srcStride / sizeof(T);
    for (uint16_t i = 0; i < p.blockCount; ++i) {
        const size_t end = i * dstStep + lineElems + (pad.isPad ? pad.rightPadding : 0);
        assert(end <= dst.cap);
        assert(i * srcStep + lineElems <= src.cap);
        std::memcpy(
            dst.data + i * dstStep, src.data + i * srcStep, lineElems * sizeof(T));
        if (pad.isPad) {
            for (uint8_t k = 0; k < pad.rightPadding; ++k) {
                dst.data[i * dstStep + lineElems + k] = pad.paddingValue;
            }
        }
    }
}

template <typename T>
inline void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams p) {
    size_t lineElems = p.blockLen / sizeof(T);
    size_t alignedLine = ((p.blockLen + 31) / 32) * (32 / sizeof(T));
    size_t srcStep = alignedLine + static_cast<size_t>(p.srcStride) * (32 / sizeof(T));
    size_t dstStep = lineElems + p.dstStride / sizeof(T);
    for (uint16_t i = 0; i < p.blockCount; ++i) {
        assert(i * srcStep + lineElems <= src.cap);
        assert(i * dstStep + lineElems <= dst.cap);
        std::memcpy(
            dst.data + i * dstStep, src.data + i * srcStep, lineElems * sizeof(T));
    }
}

template <typename T>
inline void GatherMask(LocalTensor<T> dst, LocalTensor<T> src, uint8_t pattern,
                       bool, uint32_t, const GatherMaskParams& p, uint64_t& rsvdCnt) {
    size_t maxSrc = static_cast<size_t>(p.blockNumber) * (256 / sizeof(T));
    size_t inElems = std::min(src.cap, maxSrc);
    size_t outIdx = 0;
    size_t start = (pattern == 1) ? 0 : 1;
    for (size_t i = start; i < inElems && outIdx < dst.cap; i += 2) {
        dst.data[outIdx++] = src.data[i];
    }
    rsvdCnt = outIdx;
}

template <typename T>
inline void Gather(LocalTensor<T> dst, LocalTensor<T> src,
                   LocalTensor<uint32_t> idx, uint32_t, int len) {
    assert(len >= 0 && static_cast<size_t>(len) <= dst.cap);
    assert(static_cast<size_t>(len) <= idx.cap);
    for (int i = 0; i < len; ++i) {
        size_t pos = idx.data[i] / sizeof(T);
        assert(pos < src.cap);
        dst.data[i] = src.data[pos];
    }
}

template <typename T>
inline void Muls(LocalTensor<T> dst, LocalTensor<T> src, T scalar, int len) {
    assert(len >= 0 && static_cast<size_t>(len) <= dst.cap &&
           static_cast<size_t>(len) <= src.cap);
    for (int i = 0; i < len; ++i) {
        dst.data[i] = src.data[i] * scalar;
    }
}

}  // namespace AscendC

using namespace AscendC;
"""

HARNESS_TAIL = r"""
static void FillGather(std::vector<uint32_t>& gatherBuf) {
    constexpr int kTileLength = 4096;
    gatherBuf.resize(128 + kTileLength * 2, 0);
    for (int i = 0; i < kTileLength; ++i) {
        gatherBuf[128 + i * 2] = static_cast<uint32_t>(i * sizeof(float));
        gatherBuf[128 + i * 2 + 1] =
            static_cast<uint32_t>((i + kTileLength) * sizeof(float));
    }
}

static void RunVecStage(bool merge, int M, int N, int padM, int padN,
                        std::vector<float>& aOrg, std::vector<float>& planes,
                        std::vector<uint32_t>& gatherBuf) {
    constexpr uint32_t kCubeBlocks = 2;
    for (uint32_t idx = 0; idx < (kCubeBlocks << 1); ++idx) {
        QrEnv env{};
        env.M = M;
        env.N = N;
        env.padM = padM;
        env.padN = padN;
        env.blockDim = kCubeBlocks;
        env.blockIdx = idx;
        env.aOrgGlobal.SetGlobalBuffer(aOrg.data(), aOrg.size());
        env.aRealGlobal.SetGlobalBuffer(planes.data(), planes.size());
        env.aImagGlobal = env.aRealGlobal[padM * padN];
        env.gatherBuf.SetGlobalBuffer(
            gatherBuf.data() + 128, gatherBuf.size() - 128);
        TBufPool<TPosition::VECCALC, 16> pool;
        if (merge) {
            RunMergeRealImag(env, pool);
        } else {
            RunSplitComplex(env, pool);
        }
    }
}

static bool VerifyShape(int M, int N) {
    const int padM = ((M + 127) / 128) * 128;
    const int padN = ((N + 127) / 128) * 128;
    std::vector<float> aOrg(static_cast<size_t>(M) * N * 2);
    for (int c = 0; c < N; ++c) {
        for (int r = 0; r < M; ++r) {
            size_t idx = (static_cast<size_t>(c) * M + r) * 2;
            aOrg[idx] = static_cast<float>(r + 1) + 0.25f * static_cast<float>(c + 1);
            aOrg[idx + 1] =
                -static_cast<float>(r + 1) - 0.5f * static_cast<float>(c + 1);
        }
    }
    const std::vector<float> expected = aOrg;
    std::vector<float> planes(static_cast<size_t>(padM) * padN * 2, 0.0f);
    std::vector<uint32_t> gatherBuf;
    FillGather(gatherBuf);

    RunVecStage(false, M, N, padM, padN, aOrg, planes, gatherBuf);

    for (int c = 0; c < N; ++c) {
        for (int r = 0; r < M; ++r) {
            size_t pIdx = static_cast<size_t>(c) * padM + r;
            size_t oIdx = (static_cast<size_t>(c) * M + r) * 2;
            if (planes[pIdx] != expected[oIdx] ||
                planes[static_cast<size_t>(padM) * padN + pIdx] !=
                    expected[oIdx + 1]) {
                std::fprintf(
                    stderr, "split mismatch M=%d N=%d r=%d c=%d\n", M, N, r, c);
                return false;
            }
        }
    }

    std::fill(aOrg.begin(), aOrg.end(), -999.0f);
    RunVecStage(true, M, N, padM, padN, aOrg, planes, gatherBuf);

    if (aOrg != expected) {
        std::fprintf(stderr, "merge mismatch M=%d N=%d\n", M, N);
        return false;
    }
    return true;
}

int main() {
    const int cases[][2] = {
        {129, 2},
        {4097, 2},
        {8193, 6},
        {12289, 8},
        {16385, 8},
    };
    for (const auto& c : cases) {
        if (!VerifyShape(c[0], c[1])) {
            return 1;
        }
    }
    return 0;
}
"""


def _extract_block(text: str, marker: str) -> str:
    start = text.index(marker)
    brace = text.index("{", start)
    depth = 0
    for idx in range(brace, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
            continue
        if ch != "}":
            continue
        depth -= 1
        if depth != 0:
            continue
        end = idx + 1
        if end < len(text) and text[end] == ";":
            end += 1
        return text[start:end]
    raise ValueError(f"Unbalanced braces for {marker}")


def _build_combined_source() -> str:
    pad_text = PAD_HPP.read_text(encoding="utf-8")
    kernel_text = KERNEL_CPP.read_text(encoding="utf-8")
    parts = [
        HARNESS_HEAD,
        _extract_block(pad_text, "enum class NegateImag"),
        _extract_block(
            pad_text,
            "template <typename T, NegateImag neg = NegateImag::NOTNEED>\n"
            "class SplitRealImag",
        ),
        _extract_block(pad_text, "template <typename T>\nclass MergeRealImag\n"),
        _extract_block(kernel_text, "struct QrEnv"),
        _extract_block(kernel_text, "__aicore__ inline void RunSplitComplex"),
        _extract_block(kernel_text, "__aicore__ inline void RunMergeRealImag"),
        HARNESS_TAIL,
    ]
    return "\n\n".join(parts) + "\n"


class TestCgeqrfSplitMergeLargeM(unittest.TestCase):
    """验证 RunSplitComplex/RunMergeRealImag 对 M 大于 8192 及大步长的正确处理。"""

    def test_extracts_production_split_merge_and_compiles_if_available(self):
        """抽取生产 SplitRealImag/MergeRealImag 与核调度函数，并在存在 g++ 时执行大 M 回归。"""
        source = _build_combined_source()
        loop_expr = "for (int rowOffset = 0; rowOffset < env.M; "
        self.assertIn(loop_expr + "rowOffset += TILE_LENGTH)", source)
        self.assertIn("0xffffULL", source)

        compiler = shutil.which("g++")
        if compiler is None:
            return

        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_split_merge.cpp"
            bin_path = Path(tmpdir) / "test_split_merge"
            src_path.write_text(source, encoding="utf-8")
            subprocess.run(
                [compiler, "-std=c++17", "-O2", str(src_path), "-o", str(bin_path)],
                check=True,
            )
            subprocess.run([str(bin_path)], check=True)


if __name__ == "__main__":
    unittest.main()
