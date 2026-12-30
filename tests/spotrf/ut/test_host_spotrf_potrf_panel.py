# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: LLCustom panel factorization avoids OOB/zero-len ops and enforces sync."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

STUB_HEADER = r"""#pragma once
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

#define __aicore__

using TEventID = int32_t;

namespace matmul {}

namespace AscendC {

enum class QuePosition { VECIN, VECOUT };
enum class TPosition { VECCALC };
enum class HardEvent { MTE2_S, MTE2_V, V_S, V_MTE3, MTE3_V };
enum PipeType { PIPE_V };

struct PipeState {
    int zeroLenDataCopies = 0;
    int zeroRepeatMulAddDst = 0;
    int oobTensorAccesses = 0;
    int missingMte2ToS = 0;
    int missingVToS = 0;
    int missingPipeV = 0;
    int allocEvents = 0;
    int releaseEvents = 0;
    int fetchEvents = 0;
    bool dirtyMte2 = false;
    bool dirtyVForS = false;
    bool dirtyVForV = false;
    int blockIdx = 0;
};

inline PipeState &State()
{
    static PipeState s;
    return s;
}

inline int GetBlockIdx() { return State().blockIdx; }

struct TPipe {
    template <HardEvent E>
    TEventID AllocEventID()
    {
        ++State().allocEvents;
        return 1;
    }
    template <HardEvent E>
    void ReleaseEventID(TEventID)
    {
        ++State().releaseEvents;
    }
    TEventID FetchEventID(HardEvent)
    {
        ++State().fetchEvents;
        return 1;
    }
};

inline TPipe *GetTPipePtr()
{
    static TPipe p;
    return &p;
}

template <HardEvent E>
inline void SetFlag(TEventID)
{
}

template <HardEvent E>
inline void WaitFlag(TEventID)
{
    if constexpr (E == HardEvent::MTE2_S) {
        State().dirtyMte2 = false;
    } else if constexpr (E == HardEvent::V_S || E == HardEvent::V_MTE3) {
        State().dirtyVForS = false;
        State().dirtyVForV = false;
    }
}

template <PipeType P>
inline void PipeBarrier()
{
    if constexpr (P == PIPE_V) {
        State().dirtyVForV = false;
    }
}

template <TPosition Pos, int N>
struct TBufPool {};

struct DataCopyParams {
    uint16_t blockCount;
    uint16_t blockLen;
    uint16_t srcStride;
    uint16_t dstStride;
};

struct BrcbRepeatParams {
    uint16_t dstBlkStride;
    uint16_t dstRepStride;
};

struct BinaryRepeatParams {
    uint8_t dstBlkStride;
    uint8_t src0BlkStride;
    uint8_t src1BlkStride;
    uint8_t dstRepStride;
    uint8_t src0RepStride;
    uint8_t src1RepStride;
};

template <typename T>
struct GlobalTensor {
    T *ptr = nullptr;
    size_t len = 0;
    size_t offset = 0;
    GlobalTensor<T> operator[](int off) const
    {
        if (off < 0 || offset + static_cast<size_t>(off) > len) {
            ++State().oobTensorAccesses;
        }
        return {ptr, len, offset + static_cast<size_t>(off)};
    }
};

template <typename T>
struct LocalTensor {
    T *ptr = nullptr;
    size_t len = 0;
    size_t offset = 0;
    LocalTensor<T> operator[](int off) const
    {
        if (off < 0 || offset + static_cast<size_t>(off) >= len) {
            ++State().oobTensorAccesses;
        }
        return {ptr, len, offset + static_cast<size_t>(off)};
    }
    T GetValue(int off) const
    {
        if (State().dirtyMte2) {
            ++State().missingMte2ToS;
        }
        if (State().dirtyVForS) {
            ++State().missingVToS;
        }
        if (off < 0 || offset + static_cast<size_t>(off) >= len) {
            ++State().oobTensorAccesses;
            return T(0);
        }
        return ptr[offset + static_cast<size_t>(off)];
    }
};

template <QuePosition Pos, int Depth>
struct TQue {
    std::vector<float> *buf0 = nullptr;
    std::vector<float> *buf1 = nullptr;
    int allocIdx = 0;
    template <typename T>
    LocalTensor<T> AllocTensor()
    {
        auto *b = (allocIdx++ % 2 == 0) ? buf0 : buf1;
        return {b->data(), b->size(), 0};
    }
    template <typename T>
    void EnQue(LocalTensor<T>)
    {
    }
    template <typename T>
    LocalTensor<T> DeQue()
    {
        return {buf0->data(), buf0->size(), 0};
    }
    template <typename T>
    void FreeTensor(LocalTensor<T>)
    {
    }
};

template <typename T, typename Dst, typename Src>
inline void DataCopyImpl(Dst dst, Src src, DataCopyParams p, bool markMte2)
{
    if (p.blockLen == 0 || p.blockCount == 0) {
        ++State().zeroLenDataCopies;
        return;
    }
    constexpr size_t elemPerBlk = 32 / sizeof(T);
    size_t copyElems = p.blockLen * elemPerBlk;
    size_t srcStep = (p.blockLen + p.srcStride) * elemPerBlk;
    size_t dstStep = (p.blockLen + p.dstStride) * elemPerBlk;
    for (uint16_t b = 0; b < p.blockCount; ++b) {
        size_t sOff = src.offset + b * srcStep;
        size_t dOff = dst.offset + b * dstStep;
        if (sOff + copyElems > src.len || dOff + copyElems > dst.len) {
            ++State().oobTensorAccesses;
            return;
        }
        for (size_t k = 0; k < copyElems; ++k) {
            dst.ptr[dOff + k] = src.ptr[sOff + k];
        }
    }
    if (markMte2) {
        State().dirtyMte2 = true;
    }
}

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyParams p)
{
    DataCopyImpl<T>(dst, src, p, true);
}

template <typename T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyParams p)
{
    DataCopyImpl<T>(dst, src, p, false);
}

template <typename T>
inline void Muls(LocalTensor<T> dst, LocalTensor<T> src, T scalar, int count)
{
    if (State().dirtyVForV) {
        ++State().missingPipeV;
    }
    for (int i = 0; i < count; ++i) {
        dst.ptr[dst.offset + i] = src.ptr[src.offset + i] * scalar;
    }
    State().dirtyVForS = true;
    State().dirtyVForV = true;
}

template <typename T>
inline void Brcb(LocalTensor<T> dst, LocalTensor<T> src, int repeatTimes, BrcbRepeatParams)
{
    if (State().dirtyVForV) {
        ++State().missingPipeV;
    }
    for (int r = 0; r < repeatTimes; ++r) {
        for (int e = 0; e < 8; ++e) {
            T val = src.ptr[src.offset + r * 8 + e];
            for (int k = 0; k < 8; ++k) {
                dst.ptr[dst.offset + (r * 8 + e) * 8 + k] = val;
            }
        }
    }
    State().dirtyVForS = true;
    State().dirtyVForV = true;
}

template <typename T>
inline void MulAddDst(LocalTensor<T> dst, LocalTensor<T> src0, LocalTensor<T> src1,
                      int mask, int repeatTimes, BinaryRepeatParams p)
{
    if (State().dirtyVForV) {
        ++State().missingPipeV;
    }
    if (repeatTimes <= 0) {
        ++State().zeroRepeatMulAddDst;
        return;
    }
    constexpr size_t elemPerBlk = 32 / sizeof(T);
    for (int r = 0; r < repeatTimes; ++r) {
        size_t dBase = dst.offset + r * p.dstRepStride * elemPerBlk;
        size_t s0Base = src0.offset + r * p.src0RepStride * elemPerBlk;
        size_t s1Base = src1.offset + r * p.src1RepStride * elemPerBlk;
        if (dBase + mask > dst.len || s0Base + mask > src0.len || s1Base + 8 > src1.len) {
            ++State().oobTensorAccesses;
            return;
        }
        for (int i = 0; i < mask; ++i) {
            dst.ptr[dBase + i] += src0.ptr[s0Base + i] * src1.ptr[s1Base + (i % 8)];
        }
    }
    State().dirtyVForS = true;
}

}  // namespace AscendC

using std::sqrt;
"""

DRIVER = r"""#include <cassert>
#include <cmath>
#include <vector>
#include "src/spotrf/kernel/potrf.hpp"

static void runCase(int realM, int realN, int padN, int blockNum)
{
    AscendC::State() = AscendC::PipeState{};
    AscendC::State().blockIdx = 0;
    std::vector<float> aData(realM * padN, 0.0f);
    std::vector<float> wData(realM * padN, 0.0f);
    for (int i = 0; i < realM; ++i) {
        aData[i * padN + i] = 4.0f;
        if (i + 1 < realM) {
            aData[i * padN + (i + 1)] = 0.5f;
            aData[(i + 1) * padN + i] = 0.5f;
        }
        for (int c = realM; c < realN; ++c) {
            aData[i * padN + c] = 0.25f * static_cast<float>((i + c) % 5 + 1);
        }
    }
    std::vector<float> aOrig = aData;
    std::vector<float> buf0(realM * padN, 0.0f);
    std::vector<float> buf1(realM * padN, 0.0f);
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> que{&buf0, &buf1, 0};
    AscendC::GlobalTensor<float> aGlobal{aData.data(), aData.size(), 0};
    AscendC::GlobalTensor<float> wGlobal{wData.data(), wData.size(), 0};
    AscendC::TBufPool<AscendC::TPosition::VECCALC, 16> pool;

    LLCustom<float> op;
    op.Init(&pool, que, aGlobal, wGlobal, realN, padN, blockNum);
    op.Process(0, 0, 0, realM, realN);

    assert(AscendC::State().zeroLenDataCopies == 0);
    assert(AscendC::State().zeroRepeatMulAddDst == 0);
    assert(AscendC::State().oobTensorAccesses == 0);
    assert(AscendC::State().missingMte2ToS == 0);
    assert(AscendC::State().missingVToS == 0);
    assert(AscendC::State().missingPipeV == 0);
    assert(AscendC::State().fetchEvents == 0);
    assert(AscendC::State().allocEvents == AscendC::State().releaseEvents);

    // Verify L^T * L reproduces the upper triangle of the diagonal block
    for (int r = 0; r < realM; ++r) {
        for (int c = r; c < realM; ++c) {
            float sum = 0.0f;
            for (int k = 0; k <= r; ++k) {
                sum += aData[k * padN + r] * aData[k * padN + c];
            }
            assert(std::fabs(sum - aOrig[r * padN + c]) < 1e-4f);
        }
    }
}

int main()
{
    // Final diagonal block case (count == 0, p == 0)
    runCase(32, 32, 32, 1);
    // Multi-panel case (count == 2, p == 1 with blockNum=1 -> 2 vector cores)
    runCase(32, 96, 96, 1);
    return 0;
}
"""


def test_spotrf_potrf_panel_sync_and_bounds(tmp_path):
    """Verify LLCustom avoids zero-len DataCopy, OOB tail MulAddDst, and missing sync."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for spotrf potrf panel host test")
    stubs = tmp_path / "stubs"
    (stubs / "lib" / "matrix" / "matmul").mkdir(parents=True)
    (stubs / "lib" / "matrix" / "matmul" / "matmul.h").write_text("#pragma once\n", encoding="utf-8")
    (stubs / "kernel_operator.h").write_text(STUB_HEADER, encoding="utf-8")
    (stubs / "driver.cpp").write_text(DRIVER, encoding="utf-8")
    exe = stubs / "spotrf_potrf_panel"
    subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Wno-unused-parameter", "-Werror",
         "-I" + str(stubs), "-I" + str(ROOT), str(stubs / "driver.cpp"), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)
