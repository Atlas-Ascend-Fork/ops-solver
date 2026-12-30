#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Host pipe-ordering and numerical regression tests for arch35 QR MIX kernels."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
XLARFT_MIX_HPP = REPO_ROOT / "src" / "xlarft" / "kernel" / "xlarft_mix.hpp"
MIX_COMMON_HPP = REPO_ROOT / "src" / "sgeqrf" / "kernel" / "mix_common.hpp"
T_ROWPARALLEL_HPP = REPO_ROOT / "src" / "sgeqrf" / "kernel" / "t_rowparallel.hpp"


def _extract_function(path: Path, signature_prefix: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.find(signature_prefix)
    if start == -1:
        raise AssertionError(f"Could not find {signature_prefix!r} in {path}")
    brace_open = text.find("{", start)
    if brace_open == -1:
        raise AssertionError(f"Missing opening brace for {signature_prefix!r} in {path}")
    depth = 0
    idx = brace_open
    while idx < len(text):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
        idx += 1
    raise AssertionError(f"Unbalanced braces for {signature_prefix!r} in {path}")


HARNESS_PREFIX = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#define __CCE_AICORE__
#define __aicore__

constexpr int EVENT_ID0 = 0;
constexpr int kMaxEventIds = 8;
constexpr size_t kNumHardEvents = 9;
constexpr size_t kUbBlockBytes = 32;
enum PipeType { PIPE_ALL };

struct PipeHazardTracker {
    bool mte2WritePendingForV = false;
    bool mte2WritePendingForS = false;
    bool vWritePendingForS = false;
    bool vWritePendingForMte3 = false;
    bool sWritePendingForMte3 = false;
    bool sWritePendingForV = false;
    bool sReadPendingForMte2 = false;
    bool mte3ReadPendingForMte2 = false;
    bool mte3ReadPendingForS = false;
};

struct GlobalStats {
    int pipeAllCount = 0;
    int mte2LoadCount = 0;
};

static GlobalStats g_stats;
static std::vector<std::weak_ptr<PipeHazardTracker>> g_allTrackers;
static int g_pendingEvents[kNumHardEvents][kMaxEventIds] = {};

static void FailHazard(const char* msg)
{
    std::fprintf(stderr, "HAZARD/CHECK FAIL: %s\n", msg);
    std::exit(1);
}

static void AssertNoDanglingEvents(const char* ctx)
{
    for (size_t ev = 0; ev < kNumHardEvents; ++ev) {
        for (int id = 0; id < kMaxEventIds; ++id) {
            if (g_pendingEvents[ev][id] != 0) {
                std::fprintf(stderr, "HAZARD/CHECK FAIL (%s): dangling SetFlag ev=%zu id=%d count=%d\n",
                             ctx, ev, id, g_pendingEvents[ev][id]);
                std::exit(1);
            }
        }
    }
}

static inline uint32_t AlignUp32(uint32_t v, uint32_t align)
{
    return (v + align - 1u) / align * align;
}

namespace AscendC {

enum class QuePosition { VECIN };

enum class HardEvent {
    MTE2_V = 0,
    MTE2_S = 1,
    V_S = 2,
    V_MTE3 = 3,
    S_MTE3 = 4,
    S_V = 5,
    S_MTE2 = 6,
    MTE3_MTE2 = 7,
    MTE3_S = 8,
};

struct DataCopyExtParams {
    uint16_t blockCount;
    uint32_t blockLen;
    uint32_t srcStride;
    uint32_t dstStride;
    uint32_t rsv;
};

template <typename T>
struct DataCopyPadExtParams {
    bool isPad;
    uint8_t leftPadding;
    uint8_t rightPadding;
    T paddingValue;
};

template <typename T>
struct GlobalTensor {
    T* ptr = nullptr;
    size_t cap = 0;

    GlobalTensor operator[](uint64_t off) const
    {
        if (off > cap) {
            FailHazard("GlobalTensor slice out of bounds");
        }
        return GlobalTensor{ptr + off, cap - static_cast<size_t>(off)};
    }
};

template <typename T>
struct LocalTensor {
    std::shared_ptr<std::vector<T>> storage;
    std::shared_ptr<PipeHazardTracker> tracker;
    size_t offset = 0;

    static LocalTensor Create(size_t count)
    {
        LocalTensor t;
        t.storage = std::make_shared<std::vector<T>>(count, T{});
        t.tracker = std::make_shared<PipeHazardTracker>();
        g_allTrackers.push_back(t.tracker);
        return t;
    }

    LocalTensor operator[](uint64_t off) const
    {
        if (offset + static_cast<size_t>(off) > storage->size()) {
            FailHazard("LocalTensor slice out of bounds");
        }
        LocalTensor sub = *this;
        sub.offset += static_cast<size_t>(off);
        return sub;
    }

    void SetValue(uint32_t idx, T val) const
    {
        if (offset + idx >= storage->size()) {
            FailHazard("LocalTensor::SetValue out of bounds");
        }
        if (tracker->mte2WritePendingForS) {
            FailHazard("WAW: PIPE_S SetValue without MTE2_S after DataCopyPad");
        }
        if (tracker->vWritePendingForS) {
            FailHazard("WAW: PIPE_S SetValue without V_S after Vector op");
        }
        if (tracker->mte3ReadPendingForS) {
            FailHazard("WAR: PIPE_S SetValue without MTE3_S after MTE3 store");
        }
        (*storage)[offset + idx] = val;
        tracker->sWritePendingForMte3 = true;
        tracker->sWritePendingForV = true;
    }

    T GetValue(uint32_t idx) const
    {
        if (offset + idx >= storage->size()) {
            FailHazard("LocalTensor::GetValue out of bounds");
        }
        if (tracker->mte2WritePendingForS) {
            FailHazard("RAW: PIPE_S GetValue without MTE2_S after DataCopyPad");
        }
        if (tracker->vWritePendingForS) {
            FailHazard("RAW: PIPE_S GetValue without V_S after Vector op");
        }
        tracker->sReadPendingForMte2 = true;
        return (*storage)[offset + idx];
    }
};

template <QuePosition Pos, int Depth>
struct TQue {
    size_t elemCount = 0;
    LocalTensor<float> slot;

    explicit TQue(size_t n) : elemCount(n), slot(LocalTensor<float>::Create(n)) {}

    template <typename T>
    LocalTensor<T> AllocTensor()
    {
        // Poison reused single slot to catch stale data reliance across columns/iterations.
        std::fill(slot.storage->begin(), slot.storage->end(), -777.0f);
        return slot;
    }

    template <typename T>
    void EnQue(const LocalTensor<T>&) {}

    template <typename T>
    LocalTensor<T> DeQue()
    {
        // Hardware VECIN TQue synchronizes MTE2 -> V only, NOT MTE2 -> S.
        slot.tracker->mte2WritePendingForV = false;
        return slot;
    }

    template <typename T>
    void FreeTensor(const LocalTensor<T>&) {}
};

template <typename T>
inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyExtParams& cp,
                        const DataCopyPadExtParams<T>& pd)
{
    if (dst.tracker->sReadPendingForMte2) {
        FailHazard("WAR: PIPE_MTE2 DataCopyPad overwrote LocalTensor without S_MTE2 after PIPE_S read");
    }
    if (dst.tracker->mte3ReadPendingForMte2) {
        FailHazard("WAR: PIPE_MTE2 DataCopyPad overwrote LocalTensor without MTE3_MTE2 after MTE3 store");
    }
    if (cp.blockCount == 0u || (cp.blockLen % sizeof(T)) != 0u || (cp.srcStride % sizeof(T)) != 0u) {
        FailHazard("Invalid GM->UB DataCopyExtParams (blockCount/blockLen/srcStride)");
    }
    const size_t alignElems = kUbBlockBytes / sizeof(T);
    const size_t blockElems = cp.blockLen / sizeof(T);
    const size_t gmStrideElems = cp.srcStride / sizeof(T);
    const size_t leftPad = pd.isPad ? static_cast<size_t>(pd.leftPadding) : 0u;
    const size_t rightPad = pd.isPad ? static_cast<size_t>(pd.rightPadding) : 0u;
    const size_t totalBlockElems = leftPad + blockElems + rightPad;
    const size_t ubBlockAligned =
        AlignUp32(static_cast<uint32_t>(totalBlockElems), static_cast<uint32_t>(alignElems));
    const size_t ubStepElems = ubBlockAligned + static_cast<size_t>(cp.dstStride) * alignElems;

    for (uint32_t b = 0; b < cp.blockCount; ++b) {
        const size_t srcBase = static_cast<size_t>(b) * (blockElems + gmStrideElems);
        const size_t dstBase = dst.offset + static_cast<size_t>(b) * ubStepElems;
        if (srcBase + blockElems > src.cap) {
            FailHazard("GM->UB DataCopyPad read out of GlobalTensor bounds");
        }
        if (dstBase + totalBlockElems > dst.storage->size()) {
            FailHazard("GM->UB DataCopyPad write out of LocalTensor bounds");
        }
        if (pd.isPad) {
            for (size_t i = 0; i < leftPad; ++i) {
                (*dst.storage)[dstBase + i] = pd.paddingValue;
            }
            for (size_t i = 0; i < rightPad; ++i) {
                (*dst.storage)[dstBase + leftPad + blockElems + i] = pd.paddingValue;
            }
        }
        for (size_t i = 0; i < blockElems; ++i) {
            (*dst.storage)[dstBase + leftPad + i] = src.ptr[srcBase + i];
        }
    }
    dst.tracker->mte2WritePendingForV = true;
    dst.tracker->mte2WritePendingForS = true;
    ++g_stats.mte2LoadCount;
}

template <typename T>
inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyExtParams& cp)
{
    if (src.tracker->sWritePendingForMte3) {
        FailHazard("RAW: PIPE_MTE3 DataCopyPad read LocalTensor without S_MTE3 after PIPE_S SetValue");
    }
    if (src.tracker->vWritePendingForMte3) {
        FailHazard("RAW: PIPE_MTE3 DataCopyPad read LocalTensor without V_MTE3 after Vector op");
    }
    if (cp.blockCount == 0u || (cp.blockLen % sizeof(T)) != 0u || (cp.dstStride % sizeof(T)) != 0u) {
        FailHazard("Invalid UB->GM DataCopyExtParams (blockCount/blockLen/dstStride)");
    }
    const size_t alignElems = kUbBlockBytes / sizeof(T);
    const size_t blockElems = cp.blockLen / sizeof(T);
    const size_t ubBlockAligned =
        AlignUp32(static_cast<uint32_t>(blockElems), static_cast<uint32_t>(alignElems));
    const size_t ubStepElems = ubBlockAligned + static_cast<size_t>(cp.srcStride) * alignElems;
    const size_t gmStepElems = blockElems + cp.dstStride / sizeof(T);

    for (uint32_t b = 0; b < cp.blockCount; ++b) {
        const size_t srcBase = src.offset + static_cast<size_t>(b) * ubStepElems;
        const size_t dstBase = static_cast<size_t>(b) * gmStepElems;
        if (srcBase + blockElems > src.storage->size()) {
            FailHazard("UB->GM DataCopyPad read out of LocalTensor bounds");
        }
        if (dstBase + blockElems > dst.cap) {
            FailHazard("UB->GM DataCopyPad write out of GlobalTensor bounds");
        }
        for (size_t i = 0; i < blockElems; ++i) {
            dst.ptr[dstBase + i] = (*src.storage)[srcBase + i];
        }
    }
    src.tracker->mte3ReadPendingForMte2 = true;
    src.tracker->mte3ReadPendingForS = true;
}

template <typename T>
inline void Duplicate(const LocalTensor<T>& dst, T val, uint32_t count)
{
    if (dst.offset + count > dst.storage->size()) {
        FailHazard("Duplicate write out of LocalTensor bounds");
    }
    if (dst.tracker->mte2WritePendingForV) {
        FailHazard("WAW: PIPE_V Duplicate without MTE2_V after DataCopyPad");
    }
    for (uint32_t i = 0; i < count; ++i) {
        (*dst.storage)[dst.offset + i] = val;
    }
    dst.tracker->vWritePendingForS = true;
    dst.tracker->vWritePendingForMte3 = true;
}

template <typename T>
inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalar, uint32_t count)
{
    if (dst.offset + count > dst.storage->size() || src.offset + count > src.storage->size()) {
        FailHazard("Muls out of LocalTensor bounds");
    }
    if (src.tracker->sWritePendingForV) {
        FailHazard("RAW: PIPE_V Muls without S_V/PIPE_ALL after PIPE_S write");
    }
    for (uint32_t i = 0; i < count; ++i) {
        (*dst.storage)[dst.offset + i] = (*src.storage)[src.offset + i] * scalar;
    }
    dst.tracker->vWritePendingForS = true;
    dst.tracker->vWritePendingForMte3 = true;
}

template <HardEvent Ev>
inline void SetFlag(int eventId)
{
    const size_t evIdx = static_cast<size_t>(Ev);
    if (evIdx >= kNumHardEvents || eventId < 0 || eventId >= kMaxEventIds) {
        FailHazard("SetFlag invalid HardEvent or eventId");
    }
    if (g_pendingEvents[evIdx][eventId] != 0) {
        FailHazard("SetFlag duplicate unconsumed event on same (HardEvent, eventId)");
    }
    g_pendingEvents[evIdx][eventId] = 1;
}

template <HardEvent Ev>
inline void WaitFlag(int eventId)
{
    const size_t evIdx = static_cast<size_t>(Ev);
    if (evIdx >= kNumHardEvents || eventId < 0 || eventId >= kMaxEventIds) {
        FailHazard("WaitFlag invalid HardEvent or eventId");
    }
    if (g_pendingEvents[evIdx][eventId] <= 0) {
        FailHazard("WaitFlag without matching SetFlag for (HardEvent, eventId)");
    }
    --g_pendingEvents[evIdx][eventId];

    for (auto& wk : g_allTrackers) {
        auto tr = wk.lock();
        if (!tr) {
            continue;
        }
        if constexpr (Ev == HardEvent::MTE2_V) {
            tr->mte2WritePendingForV = false;
        } else if constexpr (Ev == HardEvent::MTE2_S) {
            tr->mte2WritePendingForS = false;
            if (!tr->mte3ReadPendingForMte2) {
                tr->mte3ReadPendingForS = false;
            }
        } else if constexpr (Ev == HardEvent::V_S) {
            tr->vWritePendingForS = false;
        } else if constexpr (Ev == HardEvent::V_MTE3) {
            tr->vWritePendingForMte3 = false;
        } else if constexpr (Ev == HardEvent::S_MTE3) {
            tr->sWritePendingForMte3 = false;
        } else if constexpr (Ev == HardEvent::S_V) {
            tr->sWritePendingForV = false;
        } else if constexpr (Ev == HardEvent::S_MTE2) {
            tr->sReadPendingForMte2 = false;
        } else if constexpr (Ev == HardEvent::MTE3_MTE2) {
            tr->mte3ReadPendingForMte2 = false;
        } else if constexpr (Ev == HardEvent::MTE3_S) {
            tr->mte3ReadPendingForS = false;
        }
    }
}

template <PipeType P>
inline void PipeBarrier()
{
    ++g_stats.pipeAllCount;
    for (auto& wk : g_allTrackers) {
        if (auto tr = wk.lock()) {
            *tr = PipeHazardTracker{};
        }
    }
}

}  // namespace AscendC

#include "t_rowparallel.hpp"
"""

HARNESS_MAIN = r"""
static void ExpectNear(float a, float b, const char* msg)
{
    if (!std::isfinite(a) || std::fabs(a - b) > 1e-5f) {
        std::fprintf(stderr, "VALUE MISMATCH (%s): got=%g expected=%g\n", msg, a, b);
        std::exit(1);
    }
}

static void TestXlarftMaterializeV()
{
    const uint32_t n = 12;
    const uint32_t k = 4;
    std::vector<float> vBuf(n * k, 0.0f);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t r = 0; r < n; ++r) {
            vBuf[c * n + r] = static_cast<float>(10 * (c + 1) + r);
        }
    }
    std::vector<float> yBuf(n * k, -99.0f);
    AscendC::GlobalTensor<float> V{vBuf.data(), vBuf.size()};
    AscendC::GlobalTensor<float> Y{yBuf.data(), yBuf.size()};
    auto col = AscendC::LocalTensor<float>::Create(AlignUp32(n, 8));

    // Forward: column c=0 has d=0 (skips Duplicate)
    g_stats = GlobalStats{};
    XlarftMaterializeV(V, Y, col, n, k, n, n, false, 0, 1);
    AssertNoDanglingEvents("XlarftMaterializeV forward");
    if (g_stats.pipeAllCount != 0) {
        FailHazard("XlarftMaterializeV forward should not invoke PIPE_ALL");
    }
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t r = 0; r < n; ++r) {
            float exp = (r < c) ? 0.0f : (r == c ? 1.0f : vBuf[c * n + r]);
            ExpectNear(yBuf[c * n + r], exp, "XlarftMaterializeV forward");
        }
    }

    // Backward: last columns have tailAligned >= nAligned (skips Duplicate)
    std::fill(yBuf.begin(), yBuf.end(), -99.0f);
    g_stats = GlobalStats{};
    XlarftMaterializeV(V, Y, col, n, k, n, n, true, 0, 1);
    AssertNoDanglingEvents("XlarftMaterializeV backward");
    if (g_stats.pipeAllCount != 0) {
        FailHazard("XlarftMaterializeV backward should not invoke PIPE_ALL");
    }
    for (uint32_t c = 0; c < k; ++c) {
        const uint32_t d = n - k + c;
        for (uint32_t r = 0; r < n; ++r) {
            float exp = (r > d) ? 0.0f : (r == d ? 1.0f : vBuf[c * n + r]);
            ExpectNear(yBuf[c * n + r], exp, "XlarftMaterializeV backward");
        }
    }

    // Backward with n=20, k=8: c=0..3 have d=12..15, tailAligned=16 < nAligned=24,
    // exercising the vector Duplicate + V_S + V_MTE3 suffix-zeroing path.
    const uint32_t nWide = 20;
    const uint32_t kWide = 8;
    std::vector<float> vWide(nWide * kWide, 0.0f);
    for (uint32_t c = 0; c < kWide; ++c) {
        for (uint32_t r = 0; r < nWide; ++r) {
            vWide[c * nWide + r] = static_cast<float>(100 * (c + 1) + r);
        }
    }
    std::vector<float> yWide(nWide * kWide, -99.0f);
    AscendC::GlobalTensor<float> vWideGm{vWide.data(), vWide.size()};
    AscendC::GlobalTensor<float> yWideGm{yWide.data(), yWide.size()};
    auto colWide = AscendC::LocalTensor<float>::Create(AlignUp32(nWide, 8));
    g_stats = GlobalStats{};
    XlarftMaterializeV(vWideGm, yWideGm, colWide, nWide, kWide, nWide, nWide, true, 0, 1);
    AssertNoDanglingEvents("XlarftMaterializeV backward wide");
    if (g_stats.pipeAllCount != 0) {
        FailHazard("XlarftMaterializeV backward wide should not invoke PIPE_ALL");
    }
    for (uint32_t c = 0; c < kWide; ++c) {
        const uint32_t d = nWide - kWide + c;
        for (uint32_t r = 0; r < nWide; ++r) {
            float exp = (r > d) ? 0.0f : (r == d ? 1.0f : vWide[c * nWide + r]);
            ExpectNear(yWide[c * nWide + r], exp, "XlarftMaterializeV backward wide");
        }
    }
}

static void TestMaterializeVBlock()
{
    const uint32_t rows = 10;
    const uint32_t jb = 4;
    std::vector<float> srcBuf(rows * rows, 0.0f);
    for (uint32_t c = 0; c < rows; ++c) {
        for (uint32_t r = 0; r < rows; ++r) {
            srcBuf[c * rows + r] = static_cast<float>(c * 100 + r);
        }
    }
    std::vector<float> yBuf(rows * jb, -99.0f);
    AscendC::GlobalTensor<float> src{srcBuf.data(), srcBuf.size()};
    AscendC::GlobalTensor<float> Y{yBuf.data(), yBuf.size()};
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> qIn(AlignUp32(rows, 8));
    auto work = AscendC::LocalTensor<float>::Create(AlignUp32(rows, 8));

    MaterializeVBlock(src, Y, qIn, work, 0, jb, rows, rows, rows, 0, 1);
    AssertNoDanglingEvents("MaterializeVBlock");
    for (uint32_t c = 0; c < jb; ++c) {
        for (uint32_t r = 0; r < rows; ++r) {
            float exp = (r < c) ? 0.0f : (r == c ? 1.0f : srcBuf[c * rows + r]);
            ExpectNear(yBuf[c * rows + r], exp, "MaterializeVBlock");
        }
    }
}

static void TestBuildMinusTBlock()
{
    const uint32_t jb = 3;
    // Non-symmetric G (with SPD symmetric part) so row/column indexing bugs
    // (G(c, i) vs G(i, c)) fail immediately; StreamG=false reads G(c, i).
    std::vector<float> gBuf = {
        2.0f,  1.0f,  0.5f,
       -2.0f,  3.0f, -1.0f,
        1.5f,  2.0f,  4.0f,
    };
    std::vector<float> tauBuf = {0.5f, 0.25f, 0.5f};
    std::vector<float> tBuf(jb * jb, 0.0f);
    AscendC::GlobalTensor<float> T{tBuf.data(), tBuf.size()};
    AscendC::GlobalTensor<float> G{gBuf.data(), gBuf.size()};
    AscendC::GlobalTensor<float> tau{tauBuf.data(), tauBuf.size()};
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> qG(AlignUp32(jb * jb, 8));
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> qTau(AlignUp32(jb, 8));
    auto tl = AscendC::LocalTensor<float>::Create(jb * AlignUp32(jb, 8));

    BuildMinusTBlock(T, G, tau, qG, qTau, tl, 0, jb, 0, 1);
    AssertNoDanglingEvents("BuildMinusTBlock active");
    ExpectNear(tBuf[0 * jb + 0], -0.5f, "-T(0,0)");
    ExpectNear(tBuf[0 * jb + 1], 0.125f, "-T(0,1)");
    ExpectNear(tBuf[0 * jb + 2], 0.1875f, "-T(0,2)");
    ExpectNear(tBuf[1 * jb + 1], -0.25f, "-T(1,1)");
    ExpectNear(tBuf[1 * jb + 2], -0.125f, "-T(1,2)");
    ExpectNear(tBuf[2 * jb + 2], -0.5f, "-T(2,2)");

    BuildMinusTBlock(T, G, tau, qG, qTau, tl, 0, jb, 5, 8);
    AssertNoDanglingEvents("BuildMinusTBlock idle");
}

// Verifies BuildTRowParallel enforces MTE2_S internally before reading caller-loaded taul / gl
// even when the caller only synchronized MTE2->V via TQue<VECIN>::DeQue (no caller MTE2_S).
static void TestBuildTRowParallelDirectFromMte2()
{
    const uint32_t k = 4;
    const uint32_t ldtUb = AlignUp32(k, 8);
    // Non-symmetric G (with strictly diagonally dominant SPD symmetric part):
    // StreamG=false indexes G(c, i) while StreamG=true streams row i and indexes G(i, c),
    // so any row/column direction swap changes expected values and fails immediately.
    std::vector<float> gBuf = {
        4.0f,   1.0f,  0.5f, -0.25f,
       -0.5f,   4.0f, -1.0f,  0.5f,
        1.5f,   0.5f,  4.0f,  0.25f,
        0.75f, -0.5f,  1.0f,  4.0f,
    };
    std::vector<float> tauBuf = {0.5f, 0.25f, 0.5f, 0.25f};
    AscendC::GlobalTensor<float> G{gBuf.data(), gBuf.size()};
    AscendC::GlobalTensor<float> tauGm{tauBuf.data(), tauBuf.size()};

    // Case A: StreamG=false with both gl and taul loaded via TQue<VECIN> (mte2WritePendingForS == true)
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> qG(AlignUp32(k * k, 8));
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> qTau(AlignUp32(k, 8));
    AscendC::DataCopyPadExtParams<float> pd{false, 0, 0, 0.0f};
    auto glPre = qG.AllocTensor<float>();
    AscendC::DataCopyPad(glPre, G, {1, static_cast<uint32_t>(k * k * sizeof(float)), 0, 0, 0}, pd);
    qG.EnQue(glPre);
    glPre = qG.DeQue<float>();
    auto taulPre = qTau.AllocTensor<float>();
    AscendC::DataCopyPad(taulPre, tauGm, {1, static_cast<uint32_t>(k * sizeof(float)), 0, 0, 0}, pd);
    qTau.EnQue(taulPre);
    taulPre = qTau.DeQue<float>();

    auto tlNonStream = AscendC::LocalTensor<float>::Create(k * ldtUb);
    uint32_t rowsNs = QrCore::BuildTRowParallel<false, false>(tlNonStream, ldtUb, glPre, k, G, taulPre, k, 0, 1);
    AssertNoDanglingEvents("BuildTRowParallel StreamG=false direct from TQue");
    if (rowsNs != k) {
        FailHazard("Unexpected rowsNs");
    }
    ExpectNear(tlNonStream.GetValue(0 * ldtUb + 0), 0.5f, "NonStream T(0,0)");
    ExpectNear(tlNonStream.GetValue(0 * ldtUb + 1), -0.125f, "NonStream T(0,1)");
    ExpectNear(tlNonStream.GetValue(0 * ldtUb + 2), -0.1875f, "NonStream T(0,2)");
    ExpectNear(tlNonStream.GetValue(0 * ldtUb + 3), 0.05859375f, "NonStream T(0,3)");

    // Case B: StreamG=true with taul loaded via raw DataCopyPad (no caller MTE2_S!)
    auto gl = AscendC::LocalTensor<float>::Create(AlignUp32(k, 8));
    auto taul = AscendC::LocalTensor<float>::Create(AlignUp32(k, 8));
    AscendC::DataCopyPad(taul, tauGm, {1, static_cast<uint32_t>(k * sizeof(float)), 0, 0, 0}, pd);

    auto tlFwd = AscendC::LocalTensor<float>::Create(k * ldtUb);
    uint32_t rowsFwd = QrCore::BuildTRowParallel<false, true>(tlFwd, ldtUb, gl, k, G, taul, k, 0, 1);
    AssertNoDanglingEvents("BuildTRowParallel StreamG=true forward");
    if (rowsFwd != k) {
        FailHazard("Unexpected rowsFwd");
    }
    // StreamG=true loads row i -> G(i, c):
    // T(0,1) = -tau[1] * T(0,0) * G(1,0) = -0.25 * 0.5 * (-0.5) = 0.0625
    // T(0,2) = -tau[2] * (T(0,0) * G(2,0) + T(0,1) * G(2,1)) = -0.390625
    // T(0,3) = -tau[3] * (T(0,0)*G(3,0) + T(0,1)*G(3,1) + T(0,2)*G(3,2)) = 0.01171875
    ExpectNear(tlFwd.GetValue(0 * ldtUb + 0), 0.5f, "StreamG fwd T(0,0)");
    ExpectNear(tlFwd.GetValue(0 * ldtUb + 1), 0.0625f, "StreamG fwd T(0,1)");
    ExpectNear(tlFwd.GetValue(1 * ldtUb + 2), -0.0625f, "StreamG fwd T(1,2)");
    ExpectNear(tlFwd.GetValue(0 * ldtUb + 2), -0.390625f, "StreamG fwd T(0,2)");
    ExpectNear(tlFwd.GetValue(0 * ldtUb + 3), 0.01171875f, "StreamG fwd T(0,3)");

    // Reload taul with raw DataCopyPad for backward StreamG test too
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyPad(taul, tauGm, {1, static_cast<uint32_t>(k * sizeof(float)), 0, 0, 0}, pd);
    auto tlBwd = AscendC::LocalTensor<float>::Create(k * ldtUb);
    uint32_t rowsBwd = QrCore::BuildTRowParallel<true, true>(tlBwd, ldtUb, gl, k, G, taul, k, 0, 1);
    AssertNoDanglingEvents("BuildTRowParallel StreamG=true backward");
    if (rowsBwd != k) {
        FailHazard("Unexpected rowsBwd");
    }
    ExpectNear(tlBwd.GetValue(3 * ldtUb + 3), 0.25f, "StreamG bwd T(3,3)");
    // Verify backward lower-triangular off-diagonal recurrence (StreamG loads row i -> G(i, c)):
    // T(3,2) = -tau[2] * T(3,3) * G(2,3) = -0.5 * 0.25 * 0.25 = -0.03125
    // T(2,1) = -tau[1] * T(2,2) * G(1,2) = -0.25 * 0.5 * (-1.0) = 0.125
    // T(3,1) = -tau[1] * (T(3,2) * G(1,2) + T(3,3) * G(1,3)) = -0.0390625
    ExpectNear(tlBwd.GetValue(2 * ldtUb + 2), 0.5f, "StreamG bwd T(2,2)");
    ExpectNear(tlBwd.GetValue(3 * ldtUb + 2), -0.03125f, "StreamG bwd T(3,2)");
    ExpectNear(tlBwd.GetValue(2 * ldtUb + 1), 0.125f, "StreamG bwd T(2,1)");
    ExpectNear(tlBwd.GetValue(3 * ldtUb + 1), -0.0390625f, "StreamG bwd T(3,1)");
    ExpectNear(tlBwd.GetValue(2 * ldtUb + 3), 0.0f, "StreamG bwd upper T(2,3)");

    // Exercise XlarftStoreT multi-block strided UB->GM DataCopyPad & MTE3_S sync
    const uint32_t ldt = 6;
    std::vector<float> tgBuf(k * ldt, -55.0f);
    AscendC::GlobalTensor<float> Tg{tgBuf.data(), tgBuf.size()};
    auto sp = AscendC::LocalTensor<float>::Create(k * 8u);
    XlarftStoreT(Tg, tlFwd, sp, k, ldt, ldtUb, false, 0, 1);
    AssertNoDanglingEvents("XlarftStoreT forward");
    ExpectNear(tgBuf[0 * ldt + 0], 0.5f, "XlarftStoreT T(0,0)");
    ExpectNear(tgBuf[1 * ldt + 0], 0.0625f, "XlarftStoreT T(0,1)");
    ExpectNear(tgBuf[2 * ldt + 0], -0.390625f, "XlarftStoreT T(0,2)");
    ExpectNear(tgBuf[3 * ldt + 0], 0.01171875f, "XlarftStoreT T(0,3)");
    // Lower triangle entry (row 1, col 0) must stay untouched
    ExpectNear(tgBuf[0 * ldt + 1], -55.0f, "XlarftStoreT untouched lower");

    // Exercise multi-block GM->UB DataCopyPad with srcStride, dstStride, and left/right padding
    std::vector<float> srcGrid = {1.0f, 2.0f, 99.0f, 99.0f, 3.0f, 4.0f, 99.0f, 99.0f, 5.0f, 6.0f};
    AscendC::GlobalTensor<float> gridGm{srcGrid.data(), srcGrid.size()};
    auto padUb = AscendC::LocalTensor<float>::Create(3 * 16u);
    AscendC::DataCopyExtParams cpPad{3, static_cast<uint32_t>(2 * sizeof(float)),
                                     static_cast<uint32_t>(2 * sizeof(float)), 1u, 0u};
    AscendC::DataCopyPadExtParams<float> pdPad{true, 1u, 2u, 0.25f};
    AscendC::DataCopyPad(padUb, gridGm, cpPad, pdPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AssertNoDanglingEvents("DataCopyPad strided+padded");
    for (uint32_t b = 0; b < 3; ++b) {
        const uint32_t base = b * 16u;
        ExpectNear(padUb.GetValue(base + 0), 0.25f, "pad left");
        ExpectNear(padUb.GetValue(base + 1), static_cast<float>(2 * b + 1), "pad elem0");
        ExpectNear(padUb.GetValue(base + 2), static_cast<float>(2 * b + 2), "pad elem1");
        ExpectNear(padUb.GetValue(base + 3), 0.25f, "pad right0");
        ExpectNear(padUb.GetValue(base + 4), 0.25f, "pad right1");
    }

    // Idle core (myRows == 0): must issue 0 GM loads
    g_stats = GlobalStats{};
    uint32_t rowsIdle = QrCore::BuildTRowParallel<false, true>(tlFwd, ldtUb, gl, k, G, taul, k, 7, 8);
    AssertNoDanglingEvents("BuildTRowParallel idle");
    if (rowsIdle != 0 || g_stats.mte2LoadCount != 0) {
        FailHazard("Idle core in BuildTRowParallel should skip redundant StreamG DMA loads");
    }
}

int main()
{
    TestXlarftMaterializeV();
    TestMaterializeVBlock();
    TestBuildMinusTBlock();
    TestBuildTRowParallelDirectFromMte2();
    AssertNoDanglingEvents("main");
    return 0;
}
"""


class QrMixPipeSyncHostTest(unittest.TestCase):
    def test_qr_mix_pipe_sync_and_numerics(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(cxx, "Host C++17 compiler (g++/clang++) is required for QR mix sync regression tests")

        xlarft_mat = _extract_function(XLARFT_MIX_HPP, "__aicore__ inline void XlarftMaterializeV(")
        xlarft_store = _extract_function(XLARFT_MIX_HPP, "__aicore__ inline void XlarftStoreT(")
        mat_v_block = _extract_function(MIX_COMMON_HPP, "__aicore__ inline void MaterializeVBlock(")
        build_minus_t = _extract_function(MIX_COMMON_HPP, "__aicore__ inline void BuildMinusTBlock(")
        full_cpp = "\n\n".join([HARNESS_PREFIX, xlarft_mat, xlarft_store, mat_v_block, build_minus_t, HARNESS_MAIN])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "harness.cpp"
            exe = tmp_path / "harness"
            src.write_text(full_cpp, encoding="utf-8")
            for opt in ("-O0", "-O2"):
                cmd = [
                    cxx,
                    "-std=c++17",
                    opt,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{T_ROWPARALLEL_HPP.parent}",
                    str(src),
                    "-o",
                    str(exe),
                ]
                build = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(build.returncode, 0, msg=build.stdout + build.stderr)
                run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
                self.assertEqual(run.returncode, 0, msg=run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
