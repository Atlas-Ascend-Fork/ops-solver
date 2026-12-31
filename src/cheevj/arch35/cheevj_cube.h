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

#include "cheevj_kernel.h"

namespace Cheevj
{
namespace
{
// In the row-major Cube view, A, Q and each local J appear transposed.
// Stack real and imaginary panels vertically to perform each complex product with a single FP32 Mmad.
struct ComplexUpdate
{
    static constexpr int PACK = 32 / sizeof(float);
    static constexpr int INNER = 2 * PANEL;
    static constexpr int WIDTH = VECTOR_WIDTH;
    static constexpr int STRIP_SIZE = INNER * WIDTH;
    static constexpr int MAX_ROTATION = 3 * PANEL * INNER;
    static constexpr int ROTATIONS = INNER * INNER + MAX_ROTATION;
    static_assert(2 * STRIP_SIZE * sizeof(float) <= 64 * 1024, "The two input strips must fit in L0B");
    static_assert(2 * MAX_ROTATION * sizeof(float) <= 64 * 1024, "The two rotations must fit in L0A");

    AscendC::GlobalTensor<float> data;
    AscendC::GlobalTensor<float> rotations;
    AscendC::LocalTensor<float> input;
    AscendC::LocalTensor<float> output;
    int m;
    int slot;

    __aicore__ inline ComplexUpdate(LaunchParams shape, __gm__ float* work) : m(shape.order), slot(0)
    {
        data.SetGlobalBuffer(work);
        rotations.SetGlobalBuffer(work + shape.rotationOffset);
    }

    __aicore__ inline void SelectSlot(int index)
    {
        using namespace AscendC;
        slot = index;
        // Reserve space in L1 for both pairs of signed rotations before the input strips.
        const int offset = slot * STRIP_SIZE;
        input = LocalTensor<float>(TPosition::B1, (2 * ROTATIONS + offset) * sizeof(float), STRIP_SIZE);
        output = LocalTensor<float>(TPosition::CO1, offset * sizeof(float), STRIP_SIZE);
    }

    // The four GM planes contain R, I, -I and -R for J^T = R + i I.
    // The first product uses [R,-I; I,R]. The second consumes a plain transpose of the
    // intermediate result. [R,I; I,-R; -I,R] conjugates that input and emits both signs of Im.
    template <bool SECOND>
    __aicore__ inline AscendC::LocalTensor<float> LoadRotation(int pair)
    {
        using namespace AscendC;
        constexpr int height = SECOND ? 3 * PANEL : INNER;
        const int offset = slot * ROTATIONS + (SECOND ? INNER * INNER : 0);
        LocalTensor<float> j(TPosition::A1, offset * sizeof(float), height * INNER);
        const int base = pair * 4 * AREA;
        Nd2NzParams load{1, PANEL, PANEL, 0, PANEL, height, 1, 0};
        DataCopy(j, rotations[base], load);
        DataCopy(j[PANEL * PACK], rotations[base + AREA], load);
        DataCopy(j[PANEL * height], rotations[base + (SECOND ? AREA : 2 * AREA)], load);
        DataCopy(j[PANEL * height + PANEL * PACK], rotations[base + (SECOND ? 3 * AREA : 0)], load);
        if constexpr (SECOND)
        {
            DataCopy(j[2 * PANEL * PACK], rotations[base + 2 * AREA], load);
            DataCopy(j[PANEL * height + 2 * PANEL * PACK], rotations[base], load);
        }
        return j;
    }

    template <int HEIGHT>
    __aicore__ inline void Product(AscendC::LocalTensor<float> j, uint16_t width)
    {
        using namespace AscendC;
        LocalTensor<float> a(TPosition::A2, slot * MAX_ROTATION * sizeof(float), MAX_ROTATION);
        LocalTensor<float> b(TPosition::B2, slot * STRIP_SIZE * sizeof(float), STRIP_SIZE);
        LoadData(a, j, LoadData2DParamsV2{0, 0, HEIGHT / TILE, INNER / PACK, HEIGHT / TILE, HEIGHT / TILE, false, 0});
        LoadData(b, input,
                 LoadData2DParamsV2{0, 0, INNER / TILE, static_cast<uint16_t>(width / PACK), INNER / TILE,
                                    static_cast<uint16_t>(width / TILE), true, 0});
        SyncPipes<HardEvent::MTE1_M>(slot);
        Mmad(output, a, b, MmadParams{HEIGHT, width, INNER, 0, false, true});
        SyncPipes<HardEvent::M_FIX>(slot);
    }

    __aicore__ inline void UpdateVectors(int i, Pair rows, int col)
    {
        using namespace AscendC;
        const uint16_t width = m - col < WIDTH ? m - col : WIDTH;
        Nd2NzParams load{1, TILE, width, 0, static_cast<uint64_t>(m), INNER, 1, 0};
        const uint32_t base = 2U * m * m + col;
        for (int k = 0; k < 4; ++k)
        {
            const int row = k % 2 == 0 ? rows.p : rows.q;
            DataCopy(input[k * TILE * PACK], data[base + (k / 2 * m + row) * m], load);
        }
        auto rotation = LoadRotation<false>(i);
        SyncPipes<HardEvent::MTE2_MTE1>(slot);
        Product<INNER>(rotation, width);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> store{width, TILE, INNER, static_cast<uint32_t>(m)};
        // The two outputs are PANEL rows apart in L0C and one plane apart in GM.
        store.params.ndNum = 2;
        store.params.srcNdStride = PANEL;
        store.params.dstNdStride = m * m;
        Fixpipe<float, float, CFG_ROW_MAJOR>(data[base + rows.p * m], output, store);
        Fixpipe<float, float, CFG_ROW_MAJOR>(data[base + rows.q * m], output[TILE * TILE], store);
    }

    __aicore__ inline void UpdateMatrix(int i, int j, Pair rows, Pair cols)
    {
        using namespace AscendC;
        Nd2NzParams load{1, TILE, TILE, 0, static_cast<uint64_t>(m), INNER, 1, 0};
        for (int r = 0; r < 4; ++r)
        {
            const int row = r % 2 == 0 ? rows.p : rows.q;
            for (int c = 0; c < 2; ++c)
            {
                const int col = c == 0 ? cols.p : cols.q;
                DataCopy(input[r * TILE * PACK + c * TILE * INNER], data[(r / 2 * m + row) * uint32_t(m) + col], load);
            }
        }
        auto left = LoadRotation<false>(i);
        SyncPipes<HardEvent::MTE2_MTE1>(slot);
        auto right = LoadRotation<true>(j);
        Product<INNER>(left, PANEL);

        // Transpose each component of L = J_i^T (A^T)_ij back to L1, forming [Re(L)^T; Im(L)^T].
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> transpose{PANEL, PACK, INNER, PACK};
        transpose.params.srcNzC0Stride = 1;
        // Each component consists of four PACK-row slices with a constant destination stride.
        transpose.params.dnNum = PANEL / PACK;
        transpose.params.srcNzMatrixStride = PACK;
        transpose.params.dstDnMatrixStride = PACK * INNER;
        Fixpipe<float, float, CFG_COLUMN_MAJOR>(input, output, transpose);
        Fixpipe<float, float, CFG_COLUMN_MAJOR>(input[PANEL * PACK], output[PANEL * TILE], transpose);
        SyncPipes<HardEvent::FIX_MTE1>(slot);
        SyncPipes<HardEvent::MTE2_MTE1>(slot + 2);
        constexpr int height = 3 * PANEL;
        Product<height>(right, PANEL);

        // B = J_j^T L^H. Write B and B^H in the same job to retain Hermitian symmetry.
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> direct{TILE, TILE, height, static_cast<uint32_t>(m)};
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> mirror{TILE, TILE, height, static_cast<uint32_t>(m)};
        mirror.params.srcNzC0Stride = 1;
        const uint32_t plane = m * m;
        // Batch real and imaginary writes. The mirror uses the negated imaginary rows.
        direct.params.ndNum = 2;
        direct.params.srcNdStride = PANEL;
        direct.params.dstNdStride = plane;
        mirror.params.dnNum = 2;
        mirror.params.srcNzMatrixStride = 2 * PANEL;
        mirror.params.dstDnMatrixStride = plane;
        for (int r = 0; r < 2; ++r)
        {
            const int row = r == 0 ? cols.p : cols.q;
            for (int c = 0; c < 2; ++c)
            {
                const int col = c == 0 ? rows.p : rows.q;
                auto block = output[r * TILE * TILE + c * TILE * height];
                Fixpipe<float, float, CFG_ROW_MAJOR>(data[row * m + col], block, direct);
                Fixpipe<float, float, CFG_COLUMN_MAJOR>(data[col * m + row], block, mirror);
            }
        }
    }
};

__aicore__ inline void ApplyCube(LaunchParams shape, __gm__ float* work, int stage)
{
    using namespace AscendC;
    const int pairs = shape.order / PANEL;
    if (pairs <= 0) return;
    constexpr int width = ComplexUpdate::WIDTH;
    const int matrixJobs = pairs * (pairs - 1) / 2;
    const int strips = (shape.order + width - 1) / width;
    const int vectorJobs = shape.vectors ? strips * pairs : 0;
    // Partition A and Q independently. Each core visits consecutive jobs for a given left rotation.
    const int firstMatrix = shape.worker * matrixJobs / shape.workers;
    const int matrixCount = (shape.worker + 1) * matrixJobs / shape.workers - firstMatrix;
    const int firstVector = shape.worker * vectorJobs / shape.workers;
    const int vectorCount = (shape.worker + 1) * vectorJobs / shape.workers - firstVector;
    const int jobs = matrixCount + vectorCount;

    // Find the first (i, j) in the strict upper triangle once, then advance along rows.
    int i = 0;
    int j = firstMatrix;
    while (i < pairs - 1 && j >= pairs - i - 1)
    {
        j -= pairs - i - 1;
        ++i;
    }
    j += i + 1;
    ComplexUpdate update(shape, work);
    int slot = 0;
    for (int job = 0; job < jobs; ++job)
    {
        // Wait for FIX only when this core reuses a slot.
        if (job >= 2) WaitFlag<HardEvent::FIX_MTE2>(slot);
        update.SelectSlot(slot);
        if (job < matrixCount)
        {
            update.UpdateMatrix(i, j, Pivot<TILE>(2 * pairs, stage, i), Pivot<TILE>(2 * pairs, stage, j));
            if (++j == pairs)
            {
                ++i;
                j = i + 1;
            }
        }
        else
        {
            const int strip = firstVector + job - matrixCount;
            const int pair = strip / strips;
            update.UpdateVectors(pair, Pivot<TILE>(2 * pairs, stage, pair), strip % strips * width);
        }
        if (job + 2 < jobs) SetFlag<HardEvent::FIX_MTE2>(slot);
        slot ^= 1;
    }
    PipeBarrier<PIPE_ALL>();
}
}  // namespace
}  // namespace Cheevj
