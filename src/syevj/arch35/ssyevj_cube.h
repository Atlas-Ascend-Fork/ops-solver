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

#include "ssyevj_kernel.h"

namespace Syevj
{
namespace
{
// One 32 x 256 FP32 strip of Q occupies 32 KiB in L0B.
constexpr int VECTOR_WIDTH = 256;
constexpr int PACK = 32 / sizeof(float);

struct CubeUpdate
{
    int m;
    AscendC::GlobalTensor<float> data;
    AscendC::GlobalTensor<float> rotations;
    AscendC::LocalTensor<float> input;
    AscendC::LocalTensor<float> output;

    // A1 and B1 share L1. Reserve the first 32 x 32 floats for the rotation.
    __aicore__ inline void Init(LaunchParams shape, __gm__ float* work)
    {
        m = shape.order;
        input =
            AscendC::LocalTensor<float>(AscendC::TPosition::B1, PANEL * PANEL * sizeof(float), PANEL * VECTOR_WIDTH);
        output = AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 0, PANEL * VECTOR_WIDTH);
        data.SetGlobalBuffer(work);
        rotations.SetGlobalBuffer(work + shape.rotationOffset);
    }

    // The row-major view of symmetric A equals A. Column-major Q and J
    // appear transposed, so both updates use a left product by J^T.
    __aicore__ inline void Product(int pair, uint16_t width = PANEL)
    {
        using namespace AscendC;
        LocalTensor<float> j(TPosition::A1, 0, PANEL * PANEL);
        LocalTensor<float> a(TPosition::A2, 0, PANEL * PANEL);
        LocalTensor<float> b(TPosition::B2, 0, PANEL * VECTOR_WIDTH);
        DataCopy(j, rotations[pair * PANEL * PANEL], Nd2NzParams{1, PANEL, PANEL, 0, PANEL, PANEL, 1, 0});
        SyncPipes<HardEvent::MTE2_MTE1>();
        LoadData(a, j, LoadData2DParamsV2{0, 0, PANEL / TILE, PANEL / PACK, PANEL / TILE, PANEL / TILE, false, 0});
        LoadData(b, input,
                 LoadData2DParamsV2{0, 0, PANEL / TILE, static_cast<uint16_t>(width / PACK), PANEL / TILE,
                                    static_cast<uint16_t>(width / TILE), true, 0});
        // L1 can accept the next GM transfer as soon as both operands are in L0.
        SyncPipes<HardEvent::MTE1_MTE2>();
        SyncPipes<HardEvent::MTE1_M>();
        Mmad(output, a, b, MmadParams{PANEL, width, PANEL, 0, false, true});
        SyncPipes<HardEvent::M_FIX>();
    }

    __aicore__ inline void UpdateVectors(int i, Pair rows, int col)
    {
        using namespace AscendC;
        // Q^T <- J_i^T Q^T. Each job owns two 16-row strips of Q^T.
        const uint16_t width = m - col < VECTOR_WIDTH ? m - col : VECTOR_WIDTH;
        const int p = m * m + rows.p * m + col;
        const int q = m * m + rows.q * m + col;
        Nd2NzParams load{1, TILE, width, 0, static_cast<uint64_t>(m), PANEL, 1, 0};
        DataCopy(input, data[p], load);
        DataCopy(input[TILE * PACK], data[q], load);
        Product(i, width);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> store{width, TILE, PANEL, static_cast<uint32_t>(m)};
        Fixpipe<float, float, CFG_ROW_MAJOR>(data[p], output, store);
        Fixpipe<float, float, CFG_ROW_MAJOR>(data[q], output[TILE * TILE], store);
    }

    __aicore__ inline void UpdateMatrix(int i, int j, Pair rows, Pair cols)
    {
        using namespace AscendC;
        // Gather the four tiles of A_ij directly into L1 in NZ layout.
        Nd2NzParams load{1, TILE, TILE, 0, static_cast<uint64_t>(m), PANEL, 1, 0};
        for (int r = 0; r < 2; ++r)
        {
            for (int c = 0; c < 2; ++c)
            {
                const int row = r == 0 ? rows.p : rows.q;
                const int col = c == 0 ? cols.p : cols.q;
                DataCopy(input[r * TILE * PACK + c * TILE * PANEL], data[row * m + col], load);
            }
        }
        Product(i);

        // Feed (J_i^T A_ij)^T back to the second product without a GM round trip.
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> transpose{PANEL, PACK, PANEL, PACK};
        transpose.params.srcNzC0Stride = 1;
        for (int k = 0; k < PANEL; k += PACK)
            Fixpipe<float, float, CFG_COLUMN_MAJOR>(input[k * PANEL], output[k * TILE], transpose);
        SyncPipes<HardEvent::FIX_MTE1>();
        Product(j);

        // Store both the result A_ji and its exact transpose A_ij.
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> direct{TILE, TILE, PANEL, static_cast<uint32_t>(m)};
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> mirror{TILE, TILE, PANEL, static_cast<uint32_t>(m)};
        mirror.params.srcNzC0Stride = 1;
        for (int r = 0; r < 2; ++r)
        {
            for (int c = 0; c < 2; ++c)
            {
                const int row = r == 0 ? cols.p : cols.q;
                const int col = c == 0 ? rows.p : rows.q;
                auto block = output[r * TILE * TILE + c * TILE * PANEL];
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

    CubeUpdate update;
    update.Init(shape, work);
    const int offDiagonal = pairs * (pairs - 1) / 2;
    const int strips = (shape.order + VECTOR_WIDTH - 1) / VECTOR_WIDTH;
    const int jobs = offDiagonal + shape.vectors * pairs * strips;
    for (int job = GetBlockIdx(); job < jobs; job += GetBlockNum())
    {
        if (job < offDiagonal)
        {
            // Enumerate one triangle by cyclic distance. For even pairs, only
            // half of the jobs at distance pairs / 2 are distinct.
            const int i = job % pairs;
            const int j = (i + job / pairs + 1) % pairs;
            const Pair panels = i < j ? Pair{i, j} : Pair{j, i};
            const Pair rows = Pivot<TILE>(2 * pairs, stage, panels.p);
            const Pair cols = Pivot<TILE>(2 * pairs, stage, panels.q);
            update.UpdateMatrix(panels.p, panels.q, rows, cols);
        }
        else
        {
            const int index = job - offDiagonal;
            const int i = index % pairs;
            update.UpdateVectors(i, Pivot<TILE>(2 * pairs, stage, i), index / pairs * VECTOR_WIDTH);
        }
        // Finish consuming L0C before reloading operands and reusing L0.
        SyncPipes<HardEvent::FIX_MTE1>();
    }
    PipeBarrier<PIPE_ALL>();
}
}  // namespace
}  // namespace Syevj
