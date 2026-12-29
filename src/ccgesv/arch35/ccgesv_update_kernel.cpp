/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "kernel_operator.h"

#include "../../utils/complex_qr/arch35/complex_qr_transfer.h"
#include "ccgesv_internal.h"

namespace
{
using namespace AscendC;
using Ccgesv::LU_PANEL;
using Ccgesv::LU_TILE_COLUMNS;
using Ccgesv::LU_TILE_ROWS;

// Local memory layout, in floats: the tile a[r][c] (pitch 2 * LU_TILE_ROWS, one column per block), then the
// multipliers a[r][k] (same pitch), then the factors a[k][c] as the panel rows by tile columns submatrix,
// column-major with a pitch of 2 * LU_PANEL (one tile column per block).
constexpr uint32_t UPDATE_TILE_PITCH = 2 * LU_TILE_ROWS;
constexpr uint32_t UPDATE_RIGHT_PITCH = 2 * LU_PANEL;
constexpr uint32_t UPDATE_TILE_FLOATS = LU_TILE_COLUMNS * UPDATE_TILE_PITCH;
constexpr uint32_t UPDATE_LEFT_FLOATS = LU_PANEL * UPDATE_TILE_PITCH;
constexpr uint32_t UPDATE_RIGHT_FLOATS = LU_TILE_COLUMNS * UPDATE_RIGHT_PITCH;
constexpr uint32_t UPDATE_FLAGS_OFFSET = UPDATE_TILE_FLOATS + UPDATE_LEFT_FLOATS + UPDATE_RIGHT_FLOATS;
constexpr uint32_t UPDATE_FLAG_PITCH = 8;  // one 32-byte block per column: the store must be aligned
constexpr uint32_t UPDATE_FLAG_FLOATS = LU_TILE_COLUMNS * UPDATE_FLAG_PITCH;
constexpr uint32_t UPDATE_FLOATS = UPDATE_FLAGS_OFFSET + UPDATE_FLAG_FLOATS;

// Updates the staged tile: a[r][c] -= sum_k a[r][k] * a[k][c], each product subtracted from the tile entry.
// Lanes run along the rows, 64 at a time: a multiplier a[r][k] and the tile entry a[r][c] are gathered with a
// stride of two floats, and the factor a[k][c] is one value gathered by every lane. The written flags hold 1 in
// the slot of a column whose result is not finite, where the kernel recomputes the tile on the rescaling path.
// With Rescale set, the tile entries, multipliers and factors are scaled by powers of two and the result is
// scaled back, which recovers a sum that overflows on the plain path.
// Subtracts the panel products of column `column` from one block of 64 rows of the tile.
template <bool Rescale>
__simd_callee__ inline void ApplyPanel(Reg::RegTensor<float>& real, Reg::RegTensor<float>& imaginary,
                                       __ubuf__ float* left, __ubuf__ float* right, uint32_t column, uint32_t row,
                                       Reg::MaskReg& valid, Reg::MaskReg& full, Reg::RegTensor<uint32_t>& offsets,
                                       Reg::RegTensor<uint32_t>& zeros)
{
    constexpr float ProductScale = Rescale ? 0.5f : 1.0f;
    Reg::RegTensor<float> lr, li, ur, ui, product;
    for (uint32_t k = 0; k < static_cast<uint32_t>(LU_PANEL); ++k)
    {
        Reg::Gather(lr, left + k * UPDATE_TILE_PITCH + 2 * row, offsets, valid);
        Reg::Gather(li, left + k * UPDATE_TILE_PITCH + 2 * row + 1, offsets, valid);
        Reg::Gather(ur, right + column * UPDATE_RIGHT_PITCH + 2 * k, zeros, full);
        Reg::Gather(ui, right + column * UPDATE_RIGHT_PITCH + 2 * k + 1, zeros, full);
        if (Rescale)
        {
            Reg::Muls(lr, lr, ProductScale, valid);
            Reg::Muls(li, li, ProductScale, valid);
            Reg::Muls(ur, ur, ProductScale, full);
            Reg::Muls(ui, ui, ProductScale, full);
        }
        // (lr + li*i) * (ur + ui*i) = (lr*ur - li*ui) + (lr*ui + li*ur)*i
        Reg::Mul(product, lr, ur, valid);
        Reg::Sub(real, real, product, valid);
        Reg::Mul(product, li, ui, valid);
        Reg::Add(real, real, product, valid);
        Reg::Mul(product, lr, ui, valid);
        Reg::Sub(imaginary, imaginary, product, valid);
        Reg::Mul(product, li, ur, valid);
        Reg::Sub(imaginary, imaginary, product, valid);
    }
}

// Marks the lanes that are not finite: a non-finite value times zero is NaN, so its own comparison against
// itself is true.
__simd_callee__ inline void MarkNonFinite(Reg::RegTensor<float>& overflowed, Reg::RegTensor<float>& real,
                                          Reg::RegTensor<float>& imaginary, Reg::RegTensor<float>& zeroValue,
                                          Reg::RegTensor<float>& oneValue, Reg::MaskReg& valid, Reg::MaskReg& full)
{
    Reg::RegTensor<float> probe;
    Reg::MaskReg bad;
    Reg::Mul(probe, real, zeroValue, valid);
    Reg::Compare<float, CMPMODE::NE>(bad, probe, probe, full);
    Reg::Select(overflowed, oneValue, overflowed, bad);
    Reg::Mul(probe, imaginary, zeroValue, valid);
    Reg::Compare<float, CMPMODE::NE>(bad, probe, probe, full);
    Reg::Select(overflowed, oneValue, overflowed, bad);
}

// Updates one block of 64 rows of tile column `column`, scaling the values when Rescale is set.
template <bool Rescale>
__simd_callee__ inline void UpdateRowBlock(Reg::RegTensor<float>& overflowed, __ubuf__ float* tile,
                                           __ubuf__ float* left, __ubuf__ float* right, uint32_t column, uint32_t row,
                                           uint32_t rows, Reg::RegTensor<uint32_t>& offsets,
                                           Reg::RegTensor<uint32_t>& zeros, Reg::RegTensor<float>& zeroValue,
                                           Reg::RegTensor<float>& oneValue, Reg::MaskReg& full)
{
    constexpr float ValueScale = Rescale ? 0.25f : 1.0f;
    constexpr float ResultScale = Rescale ? 4.0f : 1.0f;
    uint32_t remaining = rows - row;
    auto valid = Reg::UpdateMask<float>(remaining);
    Reg::RegTensor<float> real, imaginary;
    Reg::Gather(real, tile + column * UPDATE_TILE_PITCH + 2 * row, offsets, valid);
    Reg::Gather(imaginary, tile + column * UPDATE_TILE_PITCH + 2 * row + 1, offsets, valid);
    if (Rescale)
    {
        Reg::Muls(real, real, ValueScale, valid);
        Reg::Muls(imaginary, imaginary, ValueScale, valid);
    }
    ApplyPanel<Rescale>(real, imaginary, left, right, column, row, valid, full, offsets, zeros);
    if (Rescale)
    {
        Reg::Muls(real, real, ResultScale, valid);
        Reg::Muls(imaginary, imaginary, ResultScale, valid);
    }
    else
    {
        MarkNonFinite(overflowed, real, imaginary, zeroValue, oneValue, valid, full);
    }
    Reg::Scatter(tile + column * UPDATE_TILE_PITCH + 2 * row, real, offsets, valid);
    Reg::Scatter(tile + column * UPDATE_TILE_PITCH + 2 * row + 1, imaginary, offsets, valid);
}

// Updates the staged tile column by column; columns and rows beyond the given counts are never written.
template <bool Rescale>
__simd_callee__ inline void LuUpdateTile(__ubuf__ float* tile, __ubuf__ float* left, __ubuf__ float* right,
                                         __ubuf__ float* flags, uint32_t rows, uint32_t columns)
{
    Reg::RegTensor<uint32_t> lane;
    Reg::RegTensor<uint32_t> offsets;
    Reg::RegTensor<uint32_t> zeros;
    Reg::RegTensor<float> zeroValue;
    Reg::RegTensor<float> oneValue;
    auto full = Reg::CreateMask<float>();
    uint32_t one = 1;
    auto firstLane = Reg::UpdateMask<float>(one);
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), int32_t(0));
    Reg::Muls(offsets, lane, uint32_t(2), full);
    Reg::Duplicate(zeros, uint32_t(0));
    Reg::Duplicate(zeroValue, 0.0f);
    Reg::Duplicate(oneValue, 1.0f);
    for (uint32_t column = 0; column < columns; ++column)
    {
        Reg::RegTensor<float> overflowed;
        Reg::Duplicate(overflowed, 0.0f);
        for (uint32_t row = 0; row < rows; row += 64)
        {
            UpdateRowBlock<Rescale>(overflowed, tile, left, right, column, row, rows, offsets, zeros, zeroValue,
                                    oneValue, full);
        }
        if (!Rescale)
        {
            Reg::RegTensor<float> flag;
            Reg::Reduce<Reg::ReduceType::MAX>(flag, overflowed, full);
            Reg::StoreAlign<float>(flags + column * UPDATE_FLAG_PITCH, flag, firstLane);
        }
    }
}

__simd_vf__ inline void LuUpdateTileVf(__ubuf__ float* tile, __ubuf__ float* left, __ubuf__ float* right,
                                       __ubuf__ float* flags, uint32_t rows, uint32_t columns)
{
    LuUpdateTile<false>(tile, left, right, flags, rows, columns);
}

__simd_vf__ inline void LuUpdateRescaleVf(__ubuf__ float* tile, __ubuf__ float* left, __ubuf__ float* right,
                                          __ubuf__ float* flags, uint32_t rows, uint32_t columns)
{
    LuUpdateTile<true>(tile, left, right, flags, rows, columns);
}

// Stages and updates the LU_TILE_ROWS by LU_TILE_COLUMNS tile at (rowFirst, columnFirst) of the trailing
// matrix. The panel is always LU_PANEL columns wide here: LuFactorize updates only after a full panel, never
// after the last, possibly shorter one.
__aicore__ inline void UpdateTile(const LocalTensor<float>& tile, const LocalTensor<float>& left,
                                  const LocalTensor<float>& right, const LocalTensor<float>& flags,
                                  const GlobalTensor<float>& matrix, uint32_t rowFirst, uint32_t columnFirst,
                                  uint32_t n, uint64_t lda, uint32_t begin)
{
    using namespace ComplexQrTransfer;
    const uint32_t rows = n - rowFirst < LU_TILE_ROWS ? n - rowFirst : LU_TILE_ROWS;
    const uint32_t columns = n - columnFirst < LU_TILE_COLUMNS ? n - columnFirst : LU_TILE_COLUMNS;
    const uint64_t tileOffset = static_cast<uint64_t>(rowFirst) * 2 + static_cast<uint64_t>(columnFirst) * lda * 2;
    const uint64_t leftOffset = static_cast<uint64_t>(rowFirst) * 2 + static_cast<uint64_t>(begin) * lda * 2;
    const uint64_t rightOffset = static_cast<uint64_t>(begin) * 2 + static_cast<uint64_t>(columnFirst) * lda * 2;
    Sync<HardEvent::V_MTE2>();
    Read(tile, matrix, tileOffset, columns, 2 * rows, 2 * lda, UPDATE_TILE_PITCH);
    Read(left, matrix, leftOffset, static_cast<uint32_t>(LU_PANEL), 2 * rows, 2 * lda, UPDATE_TILE_PITCH);
    Read(right, matrix, rightOffset, columns, 2 * static_cast<uint32_t>(LU_PANEL), 2 * lda, UPDATE_RIGHT_PITCH);
    Sync<HardEvent::MTE2_V>();
    asc_vf_call<LuUpdateTileVf>(reinterpret_cast<__ubuf__ float*>(tile.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(left.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(right.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(flags.GetPhyAddr()), rows, columns);
    Sync<HardEvent::V_S>();
    bool overflowed = false;
    for (uint32_t column = 0; column < columns; ++column)
    {
        if (flags.GetValue(column * UPDATE_FLAG_PITCH) != 0.0f)
        {
            overflowed = true;
        }
    }
    // The next tile writes the flags again, so the scalar reads must finish first.
    Sync<HardEvent::S_V>();
    if (overflowed)
    {
        // A column is not finite: restore the tile and recompute it on the rescaling path.
        Sync<HardEvent::V_MTE2>();
        Read(tile, matrix, tileOffset, columns, 2 * rows, 2 * lda, UPDATE_TILE_PITCH);
        Sync<HardEvent::MTE2_V>();
        asc_vf_call<LuUpdateRescaleVf>(reinterpret_cast<__ubuf__ float*>(tile.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ float*>(left.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ float*>(right.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ float*>(flags.GetPhyAddr()), rows, columns);
    }
    Sync<HardEvent::V_MTE3>();
    Write(matrix, tileOffset, tile, columns, 2 * rows, 2 * lda, UPDATE_TILE_PITCH);
    // The next tile refills the same buffers, so its copy must wait for this tile to be written back.
    Sync<HardEvent::MTE3_MTE2>();
}

// A block takes a grid-stride share of the tile columns of the trailing matrix for every tile row (at most
// one block per vector core).
__global__ __aicore__ void LuUpdateKernel(__gm__ float* lu, uint64_t lda, uint32_t n, uint32_t begin, uint32_t end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, UPDATE_FLOATS * sizeof(float));
    auto tile = buffer.Get<float>();
    auto left = tile[UPDATE_TILE_FLOATS];
    auto right = tile[UPDATE_TILE_FLOATS + UPDATE_LEFT_FLOATS];
    auto flags = tile[UPDATE_FLAGS_OFFSET];
    GlobalTensor<float> matrix;
    matrix.SetGlobalBuffer(lu);
    const uint32_t side = (n - end + LU_TILE_COLUMNS - 1) / LU_TILE_COLUMNS;
    const uint32_t rowTiles = (n - end + LU_TILE_ROWS - 1) / LU_TILE_ROWS;
    for (uint32_t rowTile = 0; rowTile < rowTiles; ++rowTile)
    {
        const uint32_t rowFirst = end + rowTile * LU_TILE_ROWS;
        for (uint32_t columnTile = GetBlockIdx(); columnTile < side; columnTile += GetBlockNum())
        {
            UpdateTile(tile, left, right, flags, matrix, rowFirst, end + columnTile * LU_TILE_COLUMNS, n, lda, begin);
        }
    }
}
}  // namespace

namespace Ccgesv
{
void LaunchLuUpdateKernel(uint32_t blocks, void* stream, float* lu, uint64_t lda, uint32_t n, uint32_t begin,
                          uint32_t end)
{
    LuUpdateKernel<<<blocks, nullptr, reinterpret_cast<aclrtStream>(stream)>>>(lu, lda, n, begin, end);
}
}  // namespace Ccgesv
