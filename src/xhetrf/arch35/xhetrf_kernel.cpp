/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "tiling/platform/platform_ascendc.h"
#include "simt_api/asc_simt.h"
#include "../kernel/xhetrf_launch.h"

#define OPS_SOLVER_XHETRF_SIMT
#include "../kernel/xhetrf_factor.hpp"

namespace Xhetrf
{
namespace
{
constexpr int LANES = 128;
constexpr int WARP = 32;
using Matrix = Triangle<float, __gm__ float*>;
using Scalar = Matrix::Scalar;

struct Candidate
{
    float score;
    int index;

    __simt_callee__ inline void Compare(float value, int row, bool upper)
    {
        // For an upper factorization the larger logical row comes first in physical storage.
        if (value > score || (value == score && (upper ? row > index : row < index)))
        {
            score = value;
            index = row;
        }
    }
};

// One warp cooperates on the column search and, when needed, the row search.
__simt_callee__ inline Candidate Maximum(const Matrix& matrix, int64_t k, int64_t pivot, int lane)
{
    Candidate best{0, static_cast<int>(k)};
    for (int64_t i = k + 1 + lane; i < matrix.n; i += WARP)
    {
        if (i != pivot)
        {
            const Scalar entry = i < pivot ? matrix.Load(pivot, i) : matrix.Load(i, pivot);
            best.Compare(entry.Magnitude(), static_cast<int>(i), matrix.upper);
        }
    }
    for (int offset = WARP / 2; offset > 0; offset /= 2)
    {
        const float score = asc_shfl_down(best.score, offset);
        const int index = asc_shfl_down(best.index, offset);
        if (lane + offset < WARP)
        {
            best.Compare(score, index, matrix.upper);
        }
    }
    return {asc_shfl(best.score, 0), asc_shfl(best.index, 0)};
}

__simt_callee__ inline Pivot SelectPivot(const Matrix& matrix, int64_t k, int lane)
{
    const Candidate column = Maximum(matrix, k, k, lane);
    const float diagonal = matrix.Load(k, k).Magnitude();
    if (column.score == 0 || diagonal >= Matrix::ALPHA * column.score)
    {
        return {k, 1};
    }
    const float other = Maximum(matrix, k, column.index, lane).score;
    const float rowMax = other > column.score ? other : column.score;
    if (rowMax == 0 || diagonal >= Matrix::ALPHA * column.score * (column.score / rowMax))
    {
        return {k, 1};
    }
    return {column.index, matrix.Load(column.index, column.index).Magnitude() >= Matrix::ALPHA * rowMax ? 1 : 2};
}

// The tail always owns the last logical pivot slot. It stores the current step width until the tail
// overwrites it with the final pivot. Zero denotes the second column of a pair. No workspace is needed.
__simt_callee__ inline int64_t StepWidth(const Matrix& matrix, __gm__ const int64_t* ipiv)
{
    return ipiv == nullptr ? 1 : ipiv[matrix.Physical(matrix.n - 1)];
}

// A same-stream kernel boundary guarantees all update blocks have finished reading the pivot columns.
__simt_callee__ inline int64_t FinishPrevious(const Matrix& matrix, __gm__ const int64_t* ipiv, int64_t k, int lane,
                                              int lanes)
{
    if (k == 0)
    {
        return 0;
    }
    const int64_t width = StepWidth(matrix, ipiv);
    Matrix::PivotBlock block{};
    if (width != 0 && matrix.PrepareBlock(k - 1, width, block))
    {
        matrix.StoreMultipliers(k - 1, width, block, lane, lanes);
    }
    Barrier();
    return width;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(WARP) void PivotVf(__gm__ float* a, __gm__ int64_t* ipiv, __gm__ int* info,
                                                       int64_t n, int64_t lda, bool upper, int64_t k)
{
    const Matrix matrix{a, n, lda, upper};
    const int lane = threadIdx.x;
    if (FinishPrevious(matrix, ipiv, k, lane, WARP) == 2)
    {
        if (lane == 0 && ipiv != nullptr)
        {
            ipiv[matrix.Physical(n - 1)] = 0;
        }
        return;
    }
    const Pivot pivot = ipiv == nullptr ? Pivot{k, 1} : SelectPivot(matrix, k, lane);
    Barrier();
    matrix.Interchange(k, pivot, lane, WARP);
    if (lane == 0)
    {
        matrix.RecordPivot(k, pivot, ipiv);
        if (ipiv != nullptr)
        {
            ipiv[matrix.Physical(n - 1)] = pivot.width;
        }
        Matrix::PivotBlock block{};
        const bool singular = !matrix.PrepareBlock(k, pivot.width, block);
        if (k == 0 || (singular && *info == 0))
        {
            *info = singular ? static_cast<int>(matrix.Physical(k) + 1) : 0;
        }
    }
}

__global__ __aicore__ void XhetrfPivotKernel(__gm__ float* a, __gm__ int64_t* ipiv, __gm__ int* info, int64_t n,
                                             int64_t lda, bool upper, int64_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<PivotVf>(dim3{WARP, 1, 1}, a, ipiv, info, n, lda, upper, k);
}

struct Update
{
    Matrix matrix;
    int64_t k;
    int64_t width;
    Matrix::PivotBlock block;
    __ubuf__ float* first;
    __ubuf__ float* second;

    __simt_callee__ inline void Cache(__ubuf__ float* slot, int lane, Scalar value) const
    {
        slot[lane] = value.re;
        slot[LANES + lane] = -value.im;
    }

    __simt_callee__ inline Scalar Read(__ubuf__ const float* slot, int i) const { return {slot[i], slot[LANES + i]}; }

    // Blocks visit disjoint columns. Adjacent lanes write contiguous rows in column-major storage.
    __simt_callee__ inline void Tile(int64_t begin, int64_t stride, int lane) const
    {
        const int64_t col = begin + lane * stride;
        if (col < matrix.n)
        {
            Cache(first, lane, matrix.Load(col, k));
            if (width == 2)
            {
                Cache(second, lane, matrix.Load(col, k + 1));
            }
        }
        Barrier();
        for (int64_t row = begin + lane; row < matrix.n; row += LANES)
        {
            Scalar x{}, y{};
            matrix.Multipliers(k, width, row, block, x, y);
            int64_t j = begin;
            for (int i = 0; i < LANES && j <= row; ++i, j += stride)
            {
                Scalar value = matrix.Load(row, j) - x * Read(first, i);
                if (width == 2)
                {
                    value = value - y * Read(second, i);
                }
                matrix.Store(row, j, value);
            }
        }
        Barrier();
    }
};

__simt_vf__ __aicore__ LAUNCH_BOUND(LANES) void UpdateVf(__gm__ float* a, __gm__ const int64_t* ipiv, int64_t n,
                                                         int64_t lda, bool upper, int64_t k)
{
    const Matrix matrix{a, n, lda, upper};
    const int64_t width = StepWidth(matrix, ipiv);
    Matrix::PivotBlock block{};
    if (width == 0 || !matrix.PrepareBlock(k, width, block))
    {
        return;
    }
    __ubuf__ float first[2 * LANES];
    __ubuf__ float second[2 * LANES];
    const Update update{matrix, k, width, block, first, second};
    const int64_t stride = gridDim.x;
    for (int64_t begin = k + width + blockIdx.x; begin < n; begin += LANES * stride)
    {
        update.Tile(begin, stride, threadIdx.x);
    }
}

__global__ __aicore__ void XhetrfUpdateKernel(__gm__ float* a, __gm__ const int64_t* ipiv, int64_t n, int64_t lda,
                                              bool upper, int64_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<UpdateVf>(dim3{LANES, 1, 1}, a, ipiv, n, lda, upper, k);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LANES) void FactorVf(__gm__ float* a, __gm__ int64_t* ipiv, __gm__ int* info,
                                                         int64_t n, int64_t lda, bool upper, int64_t k)
{
    const Matrix matrix{a, n, lda, upper};
    const int64_t previous = FinishPrevious(matrix, ipiv, k, threadIdx.x, LANES);
    const int64_t first = previous == 2 ? k + 1 : k;
    const int result = matrix.Factor(ipiv, threadIdx.x, LANES, first);
    if (threadIdx.x == 0 && (k == 0 || *info == 0))
    {
        *info = result;
    }
}

__global__ __aicore__ void XhetrfKernel(__gm__ float* a, __gm__ int64_t* ipiv, __gm__ int* info, int64_t n, int64_t lda,
                                        bool upper, int64_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<FactorVf>(dim3{LANES, 1, 1}, a, ipiv, info, n, lda, upper, k);
}
}  // namespace

void Launch(void* stream, bool upper, int64_t n, float* a, int64_t lda, int64_t* ipiv, int* info)
{
    const int64_t steps = ParallelSteps(n);
    if (steps > 0)
    {
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        const uint32_t cores = platform ? platform->GetCoreNumAiv() : 0;
        for (int64_t k = 0; k < steps; ++k)
        {
            XhetrfPivotKernel<<<1, nullptr, stream>>>(a, ipiv, info, n, lda, upper, k);
            const uint32_t blocks = UpdateBlocks(n - k - 1, cores);
            XhetrfUpdateKernel<<<blocks, nullptr, stream>>>(a, ipiv, n, lda, upper, k);
        }
    }
    XhetrfKernel<<<1, nullptr, stream>>>(a, ipiv, info, n, lda, upper, steps);
}
}  // namespace Xhetrf
