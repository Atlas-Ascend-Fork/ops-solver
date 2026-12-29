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

#include "../../utils/complex_qr/arch35/complex_qr_finite.h"
#include "../../utils/complex_qr/arch35/complex_qr_launch.h"
#include "../../utils/complex_qr/complex_qr.h"
#include "../../utils/complex_solver_kernel.hpp"
#include "../../utils/complex_solver_launch.h"
#include "ccgesv_internal.h"

namespace
{
using namespace AscendC;

__global__ __aicore__ void ValidateKernel(__gm__ const float* a, __gm__ const float* b, __gm__ int* info,
                                          Ccgesv::Matrix system, uint32_t rhs, uint64_t ldb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    FiniteCheckStorage check;
    bool bad = check.Nonfinite(a, system.rows, system.columns, system.ld, false);
    int error = bad ? 3 : 0;
    if (check.Nonfinite(b, system.rows, rhs, ldb, false) && !error)
    {
        error = 6;
    }
    check.Report(info, error);
}

// Only the tiles written by RowNorms are read; the remaining slots are uninitialized scratch.
__aicore__ inline float MaximumNorm(__gm__ const float* norms, uint32_t base, uint32_t tiles)
{
    float value = 0.0f;
    for (uint32_t tile = 0; tile < tiles; ++tile)
    {
        if (norms[base + tile] > value) value = norms[base + tile];
    }
    return value;
}

__global__ __aicore__ void FinalizeKernel(__gm__ const float* norms, __gm__ const int* info, __gm__ int* status,
                                          float root, uint32_t tiles)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    const float system = MaximumNorm(norms, Ccgesv::NORM_A * tiles, tiles);
    const float residual = MaximumNorm(norms, Ccgesv::NORM_R * tiles, tiles);
    const float solution = MaximumNorm(norms, Ccgesv::NORM_X * tiles, tiles);
    // Convergence: ||B - AX||inf < sqrt(n) * ||X||inf * ||A||inf * eps, or an exactly zero residual.
    // The product is grouped so that it overflows only when every finite residual satisfies the criterion.
    const float limit = (root * solution) * (system * 0x1p-23f);  // FLT_EPSILON
    int flag = residual == 0.0f || residual < limit ? Ccgesv::CONVERGED : Ccgesv::CONTINUE;
    if (!(residual <= 0x1.fffffep127f)) flag = Ccgesv::NONFINITE;
    GlobalTensor<int> result;
    result.SetGlobalBuffer(status, 2);
    result.SetValue(0, flag);
    result.SetValue(1, *info);
    DataCacheCleanAndInvalid<int, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(result);
}

#if __NPU_ARCH__ == 3510
using namespace ComplexSolverKernel;

// Row index of the permuted right-hand side. Replaying the row swaps of the factorization backwards from
// `position` shows which original row ends up there, so no permutation table of size n is needed.
__simt_callee__ __aicore__ inline uint32_t PermutedSource(__gm__ const int* pivots, uint32_t n, uint32_t position)
{
    for (uint32_t step = n; step-- > 0;)
    {
        const uint32_t swapped = static_cast<uint32_t>(pivots[step]) - 1U;
        if (position == step)
            position = swapped;
        else if (position == swapped)
            position = step;
    }
    return position;
}

// Solves L * y = P * b; each block loops over its right-hand side columns. The rows are processed in tiles of
// TILE_ROWS: a tile subtracts the columns solved by earlier tiles, reading their solutions from the output,
// then eliminates its own columns. Local memory therefore holds one tile instead of a whole column, and the
// kernel does not bound n.
__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void LowerSolveVf(
    uint32_t rhs, uint32_t n, uint64_t lda, __gm__ const aclFloatComplex* lu, __gm__ const int* pivots,
    uint64_t rhsStride, __gm__ const aclFloatComplex* rhsMatrix, __gm__ aclFloatComplex* out, __gm__ const int* info)
{
    if (info[0] != 0) return;
    __ubuf__ float values[2 * Ccgesv::TILE_ROWS];
    auto* y = reinterpret_cast<__ubuf__ aclFloatComplex*>(values);
    // One block loops over right-hand sides, so the grid stays bounded for large right-hand-side counts.
    for (uint32_t columnIndex = blockIdx.x; columnIndex < rhs; columnIndex += gridDim.x)
    {
        __gm__ const aclFloatComplex* b = rhsMatrix + static_cast<uint64_t>(columnIndex) * rhsStride;
        __gm__ aclFloatComplex* solved = out + static_cast<uint64_t>(columnIndex) * n;
        for (uint32_t first = 0; first < n; first += Ccgesv::TILE_ROWS)
        {
            const uint32_t count = n - first < Ccgesv::TILE_ROWS ? n - first : Ccgesv::TILE_ROWS;
            for (uint32_t row = threadIdx.x; row < count; row += blockDim.x)
                Store(y, row, Load(b, PermutedSource(pivots, n, first + row)));
            asc_syncthreads();
            for (uint32_t column = 0; column < first; ++column)
            {
                const auto known = Load(solved, column);
                for (uint32_t row = threadIdx.x; row < count; row += blockDim.x)
                    Store(y, row, PanelSubMul(Load(y, row), Load(lu, column * lda + first + row), known));
            }
            asc_syncthreads();
            for (uint32_t column = 0; column < count; ++column)
            {
                const auto known = Load(y, column);
                for (uint32_t row = column + 1 + threadIdx.x; row < count; row += blockDim.x)
                    Store(y, row, PanelSubMul(Load(y, row), Load(lu, (first + column) * lda + first + row), known));
                asc_syncthreads();
            }
            for (uint32_t row = threadIdx.x; row < count; row += blockDim.x) Store(solved, first + row, Load(y, row));
            asc_syncthreads();
        }
    }
}

// Adds sign * left * right to a compensated sum. The FMA term carries the exact
// product rounding error, so the residual stays accurate under heavy cancellation.
__simt_callee__ __aicore__ inline void Accumulate(float& sum, float& error, float left, float right, float sign)
{
    float product = left * right;
    float value = sign * product;
    float total = sum + value;
    error += Abs(sum) >= Abs(value) ? ((sum - total) + value) : ((value - total) + sum);
    error += sign * fmaf(left, right, -product);
    sum = total;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void ResidualVf(
    uint32_t n, uint32_t tiles, uint32_t rhs, uint64_t lda, uint64_t ldx, uint64_t ldb, uint64_t ldr,
    __gm__ const aclFloatComplex* a, __gm__ const aclFloatComplex* x, __gm__ const aclFloatComplex* b,
    __gm__ aclFloatComplex* r)
{
    const uint64_t tasks = static_cast<uint64_t>(tiles) * rhs;
    for (uint64_t task = blockIdx.x; task < tasks; task += gridDim.x)
    {
        const uint32_t row = static_cast<uint32_t>(task % tiles) * blockDim.x + threadIdx.x;
        const uint64_t column = task / tiles;
        if (row >= n) continue;
        float real = 0.0f, imag = 0.0f, realError = 0.0f, imagError = 0.0f;
        for (uint32_t step = 0; step < n; ++step)
        {
            auto value = Load(a, step * lda + row);
            auto solution = Load(x, column * ldx + step);
            Accumulate(real, realError, value.real, solution.real, 1.0f);
            Accumulate(real, realError, value.imag, solution.imag, -1.0f);
            Accumulate(imag, imagError, value.real, solution.imag, 1.0f);
            Accumulate(imag, imagError, value.imag, solution.real, 1.0f);
        }
        auto rhsValue = Load(b, column * ldb + row);
        Store(r, column * ldr + row, {rhsValue.real - (real + realError), rhsValue.imag - (imag + imagError)});
    }
}

__simt_callee__ __aicore__ inline float Magnitude(float real, float imag)
{
    float low = Abs(real), high = Abs(imag);
    if (low > high)
    {
        float swap = low;
        low = high;
        high = swap;
    }
    // Scale before squaring so that any finite complex value has a finite magnitude.
    return high == 0.0f ? 0.0f : high * sqrtf(1.0f + (low / high) * (low / high));
}

__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void RowNormVf(uint32_t n, uint32_t columns, uint64_t ld,
                                                                           __gm__ const aclFloatComplex* matrix,
                                                                           __gm__ float* partial)
{
    __ubuf__ float warps[Ccgesv::THREADS / 32];
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (uint32_t column = 0; column < columns && row < n; ++column)
    {
        auto value = Load(matrix, column * ld + row);
        sum += Magnitude(value.real, value.imag);
    }
    // A NaN row would lose every maximum comparison and read as a zero norm; keep it visible.
    if (!(sum == sum)) sum = __builtin_inff();
    for (int offset = 16; offset > 0; offset /= 2)
    {
        float other = asc_shfl_down(sum, offset);
        if (threadIdx.x % 32 + offset < 32 && other > sum) sum = other;
    }
    if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = sum;
    asc_syncthreads();
    if (threadIdx.x == 0)
    {
        float value = 0.0f;
        for (uint32_t warp = 0; warp < blockDim.x / 32; ++warp)
        {
            if (warps[warp] > value) value = warps[warp];
        }
        partial[blockIdx.x] = value;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void AccumulateVf(uint64_t count, uint32_t rows,
                                                                              uint64_t ldx, uint64_t ldd,
                                                                              __gm__ aclFloatComplex* x,
                                                                              __gm__ const aclFloatComplex* d)
{
    // Linear index -> (row, column) keeps both streams unit-stride within a column.
    for (uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
         index += static_cast<uint64_t>(gridDim.x) * blockDim.x)
    {
        const uint32_t row = static_cast<uint32_t>(index % rows), column = static_cast<uint32_t>(index / rows);
        auto value = Load(x, column * ldx + row);
        auto update = Load(d, column * ldd + row);
        Store(x, column * ldx + row, {value.real + update.real, value.imag + update.imag});
    }
}
#endif

__global__ __aicore__ void LowerSolveKernel(uint32_t rhs, uint32_t n, uint64_t lda, __gm__ const uint8_t* lu,
                                            __gm__ const uint8_t* pivots, uint64_t rhsStride, __gm__ const uint8_t* b,
                                            __gm__ uint8_t* y, __gm__ const uint8_t* info)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<LowerSolveVf>(
        dim3{Ccgesv::THREADS, 1, 1}, rhs, n, lda, reinterpret_cast<__gm__ const aclFloatComplex*>(lu),
        reinterpret_cast<__gm__ const int*>(pivots), rhsStride, reinterpret_cast<__gm__ const aclFloatComplex*>(b),
        reinterpret_cast<__gm__ aclFloatComplex*>(y), reinterpret_cast<__gm__ const int*>(info));
#endif
}

// Solves U * x = y; each block loops over its right-hand side columns, in tiles of TILE_ROWS from the last rows to the
// first. A tile subtracts the columns solved by later tiles, reading their solutions from the output, then
// solves its own columns from the last to the first. Local memory holds one tile, so the kernel does not bound n.
// The factorization reports an exactly zero diagonal entry through info before this kernel runs; should one
// still be met, the rows of the tile being solved and of the earlier tiles are left untouched.
__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void UpperSolveVf(
    uint32_t rhsCount, uint32_t n, uint64_t lda, uint64_t ldx, __gm__ const aclFloatComplex* lu,
    __gm__ const aclFloatComplex* y, __gm__ aclFloatComplex* x, __gm__ const int* info)
{
    if (info[0] != 0) return;
    __ubuf__ float values[2 * Ccgesv::TILE_ROWS];
    auto* v = reinterpret_cast<__ubuf__ aclFloatComplex*>(values);
    // One block loops over right-hand sides, so the grid stays bounded for large right-hand-side counts.
    for (uint32_t columnIndex = blockIdx.x; columnIndex < rhsCount; columnIndex += gridDim.x)
    {
        __gm__ const aclFloatComplex* rhs = y + static_cast<uint64_t>(columnIndex) * n;
        __gm__ aclFloatComplex* target = x + static_cast<uint64_t>(columnIndex) * ldx;
        for (uint32_t end = n; end > 0;)
        {
            const uint32_t first = end > Ccgesv::TILE_ROWS ? end - Ccgesv::TILE_ROWS : 0;
            const uint32_t count = end - first;
            for (uint32_t row = threadIdx.x; row < count; row += blockDim.x) Store(v, row, Load(rhs, first + row));
            asc_syncthreads();
            for (uint32_t column = end; column < n; ++column)
            {
                const auto known = Load(target, column);
                for (uint32_t row = threadIdx.x; row < count; row += blockDim.x)
                    Store(v, row, PanelSubMul(Load(v, row), Load(lu, column * lda + first + row), known));
            }
            asc_syncthreads();
            for (uint32_t column = count; column-- > 0;)
            {
                const aclFloatComplex diagonal = Load(lu, (first + column) * lda + first + column);
                if (Zero(diagonal)) return;
                if (threadIdx.x == 0) Store(v, column, DivideByPivot(Load(v, column), diagonal));
                asc_syncthreads();
                const auto known = Load(v, column);
                for (uint32_t row = threadIdx.x; row < column; row += blockDim.x)
                    Store(v, row, PanelSubMul(Load(v, row), Load(lu, (first + column) * lda + first + row), known));
                asc_syncthreads();
            }
            for (uint32_t row = threadIdx.x; row < count; row += blockDim.x) Store(target, first + row, Load(v, row));
            asc_syncthreads();
            end = first;
        }
    }
}

__global__ __aicore__ void UpperSolveKernel(uint32_t rhs, uint32_t n, uint64_t lda, uint64_t ldx,
                                            __gm__ const uint8_t* lu, __gm__ const uint8_t* y, __gm__ uint8_t* x,
                                            __gm__ uint8_t* info)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<UpperSolveVf>(dim3{Ccgesv::THREADS, 1, 1}, rhs, n, lda, ldx,
                              reinterpret_cast<__gm__ const aclFloatComplex*>(lu),
                              reinterpret_cast<__gm__ const aclFloatComplex*>(y),
                              reinterpret_cast<__gm__ aclFloatComplex*>(x), reinterpret_cast<__gm__ int*>(info));
#endif
}

__global__ __aicore__ void ResidualKernel(uint32_t n, uint32_t tiles, uint32_t rhs, uint64_t lda, uint64_t ldx,
                                          uint64_t ldb, uint64_t ldr, __gm__ const uint8_t* a, __gm__ const uint8_t* x,
                                          __gm__ const uint8_t* b, __gm__ uint8_t* r)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<ResidualVf>(
        dim3{Ccgesv::THREADS, 1, 1}, n, tiles, rhs, lda, ldx, ldb, ldr,
        reinterpret_cast<__gm__ const aclFloatComplex*>(a), reinterpret_cast<__gm__ const aclFloatComplex*>(x),
        reinterpret_cast<__gm__ const aclFloatComplex*>(b), reinterpret_cast<__gm__ aclFloatComplex*>(r));
#endif
}

__global__ __aicore__ void RowNormKernel(uint32_t n, uint32_t columns, uint64_t ld, __gm__ const uint8_t* matrix,
                                         __gm__ uint8_t* norms, uint32_t base)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<RowNormVf>(dim3{Ccgesv::THREADS, 1, 1}, n, columns, ld,
                           reinterpret_cast<__gm__ const aclFloatComplex*>(matrix),
                           reinterpret_cast<__gm__ float*>(norms) + base);
#endif
}

__global__ __aicore__ void AccumulateKernel(uint64_t count, uint32_t rows, uint64_t ldx, uint64_t ldd,
                                            __gm__ uint8_t* x, __gm__ const uint8_t* d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<AccumulateVf>(dim3{Ccgesv::THREADS, 1, 1}, count, rows, ldx, ldd,
                              reinterpret_cast<__gm__ aclFloatComplex*>(x),
                              reinterpret_cast<__gm__ const aclFloatComplex*>(d));
#endif
}

// Copies a column-major matrix between two leading dimensions. The linear index keeps both streams unit-stride
// within a column.
__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void CopyMatrixVf(uint32_t rows, uint32_t columns,
                                                                              uint64_t sourceStride,
                                                                              uint64_t targetStride,
                                                                              __gm__ const aclFloatComplex* source,
                                                                              __gm__ aclFloatComplex* target)
{
    const uint64_t count = static_cast<uint64_t>(rows) * columns;
    for (uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += static_cast<uint64_t>(gridDim.x) * blockDim.x)
    {
        uint32_t row = static_cast<uint32_t>(index % rows), column = static_cast<uint32_t>(index / rows);
        Store(target, column * targetStride + row, Load(source, column * sourceStride + row));
    }
}

// Writes `value` to the first entry of info.
__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void SetInfoVf(__gm__ int* info, int value)
{
    if (threadIdx.x == 0) info[0] = value;
}

__global__ __aicore__ void SetInfoKernel(__gm__ uint8_t* info, int value)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<SetInfoVf>(dim3{Ccgesv::THREADS, 1, 1}, reinterpret_cast<__gm__ int*>(info), value);
#endif
}

// Factors the columns [begin, end), a slice of the panel [.., panelEnd), in one block with partial pivoting.
// Every pivot row interchange is applied to the columns [0, panelEnd); the columns to the right of the panel
// are permuted by LuPermuteKernel. The update caused by a column inside the panel covers the panel rows below
// it; the rows below the panel are updated by LuLowerKernel before the next slice is factored.
__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void LuPanelVf(uint32_t n, uint64_t lda,
                                                                           __gm__ aclFloatComplex* lu,
                                                                           __gm__ int* pivots, __gm__ int* info,
                                                                           uint32_t begin, uint32_t end,
                                                                           uint32_t panelEnd)
{
    __ubuf__ uint32_t scores[Ccgesv::THREADS / 32];
    __ubuf__ int rows[Ccgesv::THREADS / 32];
    for (uint32_t column = begin; column < end; ++column)
    {
        const int pivot =
            FindPivot(lu, static_cast<int>(n), static_cast<int>(lda), static_cast<int>(column), scores, rows);
        if (threadIdx.x == 0)
        {
            pivots[column] = pivot + 1;
            if (info[0] == 0 && Zero(Load(lu, static_cast<uint64_t>(column) * lda + pivot)))
            {
                info[0] = static_cast<int>(column) + 1;
            }
        }
        SwapRows(lu, static_cast<int>(panelEnd), static_cast<int>(lda), static_cast<int>(column), pivot);
        DivideColumn(lu, static_cast<int>(n), static_cast<int>(lda), static_cast<int>(column));
        // Update inside the panel: the panel rows below `column`, in the panel columns to the right of `column`.
        const uint32_t below = panelEnd - column - 1;
        for (uint32_t index = threadIdx.x; index < below * below; index += blockDim.x)
        {
            const uint32_t row = column + 1 + index % below;
            const uint32_t target = column + 1 + index / below;
            const uint64_t offset = static_cast<uint64_t>(target) * lda + row;
            Store(lu, offset,
                  PanelSubMul(Load(lu, offset), Load(lu, static_cast<uint64_t>(column) * lda + row),
                              Load(lu, static_cast<uint64_t>(target) * lda + column)));
        }
        asc_syncthreads();
    }
}

__global__ __aicore__ void LuPanelKernel(uint32_t n, uint64_t lda, __gm__ uint8_t* lu, __gm__ uint8_t* pivots,
                                         __gm__ uint8_t* info, uint32_t begin, uint32_t end, uint32_t panelEnd)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<LuPanelVf>(dim3{Ccgesv::THREADS, 1, 1}, n, lda, reinterpret_cast<__gm__ aclFloatComplex*>(lu),
                           reinterpret_cast<__gm__ int*>(pivots), reinterpret_cast<__gm__ int*>(info), begin, end,
                           panelEnd);
#endif
}

// Applies the row interchanges of the panel [begin, end) to the columns [end, n). One thread owns a column, so
// the successive interchanges keep their order within a column.
__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void LuPermuteVf(uint32_t n, uint64_t lda,
                                                                             __gm__ aclFloatComplex* lu,
                                                                             __gm__ const int* pivots, uint32_t begin,
                                                                             uint32_t end)
{
    const uint32_t column = end + blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= n) return;
    const uint64_t base = column * lda;
    for (uint32_t step = begin; step < end; ++step)
    {
        const uint32_t swapped = static_cast<uint32_t>(pivots[step]) - 1U;
        if (swapped == step) continue;
        const aclFloatComplex low = Load(lu, base + step);
        Store(lu, base + step, Load(lu, base + swapped));
        Store(lu, base + swapped, low);
    }
}

__global__ __aicore__ void LuPermuteKernel(uint32_t n, uint64_t lda, __gm__ uint8_t* lu, __gm__ uint8_t* pivots,
                                           uint32_t begin, uint32_t end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<LuPermuteVf>(dim3{Ccgesv::THREADS, 1, 1}, n, lda, reinterpret_cast<__gm__ aclFloatComplex*>(lu),
                             reinterpret_cast<__gm__ const int*>(pivots), begin, end);
#endif
}

// Applies the factored slice [first, last) of the panel [.., panelEnd) to the rows below the panel: for
// r >= panelEnd and last <= c < panelEnd, a[r][c] -= sum over k in [first, last) of a[r][k] * a[k][c], with the
// multipliers a[r][k] taken as they are before the update.
__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void LuLowerVf(uint32_t n, uint64_t lda,
                                                                           __gm__ aclFloatComplex* lu, uint32_t first,
                                                                           uint32_t last, uint32_t panelEnd)
{
    const uint32_t slice = last - first;
    const uint32_t columns = panelEnd - last;
    const uint64_t count = static_cast<uint64_t>(n - panelEnd) * columns;
    for (uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += static_cast<uint64_t>(gridDim.x) * blockDim.x)
    {
        const uint32_t row = panelEnd + static_cast<uint32_t>(index / columns);
        const uint32_t column = last + static_cast<uint32_t>(index % columns);
        // The products accumulate through PanelSubMul, which rescales when the result
        // overflows. PanelSubMul(x, a, b) returns x - a * b, so the multiplier is negated to add the product.
        aclFloatComplex sum = {0.0f, 0.0f};
        for (uint32_t k = 0; k < slice; ++k)
        {
            const auto multiplier = Load(lu, static_cast<uint64_t>(first + k) * lda + row);
            const auto factor = Load(lu, static_cast<uint64_t>(column) * lda + first + k);
            const aclFloatComplex negated = {-multiplier.real, -multiplier.imag};
            sum = PanelSubMul(sum, negated, factor);
        }
        const uint64_t offset = static_cast<uint64_t>(column) * lda + row;
        auto value = Load(lu, offset);
        value.real -= sum.real;
        value.imag -= sum.imag;
        Store(lu, offset, value);
    }
}

__global__ __aicore__ void LuLowerKernel(uint32_t n, uint64_t lda, __gm__ uint8_t* lu, uint32_t first, uint32_t last,
                                         uint32_t panelEnd)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<LuLowerVf>(dim3{Ccgesv::THREADS, 1, 1}, n, lda, reinterpret_cast<__gm__ aclFloatComplex*>(lu), first,
                           last, panelEnd);
#endif
}

// Updates the rows of the panel below `column` in the columns at the right of the panel, once column `column`
// has been factored: a[r][c] -= a[r][column] * a[column][c] for column < r < end and c >= end. The factored
// row a[column][c] must already include the earlier panel columns, so these updates run one column at a time.
__simt_vf__ __aicore__ LAUNCH_BOUND(Ccgesv::THREADS) inline void LuUpperVf(uint32_t n, uint64_t lda,
                                                                           __gm__ aclFloatComplex* lu, uint32_t column,
                                                                           uint32_t end)
{
    const uint32_t rows = end - column - 1;
    const uint64_t count = static_cast<uint64_t>(rows) * (n - end);
    for (uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += static_cast<uint64_t>(gridDim.x) * blockDim.x)
    {
        const uint32_t row = column + 1 + static_cast<uint32_t>(index % rows);
        const uint32_t target = end + static_cast<uint32_t>(index / rows);
        const uint64_t offset = static_cast<uint64_t>(target) * lda + row;
        Store(lu, offset,
              PanelSubMul(Load(lu, offset), Load(lu, static_cast<uint64_t>(column) * lda + row),
                          Load(lu, static_cast<uint64_t>(target) * lda + column)));
    }
}

__global__ __aicore__ void LuUpperKernel(uint32_t n, uint64_t lda, __gm__ uint8_t* lu, uint32_t column, uint32_t end)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<LuUpperVf>(dim3{Ccgesv::THREADS, 1, 1}, n, lda, reinterpret_cast<__gm__ aclFloatComplex*>(lu), column,
                           end);
#endif
}

__global__ __aicore__ void CopyMatrixKernel(uint32_t rows, uint32_t columns, uint64_t sourceStride,
                                            uint64_t targetStride, __gm__ const uint8_t* source, __gm__ uint8_t* target)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<CopyMatrixVf>(dim3{Ccgesv::THREADS, 1, 1}, rows, columns, sourceStride, targetStride,
                              reinterpret_cast<__gm__ const aclFloatComplex*>(source),
                              reinterpret_cast<__gm__ aclFloatComplex*>(target));
#endif
}
}  // namespace

namespace Ccgesv
{
void Validate(const float* a, const float* b, int* info, Matrix system, uint32_t rhs, uint64_t ldb, void* stream)
{
    ComplexQrInfo(info, 0x7fffffff, stream);
    ValidateKernel<<<ComplexQrVectorCores(), nullptr, stream>>>(a, b, info, system, rhs, ldb);
    LaunchFinalizeInfoKernel(1, stream, info);
}

void LowerSolve(const float* lu, uint64_t lda, const int* pivots, const float* b, uint64_t rhsStride, float* y,
                const int* info, uint32_t n, uint32_t rhs, void* stream)
{
    if (rhs == 0)
    {
        return;
    }
    const uint32_t cores = ComplexQrVectorCores();
    const uint32_t blocks = rhs < cores ? rhs : cores;
    LowerSolveKernel<<<blocks, nullptr, stream>>>(
        rhs, n, lda, reinterpret_cast<const uint8_t*>(lu), reinterpret_cast<const uint8_t*>(pivots), rhsStride,
        reinterpret_cast<const uint8_t*>(b), reinterpret_cast<uint8_t*>(y), reinterpret_cast<const uint8_t*>(info));
}

void UpperSolve(const float* lu, uint64_t lda, const float* y, float* x, uint64_t ldx, int* info, uint32_t n,
                uint32_t rhs, void* stream)
{
    if (rhs == 0)
    {
        return;
    }
    const uint32_t cores = ComplexQrVectorCores();
    const uint32_t blocks = rhs < cores ? rhs : cores;
    UpperSolveKernel<<<blocks, nullptr, stream>>>(rhs, n, lda, ldx, reinterpret_cast<const uint8_t*>(lu),
                                                  reinterpret_cast<const uint8_t*>(y), reinterpret_cast<uint8_t*>(x),
                                                  reinterpret_cast<uint8_t*>(info));
}

void SetInfo(int* info, int value, void* stream)
{
    SetInfoKernel<<<1, nullptr, stream>>>(reinterpret_cast<uint8_t*>(info), value);
}

// Blocked LU factorization with partial pivoting of the column-major n-by-n matrix lu. The matrix is factored
// panel by panel, and each panel slice by slice: after a slice, its effect on the rows below the panel is
// applied by all cores, so the next slice is factored from up-to-date values. When the panel is factored, its
// row interchanges are applied to the columns at its right, its multipliers update those columns, and its
// products update the trailing matrix. info receives the 1-based index of the first exactly zero pivot.
void LuFactorize(float* lu, uint64_t lda, int* pivots, int* info, uint32_t n, void* stream)
{
    for (uint32_t begin = 0; begin < n; begin += LU_PANEL)
    {
        const uint32_t end = begin + LU_PANEL < n ? begin + LU_PANEL : n;
        for (uint32_t first = begin; first < end; first += LU_SLICE)
        {
            const uint32_t last = first + LU_SLICE < end ? first + LU_SLICE : end;
            LuPanelKernel<<<1, nullptr, stream>>>(n, lda, reinterpret_cast<uint8_t*>(lu),
                                                  reinterpret_cast<uint8_t*>(pivots), reinterpret_cast<uint8_t*>(info),
                                                  first, last, end);
            if (last < end)
            {
                const uint32_t rowTiles = (n - end + LU_TILE_ROWS - 1) / LU_TILE_ROWS;
                const uint32_t blocks = rowTiles < LU_BLOCKS ? rowTiles : LU_BLOCKS;
                // The last panel has no rows below it, so there is nothing to launch.
                if (blocks > 0)
                {
                    LuLowerKernel<<<blocks, nullptr, stream>>>(n, lda, reinterpret_cast<uint8_t*>(lu), first, last,
                                                               end);
                }
            }
        }
        if (end < n)
        {
            // The row interchanges of the whole panel reach the right-hand columns first; the updates of the
            // panel rows then run column by column, each on the rows below it inside the panel.
            LuPermuteKernel<<<(n - end + THREADS - 1) / THREADS, nullptr, stream>>>(
                n, lda, reinterpret_cast<uint8_t*>(lu), reinterpret_cast<uint8_t*>(pivots), begin, end);
            for (uint32_t column = begin; column + 1 < end; ++column)
            {
                const uint64_t tasks = static_cast<uint64_t>(end - column - 1) * (n - end);
                const uint32_t blocks = ComplexSolverLinearBlocks<THREADS>(tasks, ComplexQrVectorCores());
                if (blocks > 0)
                {
                    LuUpperKernel<<<blocks, nullptr, stream>>>(n, lda, reinterpret_cast<uint8_t*>(lu), column, end);
                }
            }
            const uint32_t rowTiles = (n - end + LU_TILE_ROWS - 1) / LU_TILE_ROWS;
            const uint32_t tiles = rowTiles * ((n - end + LU_TILE_COLUMNS - 1) / LU_TILE_COLUMNS);
            // One block per vector core; each block loops over tiles.
            LaunchLuUpdateKernel(ComplexSolverUsedBlocks(tiles, ComplexQrVectorCores()), stream, lu, lda, n, begin,
                                 end);
        }
    }
}

void CopyMatrix(const float* source, float* target, uint32_t rows, uint32_t columns, uint64_t sourceStride,
                uint64_t targetStride, void* stream)
{
    const uint64_t count = static_cast<uint64_t>(rows) * columns;
    uint32_t blocks = ComplexSolverLinearBlocks<Ccgesv::THREADS>(count, ComplexQrVectorCores());
    CopyMatrixKernel<<<blocks, nullptr, stream>>>(rows, columns, sourceStride, targetStride,
                                                  reinterpret_cast<const uint8_t*>(source),
                                                  reinterpret_cast<uint8_t*>(target));
}

void Accumulate(float* x, uint64_t ldx, const float* d, uint32_t n, uint32_t rhs, void* stream)
{
    const uint64_t count = static_cast<uint64_t>(n) * rhs;
    if (count == 0)
    {
        return;
    }
    uint32_t blocks = ComplexSolverLinearBlocks<Ccgesv::THREADS>(count, ComplexQrVectorCores());
    AccumulateKernel<<<blocks, nullptr, stream>>>(count, n, ldx, n, reinterpret_cast<uint8_t*>(x),
                                                  reinterpret_cast<const uint8_t*>(d));
}

void Residual(const float* a, uint64_t lda, const float* x, uint64_t ldx, const float* b, uint64_t ldb, float* r,
              uint32_t n, uint32_t rhs, void* stream)
{
    uint32_t tiles = (n + THREADS - 1) / THREADS;
    const uint64_t tasks = static_cast<uint64_t>(tiles) * rhs;
    if (tasks == 0)
    {
        return;
    }
    const uint32_t cores = ComplexQrVectorCores();
    const uint32_t blocks = tasks < cores ? static_cast<uint32_t>(tasks) : cores;
    ResidualKernel<<<blocks, nullptr, stream>>>(n, tiles, rhs, lda, ldx, ldb, n, reinterpret_cast<const uint8_t*>(a),
                                                reinterpret_cast<const uint8_t*>(x),
                                                reinterpret_cast<const uint8_t*>(b), reinterpret_cast<uint8_t*>(r));
}

void RowNorms(const float* matrix, uint64_t ld, uint32_t rows, uint32_t columns, float* norms, uint32_t base,
              void* stream)
{
    RowNormKernel<<<(rows + THREADS - 1) / THREADS, nullptr, stream>>>(
        rows, columns, ld, reinterpret_cast<const uint8_t*>(matrix), reinterpret_cast<uint8_t*>(norms), base);
}

void Finalize(const float* norms, const int* info, int* status, float root, uint32_t tiles, void* stream)
{
    FinalizeKernel<<<1, nullptr, stream>>>(norms, info, status, root, tiles);
}
}  // namespace Ccgesv
