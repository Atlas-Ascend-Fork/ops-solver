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

#include <cstdint>

// Internal launch interface shared by the CCgesv host and device translation units.
namespace Ccgesv
{
constexpr int ITERATIONS = 50;
constexpr int THREADS = 256;
// Rows of the triangular solves held in local memory at a time. The solves do not bound n: their local memory
// holds one tile, and the results of earlier tiles are read back from the output.
constexpr int TILE_ROWS = 2048;
// LU factorization: columns per panel, and the size of the trailing-matrix tiles handled by one block.
constexpr int LU_PANEL = 32;
constexpr uint32_t LU_TILE_ROWS = 128;
constexpr uint32_t LU_TILE_COLUMNS = 64;
// Columns factored between two updates of the rows below the panel: every column needs the rows below the
// panel to be up to date before its pivot is chosen, so the slice is a single column.
constexpr int LU_SLICE = 1;
// Upper bound on the blocks of one rows-below-panel launch; each block loops over its share of the rows.
constexpr uint32_t LU_BLOCKS = 4096;
// Workspace tail in float slots: the row-norm partials of the three matrices (A, residual, solution), one slot
// per THREADS-row tile each, then the two-int status block padded to 16 floats (64 bytes).
constexpr uint32_t STATUS_FLOATS = 16;
// Index of a matrix in the row-norm partials; the block of each matrix holds `tiles` slots.
constexpr int NORM_A = 0;
constexpr int NORM_R = 1;
constexpr int NORM_X = 2;
// Device status block read back by the host after every refinement iteration.
constexpr int STATUS_FLAG = 0;  // 1 converged, 0 continue, -5 non-finite residual
constexpr int STATUS_INFO = 1;  // copy of dinfo
constexpr int CONVERGED = 1;
constexpr int CONTINUE = 0;
constexpr int NONFINITE = -5;

struct Matrix
{
    uint32_t rows;
    uint32_t columns;
    uint64_t ld;
};

// Scans A and B for NaN/Inf. A failure is reported through the info sentinel protocol.
void Validate(const float* a, const float* b, int* info, Matrix system, uint32_t rhs, uint64_t ldb, void* stream);

// y = L \ (P * b) for every RHS column; b has column stride rhsStride. Skipped when info != 0.
void LowerSolve(const float* lu, uint64_t lda, const int* pivots, const float* b, uint64_t rhsStride, float* y,
                const int* info, uint32_t n, uint32_t rhs, void* stream);

// x = U \ y. Skipped when info != 0. A diagonal entry of U that is exactly zero stops the kernel; the rows of
// that tile and of the earlier tiles are then left untouched.
void UpperSolve(const float* lu, uint64_t lda, const float* y, float* x, uint64_t ldx, int* info, uint32_t n,
                uint32_t rhs, void* stream);

// Writes value to the first entry of info.
void SetInfo(int* info, int value, void* stream);

// Blocked LU factorization with partial pivoting of the column-major n-by-n matrix lu. pivots receives the
// 1-based pivot rows; info the 1-based index of the first exactly zero pivot.
void LuFactorize(float* lu, uint64_t lda, int* pivots, int* info, uint32_t n, void* stream);

// target = source, both column-major with their own leading dimensions.
void CopyMatrix(const float* source, float* target, uint32_t rows, uint32_t columns, uint64_t sourceStride,
                uint64_t targetStride, void* stream);

// x += d, both column-major with their own leading dimensions.
void Accumulate(float* x, uint64_t ldx, const float* d, uint32_t n, uint32_t rhs, void* stream);

// r = b - A * x with error-compensated products and sums.
void Residual(const float* a, uint64_t lda, const float* x, uint64_t ldx, const float* b, uint64_t ldb, float* r,
              uint32_t n, uint32_t rhs, void* stream);

// norms[base + tile] = max row sum over the rows owned by the tile; base is NORM_A, NORM_R or NORM_X times
// the tile count of the call.
void RowNorms(const float* matrix, uint64_t ld, uint32_t rows, uint32_t columns, float* norms, uint32_t base,
              void* stream);

// Combines the partial norms, decides convergence and snapshots info into the status block.
// root is sqrt(n), precomputed on the host; tiles is the number of partials written by RowNorms.
void Finalize(const float* norms, const int* info, int* status, float root, uint32_t tiles, void* stream);

// Updates the trailing matrix with the panel [begin, end): a[r][c] -= sum_k a[r][k] * a[k][c] for r, c >= end.
// At most one block per vector core; each block loops over its tiles. Defined in ccgesv_update_kernel.cpp.
void LaunchLuUpdateKernel(uint32_t blocks, void* stream, float* lu, uint64_t lda, uint32_t n, uint32_t begin,
                          uint32_t end);
}  // namespace Ccgesv
