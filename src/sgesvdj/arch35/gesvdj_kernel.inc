/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Included by each arch35 kernel translation unit after defining GESVDJ_KERNEL, GESVDJ_LAUNCHER and GESVDJ_COMPLEX.
#include "gesvdj_device.h"

namespace GesvdjDevice
{
__aicore__ inline __gm__ float* BatchData(GM_ADDR address, int64_t batchIndex, int64_t stride)
{
    auto* base = reinterpret_cast<__gm__ float*>(address);
    return stride == 0 ? base : base + batchIndex * stride;
}

template <bool C, class Storage>
__aicore__ inline Convergence Factor(const __gm__ float* a, Storage b, Storage right, Storage norms, int m, int n,
                                     int lda, bool vectors, float tolerance, int limit, int& sweeps)
{
    int rows = m > n ? m : n, cols = m < n ? m : n;
    // Avoid a 512-thread launch on tiny panels. Fall back when norms
    // exceed UB scratch or 32-bit lane indices could wrap.
    if (cols < 8 || cols > GesvdjParallel::MaxColumns || rows > 0x3fffffff)
    {
        CopyInput<C>(a, b, m, n, lda, m < n);
        if (vectors) InitializeRight<C>(right, cols);
        return SweepColumns<C>(b, right, norms, rows, cols, vectors, tolerance, limit, sweeps);
    }
    __ubuf__ float scratch[GesvdjParallel::ScratchFloats];
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    asc_vf_call<GesvdjParallel::Jacobi<C, Storage>>(dim3{GesvdjParallel::Threads, 1, 1}, a, b, right, scratch, rows,
                                                    cols, lda, m < n, vectors, tolerance, limit);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (int j = 0; j < cols; ++j) norms[j] = scratch[j];
    sweeps = reinterpret_cast<__ubuf__ int*>(scratch + cols + 2 * GesvdjParallel::Warps)[0];
    return {scratch[cols], scratch[cols + GesvdjParallel::Warps]};
}

template <bool complex>
__aicore__ inline void RunOne(GM_ADDR aAddress, GM_ADDR sAddress, GM_ADDR uAddress, GM_ADDR vAddress,
                              GM_ADDR workAddress, GM_ADDR infoAddress, int m, int n, int lda, int ldu, int ldv,
                              int uCols, int vCols, int maxSweeps, float tolerance, int sort, bool vectors,
                              bool batched, int64_t rightOffset, int64_t controlOffset, int64_t workPerMatrix,
                              int batchIndex)
{
    const int rows = m > n ? m : n;
    const int cols = m < n ? m : n;
    const bool swapped = m < n;
    const int width = Width<complex>();
    const auto* a = BatchData(aAddress, batchIndex, cols > 0 ? static_cast<int64_t>(lda) * n * width : 0);
    auto* s = BatchData(sAddress, batchIndex, cols);
    auto* u = BatchData(uAddress, batchIndex, vectors ? static_cast<int64_t>(ldu) * uCols * width : 0);
    auto* v = BatchData(vAddress, batchIndex, vectors ? static_cast<int64_t>(ldv) * vCols * width : 0);
    auto* b = BatchData(workAddress, batchIndex, workPerMatrix * width);
    auto* right = b + rightOffset * width;
    __gm__ int32_t* info = reinterpret_cast<__gm__ int32_t*>(infoAddress);

    int executedSweeps = 0;
    const Convergence state = Factor<complex>(a, b, right, s, m, n, lda, vectors, tolerance, maxSweeps, executedSweeps);
    info[batchIndex] = (state.correlation >= 0.0f && state.correlation <= tolerance) ? 0 : cols + 1;

    if (sort != 0)
    {
        SortColumns<complex>(b, right, s, rows, cols, vectors);
    }
    if (vectors)
    {
        __gm__ float* rightOutput = swapped ? u : v;
        __gm__ float* leftOutput = swapped ? v : u;
        WriteRight<complex>(right, rightOutput, swapped ? ldu : ldv, cols);
        WriteLeft<complex>(b, s, leftOutput, swapped ? ldv : ldu, rows, cols, swapped ? vCols : uCols);
    }
    if (!batched)
    {
        __gm__ float* control = reinterpret_cast<__gm__ float*>(workAddress) + controlOffset * width;
        control[0] = state.residual;
        reinterpret_cast<__gm__ int32_t*>(control + 1)[0] = executedSweeps;
    }
}

// Batched dimensions are at most 32. Each block keeps one full factorization
// in private UB. SIMT stores publish only live elements, even when adjacent
// matrices share a cache line in S, info or a padded output.
constexpr int kMatrixFloats = 2 * 32 * 32;

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void PublishBatch(__ubuf__ float* left, __ubuf__ float* right,
                                                                  __ubuf__ float* norms, __gm__ float* u,
                                                                  __gm__ float* v, __gm__ float* s,
                                                                  __gm__ int32_t* info, int rows, int cols, int width,
                                                                  int64_t ldu, int64_t ldv, int status)
{
    int lane = threadIdx.x;
    if (lane == 0) *info = status;
    if (lane < cols) s[lane] = norms[lane];
    if (!u) return;
    for (int i = lane; i < rows * rows * width; i += 128) u[(i / (rows * width)) * ldu + i % (rows * width)] = left[i];
    for (int i = lane; i < cols * cols * width; i += 128) v[(i / (cols * width)) * ldv + i % (cols * width)] = right[i];
}

template <bool complex>
__aicore__ inline void RunBatch(GM_ADDR aAddress, GM_ADDR sAddress, GM_ADDR uAddress, GM_ADDR vAddress,
                                GM_ADDR infoAddress, int m, int n, int lda, int ldu, int ldv, int maxSweeps,
                                float tolerance, int sort, bool vectors, int batch)
{
    const bool swapped = m < n;
    const int rows = swapped ? n : m, cols = swapped ? m : n;
    const int width = Width<complex>();
    __ubuf__ float local[2 * kMatrixFloats + 32];
    auto* b = local;
    auto* right = b + kMatrixFloats;
    auto* norms = right + kMatrixFloats;
    for (int64_t k = AscendC::GetBlockIdx(); k < batch; k += AscendC::GetBlockNum())
    {
        const auto* a = BatchData(aAddress, k, int64_t(lda) * n * width);
        auto* u = vectors ? BatchData(uAddress, k, int64_t(ldu) * m * width) : nullptr;
        auto* v = vectors ? BatchData(vAddress, k, int64_t(ldv) * n * width) : nullptr;
        int sweeps = 0;
        auto state = Factor<complex>(a, b, right, norms, m, n, lda, vectors, tolerance, maxSweeps, sweeps);
        int status = state.correlation >= 0 && state.correlation <= tolerance ? 0 : cols + 1;
        if (sort) SortColumns<complex>(b, right, norms, rows, cols, vectors);
        if (vectors) WriteLeft<complex>(b, norms, b, rows, rows, cols, rows);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        asc_vf_call<PublishBatch>(dim3{128, 1, 1}, b, right, norms, swapped ? v : u, swapped ? u : v,
                                  BatchData(sAddress, k, cols), reinterpret_cast<__gm__ int32_t*>(infoAddress) + k,
                                  rows, cols, width, int64_t(swapped ? ldv : ldu) * width,
                                  int64_t(swapped ? ldu : ldv) * width, status);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }
}

template <bool complex>
__aicore__ inline void Run(GM_ADDR aAddress, GM_ADDR sAddress, GM_ADDR uAddress, GM_ADDR vAddress, GM_ADDR workAddress,
                           GM_ADDR infoAddress, int m, int n, int lda, int ldu, int ldv, int uCols, int vCols,
                           int maxSweeps, float tolerance, int sort, bool vectors, bool batched, int batch,
                           int64_t rightOffset, int64_t controlOffset, int64_t workPerMatrix)
{
    if (batched && m > 0 && n > 0)
    {
        RunBatch<complex>(aAddress, sAddress, uAddress, vAddress, infoAddress, m, n, lda, ldu, ldv, maxSweeps,
                          tolerance, sort, vectors, batch);
        return;
    }
    for (int batchIndex = 0; batchIndex < batch; ++batchIndex)
    {
        RunOne<complex>(aAddress, sAddress, uAddress, vAddress, workAddress, infoAddress, m, n, lda, ldu, ldv, uCols,
                        vCols, maxSweeps, tolerance, sort, vectors, batched, rightOffset, controlOffset, workPerMatrix,
                        batchIndex);
    }
}
}  // namespace GesvdjDevice

#define GESVDJ_KERNEL_ARGS                                                                                        \
    GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work, GM_ADDR info, int32_t m, int32_t n, int32_t lda,    \
        int32_t ldu, int32_t ldv, int32_t uCols, int32_t vCols, int32_t maxSweeps, float tolerance, int32_t sort, \
        bool vectors, bool batched, int32_t batch, int64_t rightOffset, int64_t controlOffset, int64_t workPerMatrix
#define GESVDJ_KERNEL_VALUES                                                                                        \
    a, s, u, v, work, info, m, n, lda, ldu, ldv, uCols, vCols, maxSweeps, tolerance, sort, vectors, batched, batch, \
        rightOffset, controlOffset, workPerMatrix
#define GESVDJ_LAUNCHER_ARGS                                                                                     \
    void *stream, GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work, GM_ADDR info, int32_t m, int32_t n,  \
        int32_t lda, int32_t ldu, int32_t ldv, int32_t uCols, int32_t vCols, int32_t maxSweeps, float tolerance, \
        int32_t sort, bool vectors, bool batched, int32_t batch, int64_t rightOffset, int64_t controlOffset,     \
        int64_t workPerMatrix

extern "C" __global__ __aicore__ __vector__ void GESVDJ_KERNEL(GESVDJ_KERNEL_ARGS)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GesvdjDevice::Run<GESVDJ_COMPLEX>(GESVDJ_KERNEL_VALUES);
}

void GESVDJ_LAUNCHER(GESVDJ_LAUNCHER_ARGS)
{
    int blocks = 1;
    if (batched && m > 0 && n > 0)
    {
        blocks = batch < GesvdjParallel::MaxBlocks ? batch : GesvdjParallel::MaxBlocks;
    }
    GESVDJ_KERNEL<<<blocks, nullptr, stream>>>(GESVDJ_KERNEL_VALUES);
}

#undef GESVDJ_LAUNCHER_ARGS
#undef GESVDJ_KERNEL_VALUES
#undef GESVDJ_KERNEL_ARGS
#undef GESVDJ_LAUNCHER
#undef GESVDJ_KERNEL
#undef GESVDJ_COMPLEX
