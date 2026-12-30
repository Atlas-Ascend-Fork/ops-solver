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
#include "gesvda_workspace.h"
#include "../../sgesvdj/arch35/gesvdj_device.h"
#include "../../sgesvdj/arch35/gesvdj_parallel.h"
namespace GesvdaDevice
{
using namespace GesvdjDevice;
template <bool C, class Storage>
__aicore__ inline bool IsOrthogonal(Storage b, Storage norms, int m, int n, float tolerance)
{
    for (int p = 0; p < n; ++p)
    {
        if (norms[p] == 0) continue;
        for (int q = p + 1; q < n; ++q)
        {
            if (norms[q] == 0) continue;
            if (Magnitude(NormalizedDot<C>(b, m, p, q, norms[p], norms[q])) > tolerance) return false;
        }
    }
    return true;
}

// GESVDA reports a separate reconstruction residual. For convergence we
// only need a single violating pair, not the total off-diagonal norm.
template <bool C, class Storage>
__aicore__ inline bool Converge(Storage b, Storage right, Storage norms, int m, int n, int& remaining)
{
    constexpr float tolerance = 1.0e-6f;
    while (true)
    {
        bool finite = true;
        for (int j = 0; j < n; ++j)
        {
            norms[j] = ColumnNorm<C>(b, m, j);
            finite = finite && norms[j] <= FLT_MAX;
        }
        if (!finite) return false;
        if (IsOrthogonal<C>(b, norms, m, n, tolerance)) return true;
        if (remaining == 0) return false;
        --remaining;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) RotatePair<C>(b, right, m, n, p, q, true);
    }
}

template <bool C, class Storage>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void ResidualVf(const __gm__ float* a, Storage b, Storage right,
                                                                __ubuf__ float* partial, float scale, int m, int n,
                                                                int ld, int rank)
{
    namespace P = GesvdjParallel;
    float sum = 0;
    for (int64_t pos = threadIdx.x; pos < int64_t(m) * n; pos += P::Threads)
    {
        int i = pos % m, j = pos / m;
        P::Z x = {};
        for (int k = 0; k < rank; ++k)
        {
            auto v = P::Conj(P::Read<C>(right, int64_t(k) * n + j));
            x = P::Add(x, P::Mul(P::Read<C>(b, int64_t(k) * m + i), v));
        }
        if (rank == n) x = P::Add(x, P::Scale(P::Read<C>(a, int64_t(j) * ld + i), -1));
        x = P::Div(x, scale);
        sum += x.r * x.r + x.i * x.i;
    }
    sum = P::Reduce<false>(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
}

template <bool C, class Storage>
__aicore__ inline float ReconstructionSum(const __gm__ float* a, Storage b, Storage right, float scale, int m, int n,
                                          int ld, int rank)
{
    float sum = 0;
    for (int j = 0; j < n; ++j)
    {
        int i = 0;
        // One right-factor load feeds four consecutive reconstruction rows.
        for (; i <= m - 4; i += 4)
        {
            Value x[4] = {};
            for (int k = 0; k < rank; ++k)
            {
                const Value v = Conjugate(Load<C>(right, int64_t(k) * n + j));
#pragma unroll
                for (int t = 0; t < 4; ++t) x[t] = Add(x[t], Multiply(Load<C>(b, int64_t(k) * m + i + t), v));
            }
#pragma unroll
            for (int t = 0; t < 4; ++t)
            {
                if (rank == n) x[t] = Add(x[t], Scale(Load<C>(a, int64_t(j) * ld + i + t), -1));
                const Value y = Divide(x[t], scale);
                sum += y.real * y.real + y.imag * y.imag;
            }
        }
        for (; i < m; ++i)
        {
            Value x = MakeValue(0);
            for (int k = 0; k < rank; ++k)
                x = Add(x, Multiply(Load<C>(b, int64_t(k) * m + i), Conjugate(Load<C>(right, int64_t(k) * n + j))));
            if (rank == n) x = Add(x, Scale(Load<C>(a, int64_t(j) * ld + i), -1));
            x = Divide(x, scale);
            sum += x.real * x.real + x.imag * x.imag;
        }
    }
    return sum;
}

// Work columns contain U*S. Normalize before accumulating the norm to
// avoid squaring the input scale. Truncated mode reports the norm defect.
template <bool C, bool Parallel, class Storage>
__aicore__ inline float Residual(const __gm__ float* a, Storage b, Storage right, Storage s, int m, int n, int ld,
                                 int rank)
{
    float scale = s[0];
    if (rank == n)
        for (int j = 1; j < n; ++j) scale = scale > s[j] ? scale : s[j];
    if (scale == 0) return 0;
    float sum = 0, reference = 0;
    for (int j = 0; rank < n && j < rank; ++j)
    {
        float ratio = s[j] / scale;
        reference += ratio * ratio;
    }
    if constexpr (Parallel)
    {
        __ubuf__ float partial[GesvdjParallel::Warps];
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        asc_vf_call<ResidualVf<C, Storage>>(dim3{GesvdjParallel::Threads, 1, 1}, a, b, right, partial, scale, m, n, ld,
                                            rank);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (int j = 0; j < GesvdjParallel::Warps; ++j) sum += partial[j];
    }
    else
    {
        sum = ReconstructionSum<C>(a, b, right, scale, m, n, ld, rank);
    }
    return scale * (rank == n ? sqrt(sum) : Abs(sqrt(sum) - sqrt(reference)));
}

template <bool C, class Storage>
__aicore__ inline void NormalizeColumns(Storage work, Storage right, Storage norms, int m, int n)
{
    // Repeated rounded rotations scale both A*V and V. Correct the
    // paired columns together before comparing singular values.
    for (int j = 0; j < n; ++j)
    {
        float length = ColumnNorm<C>(right, n, j);
        if (!(length > 0.0f)) continue;
        for (int i = 0; i < n; ++i)
        {
            int64_t index = int64_t(j) * n + i;
            Store<C>(right, index, Divide(Load<C>(right, index), length));
        }
        for (int i = 0; i < m; ++i)
        {
            int64_t index = int64_t(j) * m + i;
            Store<C>(work, index, Divide(Load<C>(work, index), length));
        }
        norms[j] = ColumnNorm<C>(work, m, j);
    }
}

// Make scalar writes to GM visible to the next SIMT phase.
__aicore__ inline void FlushWorkspace(__gm__ float* work)
{
    AscendC::GlobalTensor<float> buffer;
    buffer.SetGlobalBuffer(work);
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(buffer);
}

template <bool C, bool Local, class Storage>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void PolishVf(const __gm__ float* input, Storage work, Storage right,
                                                              __ubuf__ float* seed, int m, int n, int lda)
{
    namespace P = GesvdjParallel;
    P::Columns<C, Storage> data{work, m}, basis{right, n};
    // Overwrite the entire GM basis, just as in the initial Jacobi launch.
    if constexpr (!Local)
    {
        for (int k = threadIdx.x; k < n * n; k += P::Threads) P::Write<C>(right, k, P::Read<C>(seed, k));
        asc_syncthreads();
    }
    for (int64_t pos = threadIdx.x; pos < int64_t(m) * n; pos += P::Threads)
    {
        int i = pos % m, j = pos / m;
        P::Z x = {};
        for (int k = 0; k < n; ++k) x = P::Add(x, P::Mul(P::Read<C>(input, int64_t(k) * lda + i), basis.Get(j, k)));
        data.Set(j, i, x);
    }
    asc_syncthreads();
    data.Sweep(basis, true);
}

template <bool C, class Storage>
__aicore__ inline void Orthonormalize(Storage right, int n)
{
    for (int j = 0; j < n; ++j)
    {
        for (int k = 0; k < j; ++k)
        {
            Value dot = MakeValue(0);
            for (int i = 0; i < n; ++i)
                dot = Add(dot,
                          Multiply(Conjugate(Load<C>(right, int64_t(k) * n + i)), Load<C>(right, int64_t(j) * n + i)));
            for (int i = 0; i < n; ++i)
            {
                int64_t pos = int64_t(j) * n + i;
                Store<C>(right, pos,
                         Add(Load<C>(right, pos), Scale(Multiply(Load<C>(right, int64_t(k) * n + i), dot), -1)));
            }
        }
        float norm = ColumnNorm<C>(right, n, j);
        for (int i = 0; i < n; ++i)
        {
            int64_t pos = int64_t(j) * n + i;
            Store<C>(right, pos, Divide(Load<C>(right, pos), norm));
        }
    }
}

// A small spectral gap at the truncation boundary amplifies the drift of
// the rotated columns. Re-form A*V from the original input before polishing
// the basis. Only use this for tall, truncated problems with clustered values.
template <bool C, bool Local, class Storage>
__aicore__ inline void Refresh(const __gm__ float* input, Storage work, Storage right, __ubuf__ float* seed, int m,
                               int n, int lda)
{
    Orthonormalize<C>(right, n);
    // Reuse the local matrix buffer on the GM path. Staging a complex
    // 96-column basis uses 72 KiB of the same 128 KiB allocation.
    constexpr int maxSeedCols = 96;
    if (Local || (n <= maxSeedCols && m <= 0x3fffffff))
    {
        if constexpr (!Local)
        {
            for (int i = 0; i < n * n * Width<C>(); ++i) seed[i] = right[i];
            FlushWorkspace(work);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        asc_vf_call<PolishVf<C, Local, Storage>>(dim3{GesvdjParallel::Threads, 1, 1}, input, work, right, seed, m, n,
                                                 lda);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }
    else
    {
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < m; ++i)
            {
                Value x = MakeValue(0);
                for (int k = 0; k < n; ++k)
                    x = Add(x, Multiply(Load<C>(input, int64_t(k) * lda + i), Load<C>(right, int64_t(j) * n + k)));
                Store<C>(work, int64_t(j) * m + i, x);
            }
        }
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) RotatePair<C>(work, right, m, n, p, q, true);
    }
}

// Normalize each column pair in one warp, keeping the right basis and
// the corresponding column of A*V at the same scale.
template <bool C, class Storage>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void NormalizeVf(Storage work, Storage right, Storage norms, int m,
                                                                 int n)
{
    namespace P = GesvdjParallel;
    P::Columns<C, Storage> data{work, m}, basis{right, n};
    int lane = threadIdx.x % 32;
    for (int j = threadIdx.x / 32; j < n; j += P::Warps)
    {
        float scale = basis.Norm(j);
        if (scale > 0)
        {
            for (int i = lane; i < n; i += 32) basis.Set(j, i, P::Div(basis.Get(j, i), scale));
            for (int i = lane; i < m; i += 32) data.Set(j, i, P::Div(data.Get(j, i), scale));
        }
        float norm = data.Norm(j);
        if (lane == 0) norms[j] = norm;
    }
}

__aicore__ inline bool UseParallel(int m, int n)
{
    return n >= 8 && n <= GesvdjParallel::MaxColumns && m <= 0x3fffffff;
}

template <bool C, class Storage>
__aicore__ inline bool Iterate(const __gm__ float* input, Storage work, Storage right, Storage norms, int m, int n,
                               int lda, int& remaining)
{
    if (!UseParallel(m, n))
    {
        CopyInput<C>(input, work, m, n, lda, false);
        InitializeRight<C>(right, n);
        return Converge<C>(work, right, norms, m, n, remaining);
    }
    __ubuf__ float scratch[GesvdjParallel::ScratchFloats];
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    asc_vf_call<GesvdjParallel::Jacobi<C, Storage>>(dim3{GesvdjParallel::Threads, 1, 1}, input, work, right, scratch, m,
                                                    n, lda, false, true, 1.0e-6f, remaining, true, false);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<NormalizeVf<C, Storage>>(dim3{GesvdjParallel::Threads, 1, 1}, work, right, norms, m, n);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    remaining -= reinterpret_cast<__ubuf__ int*>(scratch + n + 2 * GesvdjParallel::Warps)[0];
    return scratch[n] >= 0 && scratch[n] <= 1.0e-6f;
}

template <class Storage>
__aicore__ inline float MaximumTail(Storage norms, int rank, int n)
{
    float maximum = norms[rank];
    for (int j = rank + 1; j < n; ++j) maximum = Maximum(maximum, norms[j]);
    return maximum;
}

template <bool C, bool Local, class Storage>
__aicore__ inline int Factorize(const __gm__ float* input, Storage work, Storage right, Storage norms, int m, int n,
                                int lda, int rank, bool residual, float& error, __ubuf__ float* seed)
{
    int remaining = 100;
    bool ok = Iterate<C>(input, work, right, norms, m, n, lda, remaining);
    if (!UseParallel(m, n)) NormalizeColumns<C>(work, right, norms, m, n);
    // Full reconstruction is invariant to jointly permuting the columns.
    // Read the SIMT results before scalar sorting modifies GM.
    const bool earlyResidual = rank == n && UseParallel(m, n);
    if (residual && earlyResidual) error = Residual<C, true>(input, work, right, norms, m, n, lda, rank);
    SortColumns<C>(work, right, norms, m, n, true, rank);
    // Refine once for long columns with less than a 1% gap at the cut.
    // The polishing sweep counts toward the original 100-sweep limit.
    if (ok && remaining > 0 && rank < n && m >= 512 && MaximumTail(norms, rank, n) > 0.99f * norms[rank - 1])
    {
        SortColumns<C>(work, right, norms, m, n, true, n, rank);
        Refresh<C, Local>(input, work, right, seed, m, n, lda);
        --remaining;
        ok = Converge<C>(work, right, norms, m, n, remaining);
        NormalizeColumns<C>(work, right, norms, m, n);
        SortColumns<C>(work, right, norms, m, n, true, rank);
    }
    if (residual && !earlyResidual) error = Residual<C, Local>(input, work, right, norms, m, n, lda, rank);
    return ok ? 0 : n + 1;
}

// Adjacent batches can share a cache line. Publish only the live elements
// with SIMT stores, including the packed info and residual arrays.
template <class Storage>
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void Publish(Storage b, Storage right, Storage norms, __gm__ float* s,
                                                             __gm__ float* u, __gm__ float* v, __gm__ int32_t* info,
                                                             __gm__ float* error, int64_t rows, int64_t cols, int rank,
                                                             int64_t ldu, int64_t ldv, int status, float residual)
{
    int lane = threadIdx.x;
    if (lane == 0)
    {
        *info = status;
        if (error) *error = residual;
    }
    for (int i = lane; i < rank; i += 128) s[i] = norms[i];
    if (!u) return;
    for (int64_t i = lane; i < rows * rank; i += 128) u[(i / rows) * ldu + i % rows] = b[i];
    for (int64_t i = lane; i < cols * rank; i += 128) v[(i / cols) * ldv + i % cols] = right[i];
}

// The scalar sort can leave GM values newer than the SIMT read cache.
// Stage the live output through UB before publishing to shared output lines.
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void PublishTile(__ubuf__ float* tile, __gm__ float* output, int count,
                                                                 int64_t offset, int64_t rows, int64_t ld)
{
    for (int i = threadIdx.x; i < count; i += 128)
    {
        int64_t pos = offset + i;
        output[(pos / rows) * ld + pos % rows] = tile[i];
    }
}

__aicore__ inline void PublishMatrix(__gm__ float* source, __gm__ float* output, __ubuf__ float* tile, int64_t rows,
                                     int64_t ld, int cols)
{
    int64_t size = rows * cols;
    for (int64_t offset = 0; offset < size; offset += GesvdaLayout::localFloats)
    {
        int count = size - offset < GesvdaLayout::localFloats ? int(size - offset) : GesvdaLayout::localFloats;
        for (int i = 0; i < count; ++i) tile[i] = source[offset + i];
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        asc_vf_call<PublishTile>(dim3{128, 1, 1}, tile, output, count, offset, rows, ld);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }
}

template <bool C, bool Local, class Storage>
__aicore__ inline void SolveBatches(__gm__ float* a, __gm__ float* s, __gm__ float* u, __gm__ float* v, Storage work,
                                    __gm__ float* errors, __gm__ int32_t* info, int m, int n, int rank, int lda,
                                    int ldu, int ldv, int64_t sa, int64_t ss, int64_t su, int64_t sv, int batches,
                                    bool vectors, bool residual, __ubuf__ float* local)
{
    const int width = Width<C>();
    auto* right = work + int64_t(m) * n * width;
    auto* norms = right + int64_t(n) * n * width;
    // Track the right basis even in values-only mode to remove rotation scale drift.
    for (int64_t batch = AscendC::GetBlockIdx(); batch < batches; batch += AscendC::GetBlockNum())
    {
        auto* input = a + batch * sa * width;
        float error = 0;
        int status = Factorize<C, Local>(input, work, right, norms, m, n, lda, rank, residual, error, local);
        if (vectors) WriteLeft<C>(work, norms, work, m, m, n, rank);
        if constexpr (!Local)
        {
            if (vectors)
            {
                PublishMatrix(work, u + batch * su * width, local, int64_t(m) * width, int64_t(ldu) * width, rank);
                PublishMatrix(right, v + batch * sv * width, local, int64_t(n) * width, int64_t(ldv) * width, rank);
            }
            PublishMatrix(norms, s + batch * ss, local, rank, rank, 1);
            if (batch + AscendC::GetBlockNum() < batches) FlushWorkspace(work);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        asc_vf_call<Publish<Storage>>(dim3{128, 1, 1}, work, right, norms, s + batch * ss,
                                      Local && vectors ? u + batch * su * width : nullptr,
                                      Local && vectors ? v + batch * sv * width : nullptr, info + batch,
                                      residual ? errors + batch : nullptr, int64_t(m) * width, int64_t(n) * width,
                                      Local ? rank : 0, int64_t(ldu) * width, int64_t(ldv) * width, status, error);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }
}

template <bool C>
__aicore__ inline void Solve(__gm__ float* a, __gm__ float* s, __gm__ float* u, __gm__ float* v, __gm__ float* work,
                             __gm__ int32_t* info, int m, int n, int rank, int lda, int ldu, int ldv, int64_t sa,
                             int64_t ss, int64_t su, int64_t sv, int batches, bool vectors, bool residual,
                             int64_t stride, int64_t errorOffset)
{
    auto* errors = work + errorOffset;
    work += AscendC::GetBlockIdx() * stride;
    __ubuf__ float local[GesvdaLayout::localFloats];
    if ((int64_t(m) + n) * n * Width<C>() + n <= GesvdaLayout::localFloats)
    {
        SolveBatches<C, true>(a, s, u, v, local, errors, info, m, n, rank, lda, ldu, ldv, sa, ss, su, sv, batches,
                              vectors, residual, local);
    }
    else
    {
        SolveBatches<C, false>(a, s, u, v, work, errors, info, m, n, rank, lda, ldu, ldv, sa, ss, su, sv, batches,
                               vectors, residual, local);
    }
}

}  // namespace GesvdaDevice
