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
#include "simt_api/math_functions.h"
#define OPS_SOLVER_BK_SIMT
#include "../kernel/xsytrs_launch.h"

#include "../../utils/bunch_kaufman/solve.hpp"

namespace Xsytrs
{
namespace
{
constexpr int INVALID_PIVOT = -7;

// A lane owns each RHS column throughout both triangular solves.
template <bool Complex>
__simt_vf__ __aicore__ LAUNCH_BOUND(LANES) void SolveVf(__gm__ const float* a, __gm__ const int64_t* pivots,
                                                        __gm__ float* b, __gm__ int* info, int64_t n, int64_t nrhs,
                                                        int64_t lda, int64_t ldb, bool upper)
{
    const int64_t start = blockIdx.x + static_cast<int64_t>(threadIdx.x) * gridDim.x;
    for (int64_t j = start; j < nrhs; j += static_cast<int64_t>(gridDim.x) * LANES)
    {
        const BunchKaufman::Column<float, Complex, false, __gm__ const float*, __gm__ float*, __gm__ const int64_t*>
            column{{a, n, lda, upper}, b + (Complex ? 2 : 1) * j * ldb, pivots};
        const bool valid = column.Solve();
        if (j == 0)
        {
            *info = valid ? 0 : INVALID_PIVOT;
        }
    }
}

// A column uses physical float offsets after the upper/lower mapping in Column.
// A pivot swap may have one endpoint outside the resident tile.
struct RhsElement
{
    __gm__ float* data;
    __ubuf__ float* tile;
    int64_t index;
    int64_t local;
    int length;

    __simt_callee__ inline operator float() const
    {
        if (local >= 0 && local < length)
        {
            return tile[local];
        }
        return data[index];
    }

    __simt_callee__ inline RhsElement& operator=(float value)
    {
        if (local >= 0 && local < length)
        {
            tile[local] = value;
        }
        else
        {
            data[index] = value;
        }
        return *this;
    }
};

template <bool Complex>
struct RhsTile
{
    __gm__ float* data;
    __ubuf__ float* tile;
    int64_t offset = 0;
    int length = 0;
    int begin = 0;
    int end = 0;

    __simt_callee__ inline RhsElement operator[](int64_t index) const
    {
        return {data, tile, index, index - offset, length};
    }

    __simt_callee__ inline void Flush(int lane) const
    {
        for (int i = lane; i < length; i += LANES)
        {
            data[offset + i] = tile[i];
        }
        asc_threadfence_block();
        asc_syncthreads();
    }

    // Align from the logical tail so that the most reused rows form a full tile.
    __simt_callee__ inline void Select(int row, int n, bool upper, int lane)
    {
        if (row >= begin && row < end)
        {
            return;
        }
        if (length != 0)
        {
            Flush(lane);
        }
        constexpr int width = Complex ? 2 : 1;
        end = n - ((n - 1 - row) / WARP_MAX_ROWS) * WARP_MAX_ROWS;
        begin = end > WARP_MAX_ROWS ? end - WARP_MAX_ROWS : 0;
        offset = static_cast<int64_t>(upper ? n - end : begin) * width;
        length = (end - begin) * width;
        for (int i = lane; i < length; i += LANES)
        {
            tile[i] = data[offset + i];
        }
        asc_syncthreads();
    }
};

template <bool Tiled>
__simt_callee__ inline void SyncRhs()
{
    if constexpr (Tiled)
    {
        asc_threadfence_block();
    }
    asc_syncthreads();
}

// A single warp owns the column. Keep pivot exchanges ordered, but distribute the row updates and dot products.
template <bool Complex>
__simt_callee__ inline Xsytrf::Value<float, Complex> Broadcast(Xsytrf::Value<float, Complex> value)
{
    value.re = asc_shfl(value.re, 0);
    if constexpr (Complex)
    {
        value.im = asc_shfl(value.im, 0);
    }
    return value;
}

template <class Column>
__simt_callee__ inline void ApplyPivot(const Column& col, int k, int last, int64_t p, typename Column::Scalar& x,
                                       typename Column::Scalar& y)
{
    col.Swap(last, p);
    x = col.Load(k);
    if (p < 0)
    {
        y = col.Load(last);
        col.SolveBlock(k, x, y);
    }
    else
    {
        col.Store(k, x.DivideBy(col.Diagonal(k)));
    }
}

template <bool Complex, bool Tiled = false, bool DeferDiagonal = false, class Column>
__simt_callee__ inline void Forward(Column& col, int lane, int n, int steps = -1)
{
    const int stop = steps < 0 ? n : steps;
    for (int k = 0; k < stop;)
    {
        if constexpr (Tiled)
        {
            col.b.Select(k, n, col.a.upper, lane);
        }
        const int64_t p = col.Pivot(k);
        const int last = p < 0 ? k + 1 : k;
        typename Column::Scalar x{}, y{};
        if (lane == 0)
        {
            if constexpr (DeferDiagonal)
            {
                col.Swap(last, p);
                x = col.Load(k);
                y = col.Load(last);
            }
            else
            {
                ApplyPivot(col, k, last, p, x, y);
            }
        }
        // The swapped row must be visible before any lane reads the tail.
        SyncRhs<Tiled>();
        x = Broadcast<Complex>(x);
        if (p < 0)
        {
            y = Broadcast<Complex>(y);
        }
        for (int i = last + 1 + lane; i < n; i += LANES)
        {
            auto z = col.Load(i) - col.a.Load(i, k) * x;
            if (p < 0)
            {
                z = z - col.a.Load(i, last) * y;
            }
            col.Store(i, z);
        }
        SyncRhs<Tiled>();
        k = last + 1;
    }
}

template <bool Complex, class Column>
__simt_callee__ inline typename Column::Scalar TailDot(const Column& col, int j, int first, int lane, int n)
{
    typename Column::Scalar sum{};
    for (int i = first + lane; i < n; i += LANES)
    {
        const auto term = col.Mirror(col.a.Load(i, j)) * col.Load(i);
        sum.re += term.re;
        if constexpr (Complex)
        {
            sum.im += term.im;
        }
    }
    // Include lanes with an empty tail in every shuffle. Only lane zero needs the complete sum.
    for (int step = LANES / 2; step > 0; step /= 2)
    {
        sum.re += asc_shfl_down(sum.re, step);
        if constexpr (Complex)
        {
            sum.im += asc_shfl_down(sum.im, step);
        }
    }
    return sum;
}

struct PanelDot
{
    PanelSum re;
    PanelSum im;

    template <bool Complex, class Column>
    __simt_callee__ inline void Accumulate(const Column& col, int j, int first, int n)
    {
        for (int i = first; i < n; ++i)
        {
            const auto factor = col.Mirror(col.a.Load(i, j));
            const auto x = col.Load(i);
            re.Add(factor.re, x.re);
            if constexpr (Complex)
            {
                re.Add(-factor.im, x.im);
                im.Add(factor.re, x.im);
                im.Add(factor.im, x.re);
            }
        }
    }
};

template <bool Complex, class Column>
__simt_callee__ inline void SubtractTail(const Column& col, int j, int first, int n, typename Column::Scalar dot)
{
    const auto original = col.Load(j);
    auto result = original - dot;
    // Equal-sign terms can overflow in a tree even when consecutive terms cancel in the original order.
    if (!isfinite(result.re) || !isfinite(result.im))
    {
        result = original;
        for (int i = first; i < n; ++i)
        {
            result = result - col.Mirror(col.a.Load(i, j)) * col.Load(i);
        }
    }
    if (!isfinite(result.re) || !isfinite(result.im))
    {
        PanelDot acc{};
        acc.Accumulate<Complex>(col, j, first, n);
        result = {acc.re.SubtractFrom(original.re), acc.im.SubtractFrom(original.im)};
    }
    col.Store(j, result);
}

template <bool Complex, bool Tiled = false, bool Deferred = false, class Column>
__simt_callee__ inline void Backward(Column& col, int lane, int n, int steps = -1)
{
    const int stop = steps < 0 ? n : steps;
    for (int last = stop - 1; last >= 0;)
    {
        if constexpr (Tiled)
        {
            col.b.Select(last, n, col.a.upper, lane);
        }
        const int64_t p = col.Pivot(last);
        const int start = p < 0 ? last - 1 : last;
        for (int j = start; j <= last; ++j)
        {
            if constexpr (Deferred)
            {
                if (col.Recover(j, last + 1, n, lane))
                {
                    continue;
                }
            }
            const auto dot = TailDot<Complex>(col, j, last + 1, lane, n);
            if (lane == 0)
            {
                SubtractTail<Complex>(col, j, last + 1, n, dot);
            }
        }
        // The pivot target may still be in use by a lane reading the tail.
        SyncRhs<Tiled>();
        if (lane == 0)
        {
            col.Swap(last, p);
        }
        SyncRhs<Tiled>();
        last = start - 1;
    }
}

__simt_callee__ inline void LoadPivots(__gm__ const int64_t* pivots, __ubuf__ int* rows, int lane, int n)
{
    for (int i = lane; i < n; i += blockDim.x)
    {
        const int64_t p = pivots == nullptr ? i + 1 : pivots[i];
        // Check before narrowing so an out-of-range int64 cannot turn into a legal row.
        rows[i] = p < -n || p > n ? 0 : static_cast<int>(p);
    }
    asc_syncthreads();
}

// A warp owns one RHS at a time. All warps must reach the barriers even on a partial final tile.
template <bool Complex, class Column>
__simt_callee__ inline void SolveRhs(const Column& col, __gm__ float* dst, int lane, int count, bool active)
{
    constexpr int width = Complex ? 2 : 1;
    for (int i = lane; i < width * count; i += LANES)
    {
        col.b[i] = active ? dst[i] : 0.0f;
    }
    asc_syncthreads();
    Forward<Complex>(col, lane, count);
    Backward<Complex>(col, lane, count);
    if (active)
    {
        for (int i = lane; i < width * count; i += LANES)
        {
            dst[i] = col.b[i];
        }
    }
}

template <bool Complex, uint32_t Warps>
__simt_vf__ __aicore__ LAUNCH_BOUND((LANES * Warps)) void WarpVf(__gm__ const float* a, __gm__ const int64_t* pivots,
                                                                 __gm__ float* b, __gm__ int* info, int64_t n,
                                                                 int64_t nrhs, int64_t lda, int64_t ldb, bool upper)
{
    constexpr int width = Complex ? 2 : 1;
    constexpr int elements = Warps == 1 ? WARP_MAX_ROWS : RHS_TILE_ELEMENTS;
    __ubuf__ float rhs[width * elements];
    __ubuf__ int rows[WARP_MAX_ROWS];
    const int lane = threadIdx.x % LANES;
    const int warp = threadIdx.x / LANES;
    const int count = static_cast<int>(n);
    LoadPivots(pivots, rows, threadIdx.x, count);
    const BunchKaufman::Column<float, Complex, false, __gm__ const float*, __ubuf__ float*, __ubuf__ int*> col{
        {a, n, lda, upper}, rhs + warp * width * count, rows};
    const bool valid = pivots == nullptr || col.ValidPivots();
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        *info = valid ? 0 : INVALID_PIVOT;
    }
    if (!valid)
    {
        return;
    }
    const int64_t first = blockIdx.x;
    if constexpr (Warps == 1)
    {
        SolveRhs<Complex>(col, b + width * first * ldb, lane, count, true);
        return;
    }
    // Adjacent blocks handle adjacent columns. Later warps and rounds advance by whole grids.
    const int64_t blocks = gridDim.x;
    const int64_t stride = blocks * (blockDim.x / LANES);
    for (int64_t start = first; start < nrhs; start += stride)
    {
        const int64_t column = start + warp * blocks;
        const bool active = column < nrhs;
        SolveRhs<Complex>(col, active ? b + width * column * ldb : b, lane, count, active);
        asc_syncthreads();
    }
}

// A block owns a column until both substitutions and the final writeback finish.
template <bool Complex>
__simt_vf__ __aicore__ LAUNCH_BOUND(LANES) void TiledVf(__gm__ const float* a, __gm__ const int64_t* pivots,
                                                        __gm__ float* b, __gm__ int* info, int64_t n, int64_t nrhs,
                                                        int64_t lda, int64_t ldb, bool upper)
{
    constexpr int width = Complex ? 2 : 1;
    __ubuf__ float tile[width * WARP_MAX_ROWS];
    const int lane = threadIdx.x;
    // Host validation bounds n*n*sizeof(element) by PTRDIFF_MAX. Matrix strides remain 64-bit.
    const int count = static_cast<int>(n);
    using Column =
        BunchKaufman::Column<float, Complex, false, __gm__ const float*, RhsTile<Complex>, __gm__ const int64_t*>;
    Column col{{a, n, lda, upper}, {b, tile}, pivots};
    const bool valid = pivots == nullptr || col.ValidPivots();
    if (blockIdx.x == 0 && lane == 0)
    {
        *info = valid ? 0 : INVALID_PIVOT;
    }
    if (!valid)
    {
        return;
    }
    for (int64_t j = blockIdx.x; j < nrhs; j += gridDim.x)
    {
        col.b = {b + width * j * ldb, tile};
        Forward<Complex, true>(col, lane, count);
        Backward<Complex, true>(col, lane, count);
        col.b.Flush(lane);
    }
}

__global__ __aicore__ void XsytrsTiledKernel(__gm__ const float* a, __gm__ const int64_t* pivots, __gm__ float* b,
                                             __gm__ int* info, int64_t n, int64_t nrhs, int64_t lda, int64_t ldb,
                                             bool upper, bool complexData)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (complexData)
    {
        asc_vf_call<TiledVf<true>>(dim3{LANES, 1, 1}, a, pivots, b, info, n, nrhs, lda, ldb, upper);
    }
    else
    {
        asc_vf_call<TiledVf<false>>(dim3{LANES, 1, 1}, a, pivots, b, info, n, nrhs, lda, ldb, upper);
    }
}

__global__ __aicore__ void XsytrsWarpKernel(__gm__ const float* a, __gm__ const int64_t* pivots, __gm__ float* b,
                                            __gm__ int* info, int64_t n, int64_t nrhs, int64_t lda, int64_t ldb,
                                            bool upper, bool complexData)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (complexData)
    {
        asc_vf_call<WarpVf<true, 1>>(dim3{LANES, 1, 1}, a, pivots, b, info, n, nrhs, lda, ldb, upper);
    }
    else
    {
        asc_vf_call<WarpVf<false, 1>>(dim3{LANES, 1, 1}, a, pivots, b, info, n, nrhs, lda, ldb, upper);
    }
}

__global__ __aicore__ void XsytrsGroupKernel(__gm__ const float* a, __gm__ const int64_t* pivots, __gm__ float* b,
                                             __gm__ int* info, int64_t n, int64_t nrhs, int64_t lda, int64_t ldb,
                                             bool upper, bool complexData, uint32_t threads)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (complexData)
    {
        asc_vf_call<WarpVf<true, MAX_WARPS>>(dim3{threads, 1, 1}, a, pivots, b, info, n, nrhs, lda, ldb, upper);
    }
    else
    {
        asc_vf_call<WarpVf<false, MAX_WARPS>>(dim3{threads, 1, 1}, a, pivots, b, info, n, nrhs, lda, ldb, upper);
    }
}

__global__ __aicore__ void XsytrsKernel(__gm__ const float* a, __gm__ const int64_t* pivots, __gm__ float* b,
                                        __gm__ int* info, int64_t n, int64_t nrhs, int64_t lda, int64_t ldb, bool upper,
                                        bool complexData)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (complexData)
    {
        asc_vf_call<SolveVf<true>>(dim3{LANES, 1, 1}, a, pivots, b, info, n, nrhs, lda, ldb, upper);
    }
    else
    {
        asc_vf_call<SolveVf<false>>(dim3{LANES, 1, 1}, a, pivots, b, info, n, nrhs, lda, ldb, upper);
    }
}

// The panel owns its diagonal rows and all rows it exchanges with. Their order is
// significant. Remaining rows do not participate in swaps and can be updated in parallel.
constexpr int PANEL_CAPACITY = SINGLE_PANEL + 1;
constexpr int PANEL_SLOTS = 2 * PANEL_CAPACITY;
enum class Phase : int
{
    Forward,
    Update,
    Diagonal,
    Check,
    Dot,
    Backward,
    Finish
};

#if __NPU_ARCH__ == 3510
template <bool Complex>
using DeviceColumn =
    BunchKaufman::Column<float, Complex, false, __gm__ const float*, __gm__ float*, __gm__ const int64_t*>;
#else
template <bool Complex>
using DeviceColumn = BunchKaufman::Column<float, Complex, false, const float*, float*, const int64_t*>;
#endif

struct PanelRows
{
    int begin;
    int width;
    __ubuf__ int* rows;
    __ubuf__ int* pivots;

    __simt_callee__ inline int Slot(int target, int& count) const
    {
        if (target < begin + width)
        {
            return target - begin;
        }
        for (int i = width; i < count; ++i)
        {
            if (rows[i] == target)
            {
                return i;
            }
        }
        rows[count] = target;
        ++count;
        return count - 1;
    }

    // The prefix is validated before any panel changes B. Assign a single slot to
    // repeated exchanges with the same row, preserving even adjacent equal pivot pairs.
    template <class Column>
    __simt_callee__ inline int Build(const Column& col) const
    {
        for (int i = threadIdx.x; i < width; i += blockDim.x)
        {
            rows[i] = begin + i;
            pivots[i] = static_cast<int>(col.Pivot(begin + i));
        }
        asc_syncthreads();
        if (threadIdx.x == 0)
        {
            int count = width;
            for (int i = 0; i < width; ++i)
            {
                const int p = pivots[i];
                const int slot = Slot(static_cast<int>(col.Target(p)), count);
                pivots[i] = p < 0 ? -(slot + 1) : slot + 1;
            }
            rows[PANEL_SLOTS] = count;
        }
        asc_syncthreads();
        return rows[PANEL_SLOTS];
    }

    __simt_callee__ inline bool External(int row, int count) const
    {
        for (int i = width; i < count; ++i)
        {
            if (row == rows[i])
            {
                return true;
            }
        }
        return false;
    }
};

// Each block owns complete dot products. Rows needed by a later reverse swap
// are handled by the ordered panel kernel, never counted twice.
template <bool Complex>
struct TailColumn
{
    using Scalar = Xsytrf::Value<float, Complex>;
    DeviceColumn<Complex> source;
    PanelRows panel;
    int count;
    decltype(source.a) a;

    __simt_callee__ inline Scalar Mirror(Scalar value) const { return source.Mirror(value); }
    __simt_callee__ inline Scalar Load(int i) const { return panel.External(i, count) ? Scalar{} : source.Load(i); }
};

template <bool Complex>
struct PackedFactor
{
    DeviceColumn<Complex> source;
    PanelRows panel;
    __simt_callee__ inline auto Load(int i, int j) const { return source.a.Load(panel.rows[i], panel.begin + j); }
};

// Keep the panel in UB. Local row numbers also name the extra rows participating in swaps.
template <bool Complex>
struct PackedColumn
{
    using Scalar = Xsytrf::Value<float, Complex>;
    PackedFactor<Complex> a;
    __ubuf__ float* cache;

    __simt_callee__ inline int Pivot(int i) const { return a.panel.pivots[i]; }
    __simt_callee__ inline Scalar Mirror(Scalar value) const { return a.source.Mirror(value); }
    __simt_callee__ inline Scalar Load(int i) const { return {cache[i], Complex ? cache[PANEL_SLOTS + i] : 0.0F}; }
    __simt_callee__ inline void Store(int i, Scalar value) const
    {
        cache[i] = value.re;
        if constexpr (Complex)
        {
            cache[PANEL_SLOTS + i] = value.im;
        }
    }

    // DotRows leaves an unsafe row untouched. Its tail excludes all swap
    // targets, so the same reduction identifies that row even after local swaps.
    __simt_callee__ inline bool Recover(int j, int first, int count, int lane) const
    {
        const auto panel = a.panel;
        const int row = panel.begin + j;
        const int end = panel.begin + panel.width;
        const TailColumn<Complex> tail{a.source, panel, count, a.source.a};
        const auto dot = TailDot<Complex>(tail, row, end, lane, tail.a.n);
        const int retry = DeferTail(dot.re, dot.im);
        if (asc_shfl(retry, 0) == 0)
        {
            return false;
        }
        if (lane == 0)
        {
            const auto x = Load(j);
            PanelDot acc{};
            acc.Accumulate<Complex>(*this, j, first, count);
            acc.Accumulate<Complex>(tail, row, end, tail.a.n);
            Store(j, {acc.re.SubtractFrom(x.re), acc.im.SubtractFrom(x.im)});
        }
        return true;
    }

    __simt_callee__ inline void Swap(int i, int p) const
    {
        const int other = (p < 0 ? -p : p) - 1;
        const Scalar old = Load(i);
        Store(i, Load(other));
        Store(other, old);
    }
};

template <bool Complex>
__simt_callee__ inline void SolvePanel(const DeviceColumn<Complex>& col, PanelRows panel, int count, Phase phase,
                                       bool retry)
{
    __ubuf__ float cache[2 * PANEL_SLOTS];
    PackedColumn<Complex> local{{col, panel}, cache};
    const int lane = threadIdx.x;
    for (int i = lane; i < count; i += LANES)
    {
        local.Store(i, col.Load(panel.rows[i]));
    }
    asc_syncthreads();
    if (phase == Phase::Forward)
    {
        Forward<Complex, false, true>(local, lane, count, panel.width);
    }
    else if (retry)
    {
        Backward<Complex, false, true>(local, lane, count, panel.width);
    }
    else
    {
        Backward<Complex>(local, lane, count, panel.width);
    }
    for (int i = lane; i < count; i += LANES)
    {
        col.Store(panel.rows[i], local.Load(i));
    }
}

template <bool Complex>
__simt_callee__ inline void UpdateRows(const DeviceColumn<Complex>& col, PanelRows panel, int count, PanelGroup group)
{
    __ubuf__ float cache[2 * PANEL_SLOTS];
    const PackedColumn<Complex> local{{col, panel}, cache};
    const int lane = threadIdx.x;
    if (lane < panel.width)
    {
        local.Store(lane, col.Load(panel.begin + lane));
    }
    asc_syncthreads();
    const int first = panel.begin + panel.width + group.rank * UPDATE_LANES;
    for (int i = first + lane; i < col.a.n; i += group.size * UPDATE_LANES)
    {
        if (!panel.External(i, count))
        {
            auto z = col.Load(i);
            for (int j = 0; j < panel.width; ++j)
            {
                z = z - col.a.Load(i, panel.begin + j) * local.Load(j);
            }
            col.Store(i, z);
        }
    }
}

template <bool Complex>
__simt_callee__ inline void DotRows(const DeviceColumn<Complex>& col, PanelRows panel, int count, PanelGroup group,
                                    __gm__ int* info)
{
    const TailColumn<Complex> tail{col, panel, count, col.a};
    const int end = panel.begin + panel.width;
    const int lane = threadIdx.x;
    for (int j = panel.begin + group.rank; j < end; j += group.size)
    {
        const auto sum = TailDot<Complex>(tail, j, end, lane, col.a.n);
        if (lane == 0)
        {
            if (DeferTail(sum.re, sum.im))
            {
                asc_atomic_or(info, DeferredBit(group.column));
            }
            else
            {
                col.Store(j, col.Load(j) - sum);
            }
        }
    }
}

// The entire forward pass consumes unscaled B. Apply D^-1 exactly once before
// starting the adjoint (Hermitian) or transpose (symmetric) substitution.
template <bool Complex>
__simt_callee__ inline void ScaleRows(const DeviceColumn<Complex>& col, PanelGroup group)
{
    // A lane walks one short run of pivots. Check pair alignment only at its start.
    const int step = 8;
    const int start = (group.rank * LANES + threadIdx.x) * step;
    for (int i = start; i < col.a.n; i += group.size * LANES * step)
    {
        const int end = col.a.n - i < step ? static_cast<int>(col.a.n) : i + step;
        for (int k = PanelBoundary(col, i); k < end;)
        {
            if (col.Pivot(k) > 0)
            {
                col.Store(k, col.Load(k).DivideBy(col.Diagonal(k)));
                ++k;
            }
            else
            {
                col.SolveBlock(k, col.Load(k), col.Load(k + 1));
                k += 2;
            }
        }
    }
}

// Very large terms may overflow a panel subtotal even when cancellation in
// the full dot product keeps the solution finite. Keep the original full-column
// reduction (and its ordered retry) for such scaled right-hand sides.
template <bool Complex>
__simt_callee__ inline bool NeedsFullDot(const DeviceColumn<Complex>& col)
{
    const float limit = FLT_MAX / static_cast<float>(col.a.n > 0 ? col.a.n : 1);
    int large = 0;
    for (int i = threadIdx.x; i < col.a.n; i += LANES)
    {
        const auto x = col.Load(i);
        if (Xsytrf::Abs(x.re) >= limit || Xsytrf::Abs(x.im) >= limit)
        {
            large = 1;
        }
    }
    for (int step = LANES / 2; step > 0; step /= 2)
    {
        large |= asc_shfl_down(large, step);
    }
    return asc_shfl(large, 0) != 0;
}

template <bool Complex>
__simt_callee__ inline void FullBackward(const DeviceColumn<Complex>& col)
{
    constexpr int width = Complex ? 2 : 1;
    __ubuf__ float tile[width * WARP_MAX_ROWS];
    BunchKaufman::Column<float, Complex, false, __gm__ const float*, RhsTile<Complex>, __gm__ const int64_t*> tiled{
        col.a, {col.b, tile}, col.pivots};
    Backward<Complex, true>(tiled, threadIdx.x, col.a.n);
    tiled.b.Flush(threadIdx.x);
}

// One warp publishes the full-column mask after scaling. Dot blocks may set
// only the separate deferred bits until all columns finish.
template <bool Complex>
__simt_callee__ inline void CheckColumns(DeviceColumn<Complex> col, __gm__ int* info, int columns, int64_t stride)
{
    int mask = 0;
    auto* first = col.b;
    for (int j = 0; j < columns; ++j)
    {
        col.b = first + j * stride;
        if (NeedsFullDot(col))
        {
            mask |= 1 << j;
        }
    }
    if (threadIdx.x == 0)
    {
        *info = mask;
    }
}

template <bool Complex>
__simt_callee__ inline bool ActivePanel(const DeviceColumn<Complex>& col, __gm__ int* info, int base, Phase phase,
                                        int column, bool& retry)
{
    if (base == 0 && phase == Phase::Forward)
    {
        const bool valid = col.pivots == nullptr || col.ValidPivots();
        if (column == 0 && threadIdx.x == 0)
        {
            *info = valid ? 0 : INVALID_PIVOT;
        }
        return valid;
    }
    // Concurrent dot blocks may set deferred bits. Read atomically in this phase.
    int status;
    if (phase == Phase::Dot)
    {
        const int flags = threadIdx.x == 0 ? asc_atomic_add(info, 0) : 0;
        status = asc_shfl(flags, 0);
    }
    else
    {
        status = *info;
    }
    retry = (status & DeferredBit(column)) != 0;
    if (status == INVALID_PIVOT)
    {
        return false;
    }
    if ((status & (1 << column)) != 0)
    {
        if (phase == Phase::Backward && base == 0)
        {
            FullBackward(col);
            if (gridDim.x == 1 && threadIdx.x == 0)
            {
                *info = 0;
            }
        }
        return false;
    }
    // A single RHS owns info and can check the last panel without an extra launch.
    if (phase == Phase::Backward && gridDim.x == 1 && col.a.n - base <= SINGLE_PANEL && NeedsFullDot(col))
    {
        if (threadIdx.x == 0)
        {
            *info = 1;
        }
        return false;
    }
    return true;
}

template <bool Complex, Phase phase>
__simt_vf__ __aicore__ LAUNCH_BOUND(UPDATE_LANES) void PanelVf(__gm__ const float* a, __gm__ const int64_t* pivots,
                                                               __gm__ float* b, __gm__ int* info, int n, int64_t lda,
                                                               bool upper, int base, int columns, int64_t stride)
{
    if (phase == Phase::Finish)
    {
        if (threadIdx.x == 0 && *info > 0)
        {
            *info = 0;
        }
        return;
    }
    const auto group = PanelAssignment(blockIdx.x, gridDim.x, columns);
    const DeviceColumn<Complex> col{{a, n, lda, upper}, b + group.column * stride, pivots};
    bool retry = false;
    if (!ActivePanel(col, info, base, phase, group.column, retry))
    {
        return;
    }
    if (phase == Phase::Check)
    {
        CheckColumns(col, info, columns, stride);
        return;
    }
    if (phase == Phase::Diagonal)
    {
        ScaleRows(col, group);
        return;
    }
    const int begin = PanelBoundary(col, base);
    const int end = PanelBoundary(col, n - base < SINGLE_PANEL ? n : base + SINGLE_PANEL);
    __ubuf__ int rows[PANEL_SLOTS + 1];
    __ubuf__ int slots[PANEL_CAPACITY];
    const PanelRows panel{begin, end - begin, rows, slots};
    const int count = panel.Build(col);
    if (phase == Phase::Update)
    {
        UpdateRows(col, panel, count, group);
    }
    else if (phase == Phase::Dot)
    {
        DotRows(col, panel, count, group, info);
    }
    else
    {
        SolvePanel(col, panel, count, phase, retry);
        if (retry && base == 0 && columns == 1 && threadIdx.x == 0)
        {
            *info = 0;
        }
    }
}

template <Phase phase>
__global__ __aicore__ void XsytrsPanelKernel(__gm__ const float* a, __gm__ const int64_t* pivots, __gm__ float* b,
                                             __gm__ int* info, int n, int64_t lda, bool upper, bool complexData,
                                             int base, int columns, int64_t stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t threads = phase == Phase::Update ? UPDATE_LANES : LANES;
    if (complexData)
    {
        asc_vf_call<PanelVf<true, phase>>(dim3{threads, 1, 1}, a, pivots, b, info, n, lda, upper, base, columns,
                                          stride);
    }
    else
    {
        asc_vf_call<PanelVf<false, phase>>(dim3{threads, 1, 1}, a, pivots, b, info, n, lda, upper, base, columns,
                                           stride);
    }
}

struct PanelSolve
{
    void* stream;
    bool upper;
    bool complexData;
    int n;
    const float* a;
    int64_t lda;
    const int64_t* pivots;
    float* b;
    int* info;
    uint32_t cores;
    int columns;
    int64_t stride;

    // Specialize launches so ordinary panel updates carry no recovery code.
    template <Phase phase>
    void Run(int base, uint32_t blocks) const
    {
        const uint32_t total = phase == Phase::Check || phase == Phase::Finish ? 1U : blocks * columns;
        XsytrsPanelKernel<phase>
            <<<total, nullptr, stream>>>(a, pivots, b, info, n, lda, upper, complexData, base, columns, stride);
    }

    void LaunchPanels() const
    {
        const int last = (n - 1) / SINGLE_PANEL * SINGLE_PANEL;
        // Same-stream launches keep panel dependencies ordered without host synchronization.
        for (int base = 0; base < last; base += SINGLE_PANEL)
        {
            Run<Phase::Forward>(base, 1);
            Run<Phase::Update>(base, SingleBlocks(n - base - SINGLE_PANEL, cores));
        }
        Run<Phase::Forward>(last, 1);
        Run<Phase::Diagonal>(0, SingleBlocks(n, cores));
        if (columns > 1)
        {
            Run<Phase::Check>(0, 1);
        }
        Run<Phase::Backward>(last, 1);
        const uint32_t available = cores == 0 ? LANES : cores;
        const uint32_t blocks = available < SINGLE_PANEL ? available : SINGLE_PANEL;
        for (int base = last - SINGLE_PANEL; base >= 0; base -= SINGLE_PANEL)
        {
            Run<Phase::Dot>(base, blocks);
            Run<Phase::Backward>(base, 1);
        }
        if (columns > 1)
        {
            Run<Phase::Finish>(0, 1);
        }
    }
};

// Each block copies physical columns of the selected triangle, preserving all FP64 bits.
__global__ __aicore__ void XsytrsPackKernel(__gm__ const uint32_t* a, __gm__ uint32_t* packed, int64_t n, int64_t lda,
                                            int64_t first, int64_t count, bool upper, int width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<BunchKaufman::PackVf<UPDATE_LANES>>(dim3{UPDATE_LANES, 1, 1}, a, packed, n, lda, first, count, upper,
                                                    width);
}
}  // namespace

void LaunchPack(void* stream, bool upper, bool complexData, int64_t n, const void* a, int64_t lda, void* packed,
                int64_t first, int64_t count)
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    const uint32_t cores = platform ? platform->GetCoreNumAiv() : 0;
    const uint32_t available = cores == 0 ? LANES : cores;
    const uint32_t blocks = count < available ? static_cast<uint32_t>(count) : available;
    XsytrsPackKernel<<<blocks, nullptr, stream>>>(static_cast<const uint32_t*>(a), static_cast<uint32_t*>(packed), n,
                                                  lda, first, count, upper, complexData ? 4 : 2);
}

void Launch(void* stream, bool upper, bool complexData, int64_t n, int64_t nrhs, const float* a, int64_t lda,
            const int64_t* pivots, float* b, int64_t ldb, int* info)
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    const uint32_t cores = platform ? platform->GetCoreNumAiv() : 0;
    if (UseSingleRhs(n, nrhs, cores) || UseFewRhs(n, nrhs, cores))
    {
        const PanelSolve solve{stream,
                               upper,
                               complexData,
                               static_cast<int>(n),
                               a,
                               lda,
                               pivots,
                               b,
                               info,
                               PanelCores(nrhs, cores),
                               static_cast<int>(nrhs),
                               ldb * (complexData ? 2 : 1)};
        solve.LaunchPanels();
        return;
    }
    const RhsPlan plan = PlanRhs(n, nrhs, cores);
    if (plan.blocks == 0)
    {
        return;
    }
    if (!UseWarpSolve(n, nrhs))
    {
        XsytrsKernel<<<plan.blocks, nullptr, stream>>>(a, pivots, b, info, n, nrhs, lda, ldb, upper, complexData);
        return;
    }
    if (UseTiledSolve(n))
    {
        XsytrsTiledKernel<<<plan.blocks, nullptr, stream>>>(a, pivots, b, info, n, nrhs, lda, ldb, upper, complexData);
        return;
    }
    if (plan.warps == 1)
    {
        XsytrsWarpKernel<<<plan.blocks, nullptr, stream>>>(a, pivots, b, info, n, nrhs, lda, ldb, upper, complexData);
        return;
    }
    const uint32_t threads = LANES * plan.warps;
    XsytrsGroupKernel<<<plan.blocks, nullptr, stream>>>(a, pivots, b, info, n, nrhs, lda, ldb, upper, complexData,
                                                        threads);
}
}  // namespace Xsytrs
