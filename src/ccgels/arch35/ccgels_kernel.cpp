/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../cunmqr/arch35/cunmqr_launch.h"
#include "../../utils/complex_qr/arch35/complex_qr_finite.h"
#include "../../utils/complex_qr/arch35/complex_qr_launch.h"
#include "../../utils/complex_qr/arch35/complex_qr_transfer.h"
#include "ccgels_internal.h"
#include "kernel_operator.h"

namespace
{
using namespace AscendC;
__global__ __aicore__ void ValidateKernel(__gm__ const float* a, __gm__ const float*, __gm__ const float* b,
                                          __gm__ int* info, ComplexQrShape s)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    FiniteCheckStorage check;
    const uint32_t rows = s.m;
    bool bad = check.Nonfinite(a, rows, s.n, s.lda, false);
    int error = bad ? 4 : 0;
    if (check.Nonfinite(b, s.m, s.rhs, s.ldb, false) && !error)
    {
        error = 6;
    }
    check.Report(info, error);
}
}  // namespace
void CcgelsValidate(const float* a, const float* tau, const float* b, int* info, ComplexQrShape s, void* stream)
{
    ComplexQrInfo(info, 0x7fffffff, stream);
    ValidateKernel<<<ComplexQrVectorCores(), nullptr, stream>>>(a, tau, b, info, s);
    LaunchFinalizeInfoKernel(1, stream, info);
}

void LaunchSolveKernel(uint32_t blocks, void* stream, const float* a, const float* y, float* x, int* info,
                       ComplexQrShape s)
{
    // host 侧 CheckLeastSquaresAliasAndRange 强制 m/n <= CC_GELS_MAX_ORDER(4096)
    // （ccgels_host.cpp），合法调用恒走 SIMD 回代；n > 8192 才可达的 SIMT 备选
    // 路径（SolveVf/SolveKernel）不可达，已按 #335 先例删除（issue #533）。
    LaunchSolveSimdKernel(blocks, stream, a, y, x, info, s);
}

using namespace AscendC;

namespace
{
__simd_vf__ inline void FindZero(__ubuf__ float* diagonal, __ubuf__ uint32_t* result, uint32_t count, uint32_t start,
                                 uint32_t order)
{
    Reg::RegTensor<uint32_t> lane, offsets, indices, minimum, sentinel;
    Reg::RegTensor<float> real, imag;
    auto full = Reg::CreateMask<uint32_t>();
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), int32_t(0));
    Reg::Muls(offsets, lane, uint32_t(8), full);
    Reg::Duplicate(minimum, order);
    Reg::Duplicate(sentinel, order);
    for (uint32_t offset = 0; offset < count; offset += 64)
    {
        uint32_t remaining = count - offset;
        auto valid = Reg::UpdateMask<float>(remaining);
        Reg::Gather(real, diagonal + 8 * offset, offsets, valid);
        Reg::Gather(imag, diagonal + 8 * offset + 1, offsets, valid);
        Reg::MaskReg realZero, imagZero, bothZero;
        Reg::Compares<float, CMPMODE::EQ>(realZero, real, 0.0f, valid);
        Reg::Compares<float, CMPMODE::EQ>(imagZero, imag, 0.0f, valid);
        Reg::And(bothZero, realZero, imagZero, valid);
        Reg::Adds(indices, lane, start + offset, full);
        Reg::Select(indices, indices, sentinel, bothZero);
        Reg::Min(minimum, minimum, indices, full);
    }
    Reg::Reduce<Reg::ReduceType::MIN>(minimum, minimum, full);
    uint32_t one = 1;
    auto first = Reg::UpdateMask<uint32_t>(one);
    Reg::StoreAlign(result, minimum, first);
}

template <typename Float, typename UInt>
__simd_callee__ inline void UpdateSolvedColumn(__ubuf__ float* values, __ubuf__ float* rhs, uint32_t column,
                                               UInt& offsets, Float& xr, Float& xi)
{
    Reg::RegTensor<float> ar, ai, br, bi, temp, other;
    for (uint32_t row = 0; row < column; row += 64)
    {
        uint32_t remaining = column - row;
        auto valid = Reg::UpdateMask<float>(remaining);
        Reg::Gather(ar, values + 2 * row, offsets, valid);
        Reg::Gather(ai, values + 2 * row + 1, offsets, valid);
        Reg::Gather(br, rhs + 2 * row, offsets, valid);
        Reg::Gather(bi, rhs + 2 * row + 1, offsets, valid);
        Reg::Mul(temp, ar, xr, valid);
        Reg::Mul(other, ai, xi, valid);
        Reg::Sub(temp, temp, other, valid);
        Reg::Sub(br, br, temp, valid);
        Reg::Mul(temp, ar, xi, valid);
        Reg::Mul(other, ai, xr, valid);
        Reg::Add(temp, temp, other, valid);
        Reg::Sub(bi, bi, temp, valid);
        Reg::Scatter(rhs + 2 * row, br, offsets, valid);
        Reg::Scatter(rhs + 2 * row + 1, bi, offsets, valid);
    }
}

template <typename Float, typename Mask>
__simd_callee__ inline void PrescaleComplexPair(Float& r, Float& i, Float& factor, float highBound, Mask& full)
{
    Float arAbs, aiAbs, mag, unit, shrink, grow;
    Reg::Abs(arAbs, r, full);
    Reg::Abs(aiAbs, i, full);
    Reg::Max(mag, arAbs, aiAbs, full);
    Reg::Duplicate(unit, 1.0f);
    Reg::Duplicate(shrink, 0.25f);
    Reg::Duplicate(grow, 18446744073709551616.0f);
    Reg::MaskReg over, positive, underRaw, under;
    Reg::Compares<float, CMPMODE::GT>(over, mag, highBound, full);
    Reg::Compares<float, CMPMODE::GT>(positive, mag, 0.0f, full);
    Reg::Compares<float, CMPMODE::LT>(underRaw, mag, 7.88860905e-31f, full);
    Reg::And(under, positive, underRaw, full);
    Reg::Select(factor, shrink, unit, over);
    Reg::Select(factor, grow, factor, under);
    Reg::Mul(r, r, factor, full);
    Reg::Mul(i, i, factor, full);
}

template <typename Float, typename Mask>
__simd_callee__ inline void DividePanelEntry(Float& ar, Float& ai, Float& br, Float& bi, Float& xr, Float& xi,
                                             Mask& full)
{
    Float sA, sB, postScale, abr, abi, big, small, ratio, denom;
    Float arS, aiS, prod1, prod2, candR, candI;
    PrescaleComplexPair(ar, ai, sA, 4.25352959e37f, full);
    PrescaleComplexPair(br, bi, sB, 8.50705917e37f, full);
    Reg::Div(postScale, sB, sA, full);
    Reg::Abs(abr, br, full);
    Reg::Abs(abi, bi, full);
    Reg::MaskReg realDom;
    Reg::Compare<float, CMPMODE::GE>(realDom, abr, abi, full);
    Reg::Select(big, br, bi, realDom);
    Reg::Select(small, bi, br, realDom);
    Reg::Div(ratio, small, big, full);
    Reg::Mul(prod1, small, ratio, full);
    Reg::Add(denom, big, prod1, full);
    Reg::Div(arS, ar, denom, full);
    Reg::Div(aiS, ai, denom, full);
    Reg::Mul(prod1, aiS, ratio, full);
    Reg::Mul(prod2, arS, ratio, full);
    Reg::Add(xr, arS, prod1, full);
    Reg::Sub(xi, aiS, prod2, full);
    Reg::Add(candR, prod2, aiS, full);
    Reg::Sub(candI, prod1, arS, full);
    Reg::Select(xr, xr, candR, realDom);
    Reg::Select(xi, xi, candI, realDom);
    Reg::Mul(xr, xr, postScale, full);
    Reg::Mul(xi, xi, postScale, full);
}

__simd_vf__ inline void SolvePanel(__ubuf__ float* matrix, __ubuf__ float* rhs, uint32_t stride, uint32_t firstColumn,
                                   uint32_t columns)
{
    Reg::RegTensor<uint32_t> lane, offsets, zeros;
    auto full = Reg::CreateMask<float>();
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), int32_t(0));
    Reg::Muls(offsets, lane, uint32_t(2), full);
    Reg::Duplicate(zeros, uint32_t(0));
    uint32_t one = 1;
    auto firstLane = Reg::UpdateMask<float>(one);
    // Keep solved entries out of the partially masked RHS updates.
    auto solution = rhs + 2 * stride;
    for (uint32_t step = 0; step < columns; ++step)
    {
        const uint32_t localColumn = columns - 1 - step;
        const uint32_t column = firstColumn + localColumn;
        auto values = matrix + 2 * localColumn * stride;
        Reg::RegTensor<float> br, bi, ar, ai, xr, xi;
        Reg::Gather(br, values + 2 * column, zeros, full);
        Reg::Gather(bi, values + 2 * column + 1, zeros, full);
        Reg::Gather(ar, rhs + 2 * column, zeros, full);
        Reg::Gather(ai, rhs + 2 * column + 1, zeros, full);
        DividePanelEntry(ar, ai, br, bi, xr, xi, full);
        Reg::Scatter(solution + 2 * column, xr, zeros, firstLane);
        Reg::Scatter(solution + 2 * column + 1, xi, zeros, firstLane);
        UpdateSolvedColumn(values, rhs, column, offsets, xr, xi);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

__aicore__ inline uint32_t FindZeroDiagonal(LocalTensor<float> diagonal, LocalTensor<uint32_t> result,
                                            GlobalTensor<float> aGm, ComplexQrShape s)
{
    using namespace ComplexQrTransfer;
    uint32_t zero = 0;
    for (uint32_t start = 0; start < s.n; start += 128)
    {
        const uint32_t count = s.n - start < 128 ? s.n - start : 128;
        Sync<HardEvent::V_MTE2>();
        Read(diagonal, aGm, 2 * uint64_t(start) * (s.lda + 1), count, 2, 2 * (s.lda + 1), 8);
        Sync<HardEvent::MTE2_V>();
        asc_vf_call<FindZero>(reinterpret_cast<__ubuf__ float*>(diagonal.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ uint32_t*>(result.GetPhyAddr()), count, start, s.n);
        Sync<HardEvent::V_S>();
        const uint32_t index = result.GetValue(0);
        Sync<HardEvent::S_V>();
        if (index < s.n)
        {
            zero = index + 1;
            break;
        }
    }
    return zero;
}

__aicore__ inline void StoreSolveInfo(__gm__ int* info, uint32_t zero)
{
    if (GetBlockIdx() == 0)
    {
        GlobalTensor<int> status;
        status.SetGlobalBuffer(info);
        status.SetValue(0, static_cast<int>(zero));
        DataCacheCleanAndInvalid<int, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(status);
    }
}

__aicore__ inline uint32_t SolvePanelWidth(uint32_t stride, uint32_t columns)
{
    if (stride == 0)
    {
        return 1;
    }
    // Reserve one column of the existing panel budget for the completed solution.
    uint32_t width = 16384 / stride;
    if (width > 1)
    {
        --width;
    }
    if (width > 128)
    {
        width = 128;
    }
    return width > columns ? columns : width;
}

__global__ __aicore__ void SolveSimdKernel(__gm__ const float* a, __gm__ const float* y, __gm__ float* x,
                                           __gm__ int* info, ComplexQrShape s)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!s.n || GetBlockIdx() >= s.rhs)
    {
        return;
    }
    using namespace ComplexQrTransfer;
    const uint32_t stride = (s.n + 3) / 4 * 4;
    const uint32_t width = SolvePanelWidth(stride, s.n);
    const uint32_t matrixFloats = 2 * stride * width;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, (matrixFloats + 4 * stride + 1024 + 64) * sizeof(float));
    auto matrix = buffer.Get<float>();
    auto rhs = matrix[matrixFloats];
    auto solution = rhs[2 * stride];
    auto diagonal = solution[2 * stride];
    auto result = buffer.Get<uint32_t>()[matrixFloats + 4 * stride + 1024];
    auto matrixAddress = reinterpret_cast<__ubuf__ float*>(matrix.GetPhyAddr());
    auto rhsAddress = reinterpret_cast<__ubuf__ float*>(rhs.GetPhyAddr());
    GlobalTensor<float> aGm, yGm, xGm;
    aGm.SetGlobalBuffer(const_cast<__gm__ float*>(a));
    yGm.SetGlobalBuffer(const_cast<__gm__ float*>(y));
    xGm.SetGlobalBuffer(x);
    const uint32_t zero = FindZeroDiagonal(diagonal, result, aGm, s);
    StoreSolveInfo(info, zero);
    if (zero)
    {
        return;
    }
    const uint32_t panels = (s.n + width - 1) / width;
    for (uint32_t column = GetBlockIdx(); column < s.rhs; column += GetBlockNum())
    {
        Sync<HardEvent::V_MTE2>();
        Read(rhs, yGm, 2 * uint64_t(column) * s.m, 1, 2 * s.n, 2 * s.n, 2 * stride);
        for (uint32_t step = 0; step < panels; ++step)
        {
            const uint32_t first = (panels - 1 - step) * width;
            const uint32_t count = s.n - first < width ? s.n - first : width;
            Sync<HardEvent::V_MTE2>();
            Read(matrix, aGm, 2 * uint64_t(first) * s.lda, count, 2 * s.n, 2 * s.lda, 2 * stride);
            Sync<HardEvent::MTE2_V>();
            asc_vf_call<SolvePanel>(matrixAddress, rhsAddress, stride, first, count);
        }
        Sync<HardEvent::V_MTE3>();
        Write(xGm, 2 * uint64_t(column) * s.ldx, solution, 1, 2 * s.n, 2 * s.n, 2 * stride);
        Sync<HardEvent::MTE3_V>();
    }
}
}  // namespace

void LaunchSolveSimdKernel(uint32_t blocks, void* stream, const float* a, const float* y, float* x, int* info,
                           ComplexQrShape s)
{
    SolveSimdKernel<<<blocks, nullptr, stream>>>(a, y, x, info, s);
}
