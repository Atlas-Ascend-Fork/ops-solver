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
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace SingleReflector
{
constexpr uint32_t LANES = 32;

struct Value
{
    float real;
    float imag;
};

template <bool IsComplex>
__simt_callee__ inline Value Read(__gm__ const float *p, uint64_t index)
{
    if constexpr (IsComplex)
    {
        return {p[2 * index], p[2 * index + 1]};
    }
    return {p[index], 0.0f};
}

template <bool IsComplex>
__simt_callee__ inline Value Direction(__gm__ const float *a, uint32_t row, bool right)
{
    Value v = row == 0 ? Value{1.0f, 0.0f} : Read<IsComplex>(a, row);
    // A right application projects a row onto v and updates it with v^H.
    if (right) v.imag = -v.imag;
    return v;
}

template <bool IsComplex>
__simt_callee__ inline float InputScale(__gm__ const float *a, __gm__ const float *c, uint32_t order, uint64_t step)
{
    float peak = 0.0f;
    for (uint32_t r = threadIdx.x; r < order; r += LANES)
    {
        Value v = Direction<IsComplex>(a, r, false);
        if (v.real == 0.0f && v.imag == 0.0f)
        {
            continue;
        }
        Value z = Read<IsComplex>(c, r * step);
        peak = fmaxf(peak, fmaxf(fabsf(z.real), fabsf(z.imag)));
    }
    for (uint32_t d = LANES / 2; d > 0; d /= 2)
    {
        peak = fmaxf(peak, asc_shfl_down(peak, d));
    }
    // A QR reflector has ||v||_2 <= sqrt(2), |tau| <= 2. Leave headroom
    // for the projection and the update even for an INT32-sized vector.
    return asc_shfl(peak, 0) > 0x1p96f ? 0x1p-32f : 1.0f;
}

template <bool IsComplex>
__simt_callee__ inline Value Project(__gm__ const float *a, __gm__ const float *c, uint32_t order, uint64_t step,
                                     bool right, Value tau, float scale)
{
    Value dot{0.0f, 0.0f};
    for (uint32_t r = threadIdx.x; r < order; r += LANES)
    {
        Value v = Direction<IsComplex>(a, r, right);
        Value z = Read<IsComplex>(c, r * step);
        z.real *= scale;
        z.imag *= scale;
        dot.real += v.real * z.real + v.imag * z.imag;
        dot.imag += v.real * z.imag - v.imag * z.real;
    }
    for (uint32_t d = LANES / 2; d > 0; d /= 2)
    {
        dot.real += asc_shfl_down(dot.real, d);
        dot.imag += asc_shfl_down(dot.imag, d);
    }
    dot.real = asc_shfl(dot.real, 0);
    dot.imag = asc_shfl(dot.imag, 0);
    return {tau.real * dot.real - tau.imag * dot.imag, tau.real * dot.imag + tau.imag * dot.real};
}

__simt_callee__ inline float Subtract(float value, float correction, float scale)
{
    if (scale == 1.0f) return value - correction;
    // Keep small, unaffected entries at their original scale whenever the
    // correction itself fits. Otherwise subtract before restoring the exponent.
    if (fabsf(correction) < 0x1p96f) return value - correction * 0x1p32f;
    return (value * scale - correction) * 0x1p32f;
}

template <bool IsComplex>
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Apply(__gm__ const float *a, __gm__ const float *tau,
                                                          __gm__ float *c, uint32_t order, uint64_t step, bool right,
                                                          bool adjoint, __gm__ int32_t *info)
{
    if (threadIdx.x == 0 && info != nullptr)
    {
        info[0] = 0;
    }
    Value t = Read<IsComplex>(tau, 0);
    if (t.real == 0.0f && t.imag == 0.0f) return;
    if (adjoint) t.imag = -t.imag;
    const float scale = InputScale<IsComplex>(a, c, order, step);
    const Value w = Project<IsComplex>(a, c, order, step, right, t, scale);
    for (uint32_t r = threadIdx.x; r < order; r += LANES)
    {
        Value v = Direction<IsComplex>(a, r, right);
        const uint64_t i = r * step * (IsComplex ? 2 : 1);
        c[i] = Subtract(c[i], v.real * w.real - v.imag * w.imag, scale);
        if constexpr (IsComplex)
        {
            c[i + 1] = Subtract(c[i + 1], v.real * w.imag + v.imag * w.real, scale);
        }
    }
}

template <bool IsComplex>
__global__ __aicore__ void ApplyKernel(__gm__ const float *a, __gm__ const float *tau, __gm__ float *c, uint32_t order,
                                       uint64_t ldc, uint32_t count, bool right, bool adjoint, __gm__ int32_t *info)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = AscendC::GetBlockIdx();
    for (uint32_t j = block; j < count; j += AscendC::GetBlockNum())
    {
        const uint64_t base = right ? j : j * ldc;
        asc_vf_call<Apply<IsComplex>>(dim3{LANES, 1, 1}, a, tau, c + base * (IsComplex ? 2 : 1), order,
                                      right ? ldc : uint64_t(1), right, adjoint, j == 0 ? info : nullptr);
    }
}
}  // namespace SingleReflector
