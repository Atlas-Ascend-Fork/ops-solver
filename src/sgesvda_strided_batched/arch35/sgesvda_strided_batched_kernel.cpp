/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../sgesvda_strided_batched/arch35/gesvda_device.h"
extern "C" __global__ __aicore__ __vector__ void sgesvda_strided_batched_kernel(
    GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work, GM_ADDR info, int m, int n, int rank, int lda, int ldu,
    int ldv, int batches, int vectors, int residual, int64_t sa, int64_t ss, int64_t su, int64_t sv, int64_t stride,
    int64_t errors)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GesvdaDevice::Solve<false>(reinterpret_cast<__gm__ float*>(a), reinterpret_cast<__gm__ float*>(s),
                               reinterpret_cast<__gm__ float*>(u), reinterpret_cast<__gm__ float*>(v),
                               reinterpret_cast<__gm__ float*>(work), reinterpret_cast<__gm__ int32_t*>(info), m, n,
                               rank, lda, ldu, ldv, sa, ss, su, sv, batches, vectors, residual, stride, errors);
}
void sgesvda_strided_batched_kernel_do(void* stream, GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work,
                                       GM_ADDR info, int m, int n, int rank, int lda, int ldu, int ldv, int batches,
                                       int vectors, int residual, int64_t sa, int64_t ss, int64_t su, int64_t sv,
                                       GesvdaLayout::Plan plan)
{
    sgesvda_strided_batched_kernel<<<plan.blocks, nullptr, stream>>>(a, s, u, v, work, info, m, n, rank, lda, ldu, ldv,
                                                                     batches, vectors, residual, sa, ss, su, sv,
                                                                     plan.stride, plan.errors);
}
