/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../sgebrd/arch35/bidiagonal_device.h"
extern "C" __global__ __aicore__ __vector__ void sgebrd_kernel(GM_ADDR a, GM_ADDR d, GM_ADDR e, GM_ADDR q, GM_ADDR p,
                                                               GM_ADDR info, int m, int n, int ld)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    BidiagonalDevice::Reduce<false>(reinterpret_cast<__gm__ float*>(a), m, n, ld, reinterpret_cast<__gm__ float*>(d),
                                    reinterpret_cast<__gm__ float*>(e), reinterpret_cast<__gm__ float*>(q),
                                    reinterpret_cast<__gm__ float*>(p));
    reinterpret_cast<__gm__ int32_t*>(info)[0] = 0;
}
void sgebrd_kernel_do(void* stream, GM_ADDR a, GM_ADDR d, GM_ADDR e, GM_ADDR q, GM_ADDR p, GM_ADDR info, int m, int n,
                      int ld)
{
    sgebrd_kernel<<<1, nullptr, stream>>>(a, d, e, q, p, info, m, n, ld);
}
