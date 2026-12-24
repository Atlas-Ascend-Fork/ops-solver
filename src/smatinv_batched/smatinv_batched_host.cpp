/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../utils/real_lu_common.h"
aclsolverStatus_t aclsolverSmatinvBatched(aclsolverHandle_t handle, int n, const float *const A[], int lda,
                                          float *const Ainv[], int lda_inv, int *info, int batchSize)
{
    // handle 判空对齐 950 家族契约；空流守卫（issue #811，检视 #665）：经共享
    // GuardStream 显式区分未绑定流与流查询失败，绑定空流或未绑定流的 handle
    // 静默改跑默认流会破坏调用方流语义，在消费点拒绝执行。
    aclrtStream stream = nullptr;
    const aclsolverStatus_t guard = real_lu::GuardStream(handle, stream);
    if (guard != ACLSOLVER_STATUS_SUCCESS) return guard;
    // 入口清线程陈旧错误（issue #1580）：上一次调用遗留的线程级错误不得经 Peek 误判本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    const int errorCount = (batchSize < 0 || batchSize > real_lu::MAX_BATCH) ? 1 : batchSize;
    int arg = real_lu::BatchedArgument(n, A, lda, nullptr, Ainv, lda_inv, info, batchSize, true);
    if (arg)
    {
        return real_lu::Invalid(handle, info, errorCount, arg);
    }
    if (batchSize > real_lu::MAX_BATCH)
    {
        // batchSize 健全性上限，口径与 cmatinv_batched 一致（issue #329）
        return real_lu::Invalid(handle, info, 1, 7);
    }
    if (batchSize == 0)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    if (n == 0)
    {
        return real_lu::EmptyInfo(handle, info, batchSize);
    }
    else
    {
        real_lu::BatchedLayout layout;
        auto status = real_lu::CheckArrays(handle, n, A, lda, nullptr, Ainv, lda_inv, info, batchSize, true, layout);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        status = real_lu::CheckFinite(handle, layout.contiguous ? layout.input : A, n, n, lda, batchSize,
                                      !layout.contiguous, info, 2);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        if (batchSize >= 8 && lda == n && lda_inv == n && layout.contiguous)
        {
            real_lu_small_do(layout.input, layout.output, nullptr, info, n, batchSize, true, false,
                             real_lu::Stream(handle));
        }
        else
        {
            real_lu_inverse_do(A, Ainv, nullptr, info, n, lda, lda_inv, batchSize, true, true, real_lu::Stream(handle));
        }
    }
    return real_lu::Launched();
}
