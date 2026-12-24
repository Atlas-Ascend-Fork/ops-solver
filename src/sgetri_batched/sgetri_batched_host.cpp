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
namespace
{
aclsolverStatus_t LaunchBlockedBatch(aclsolverHandle_t handle, int n, const float *const a[], int lda, const int *piv,
                                     float *const c[], int ldc, int *info, int batch, bool identity,
                                     _real_lu_workspace &cache)
{
    int chunk = real_lu::InverseBatchChunk(n, batch);
    auto status = real_lu::ScratchAfterValidation(
        cache, static_cast<size_t>(real_lu::InverseWorkspace(n)) * chunk * sizeof(float));
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    int launched = 0;
    for (int first = 0; first < batch;)
    {
        int count = std::min(chunk, batch - first);
        launched = real_lu_blocked_inverse_do(
            a + first, c + first, piv == nullptr ? nullptr : piv + static_cast<size_t>(first) * n, info + first,
            cache.data, n, lda, ldc, count, true, identity, real_lu::Stream(handle));
        if (launched != 0)
        {
            break;
        }
        first += count;
    }
    status = real_lu::ScratchFinished(handle, cache);
    return status != ACLSOLVER_STATUS_SUCCESS || launched != 0 ? ACLSOLVER_STATUS_EXECUTION_FAILED
                                                               : ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t RunInverseBatch(aclsolverHandle_t handle, int n, const float *const a[], int lda, const int *piv,
                                  float *const c[], int ldc, int *info, int batch)
{
    real_lu::BatchedLayout layout;
    auto status = real_lu::CheckArrays(handle, n, a, lda, piv, c, ldc, info, batch, false, layout);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    _real_lu_workspace *cache = nullptr;
    if (real_lu::BlockedInverse(n))
    {
        status = real_lu::ScratchBeforeValidation(handle, cache);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
    }
    status = real_lu::CheckFinite(handle, layout.contiguous ? layout.input : a, n, n, lda, batch, !layout.contiguous,
                                  info, 2);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    if (real_lu::BlockedInverse(n))
    {
        status = LaunchBlockedBatch(handle, n, a, lda, piv, c, ldc, info, batch, layout.identityPivots, *cache);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
    }
    else if (n <= 32 && batch >= 8 && lda == n && ldc == n && layout.contiguous)
    {
        real_lu_small_do(layout.input, layout.output, piv, info, n, batch, false, layout.identityPivots,
                         real_lu::Stream(handle));
    }
    else
    {
        real_lu_inverse_do(a, c, piv, info, n, lda, ldc, batch, true, false, real_lu::Stream(handle));
    }
    return real_lu::Launched();
}
}  // namespace

aclsolverStatus_t aclsolverSgetriBatched(aclsolverHandle_t handle, int n, const float *const Aarray[], int lda,
                                         const int *PivotArray, float *const Carray[], int ldc, int *infoArray,
                                         int batchSize)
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
    int arg = real_lu::BatchedArgument(n, Aarray, lda, PivotArray, Carray, ldc, infoArray, batchSize, false);
    if (arg)
    {
        return real_lu::Invalid(handle, infoArray, errorCount, arg);
    }
    if (batchSize > real_lu::MAX_BATCH)
    {
        // batchSize 健全性上限，口径与 cmatinv_batched 一致（issue #329）
        return real_lu::Invalid(handle, infoArray, 1, 8);
    }
    if (batchSize == 0)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    if (n == 0)
    {
        return real_lu::EmptyInfo(handle, infoArray, batchSize);
    }
    return RunInverseBatch(handle, n, Aarray, lda, PivotArray, Carray, ldc, infoArray, batchSize);
}
