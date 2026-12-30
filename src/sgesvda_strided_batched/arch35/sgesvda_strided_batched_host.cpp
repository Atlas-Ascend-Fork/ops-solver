/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../sgebrd/arch35/bidiagonal_host.h"
void sgesvda_strided_batched_kernel_do(void* stream, GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work,
                                       GM_ADDR info, int m, int n, int rank, int lda, int ldu, int ldv, int batches,
                                       int vectors, int residual, int64_t sa, int64_t ss, int64_t su, int64_t sv,
                                       GesvdaLayout::Plan plan);
aclsolverStatus_t aclsolverDnSgesvdaStridedBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                              int rank, int m, int n, const float* A, int lda,
                                                              long long strideA, const float* S, long long strideS,
                                                              const float* U, int ldu, long long strideU,
                                                              const float* V, int ldv, long long strideV, int* lwork,
                                                              int batchSize)
{
    return BidiagonalHost::Run(handle, true, lwork, 0, nullptr,
                               [&](bool execute, aclrtStream stream)
                               {
                                   return BidiagonalHost::Svd<float>(
                                       execute, jobz, rank, m, n, A, lda, strideA, nullptr, strideS, nullptr, ldu,
                                       strideU, nullptr, ldv, strideV, batchSize, nullptr, nullptr, nullptr, 0, lwork,
                                       stream, sgesvda_strided_batched_kernel_do);
                               });
}
aclsolverStatus_t aclsolverDnSgesvdaStridedBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank, int m,
                                                   int n, const float* A, int lda, long long strideA, float* S,
                                                   long long strideS, float* U, int ldu, long long strideU, float* V,
                                                   int ldv, long long strideV, float* work, int lwork, int* devInfo,
                                                   double* h_RnrmF, int batchSize)
{
    return BidiagonalHost::Run(handle, false, nullptr, lwork, devInfo,
                               [&](bool execute, aclrtStream stream)
                               {
                                   return BidiagonalHost::Svd<float>(execute, jobz, rank, m, n, A, lda, strideA, S,
                                                                     strideS, U, ldu, strideU, V, ldv, strideV,
                                                                     batchSize, h_RnrmF, devInfo, work, lwork, nullptr,
                                                                     stream, sgesvda_strided_batched_kernel_do);
                               });
}
