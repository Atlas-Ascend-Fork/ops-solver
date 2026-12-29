/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../syevj/arch35/ssyevj_host.h"

extern "C" aclsolverStatus_t aclsolverDnSsyevjBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                                 aclsolverFillMode_t uplo, int n, const float*, int lda,
                                                                 const float*, int* lwork, aclsolverSyevjInfo_t params,
                                                                 int batchSize)
{
    return Syevj::QueryWorkspace(handle, jobz, uplo, n, lda, lwork, params, batchSize, __func__);
}

extern "C" aclsolverStatus_t aclsolverDnSsyevjBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                      aclsolverFillMode_t uplo, int n, float* A, int lda, float* W,
                                                      float* work, int lwork, int* info, aclsolverSyevjInfo_t params,
                                                      int batchSize)
{
    return Syevj::Execute(handle, jobz, uplo, n, A, lda, W, work, lwork, info, params, batchSize, true);
}
