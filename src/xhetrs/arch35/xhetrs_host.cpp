/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../utils/bunch_kaufman/solve_host.h"
#include "../kernel/xhetrs_launch.h"

extern "C" aclsolverStatus_t aclsolverDnXhetrs_bufferSize(aclsolverHandle_t handle, aclsolverParams_t params,
                                                          aclsolverFillMode_t uplo, int64_t n, int64_t nrhs,
                                                          aclsolverDataType_t dataTypeA, const void* A, int64_t lda,
                                                          const int64_t* ipiv, aclsolverDataType_t dataTypeB, void* B,
                                                          int64_t ldb, size_t* workspaceInBytesOnDevice,
                                                          size_t* workspaceInBytesOnHost)
{
    BunchKaufman::Solve<true> problem{params, uplo, n, nrhs, dataTypeA, A, lda, ipiv, dataTypeB, B, ldb};
    return problem.Query(handle, workspaceInBytesOnDevice, workspaceInBytesOnHost);
}

extern "C" aclsolverStatus_t aclsolverDnXhetrs(aclsolverHandle_t handle, aclsolverParams_t params,
                                               aclsolverFillMode_t uplo, int64_t n, int64_t nrhs,
                                               aclsolverDataType_t dataTypeA, const void* A, int64_t lda,
                                               const int64_t* ipiv, aclsolverDataType_t dataTypeB, void* B, int64_t ldb,
                                               void* bufferOnDevice, size_t workspaceInBytesOnDevice,
                                               void* bufferOnHost, size_t workspaceInBytesOnHost, int* info)
{
    (void)bufferOnDevice;
    (void)workspaceInBytesOnDevice;
    BunchKaufman::Solve<true> problem{params, uplo, n, nrhs, dataTypeA, A, lda, ipiv, dataTypeB, B, ldb};
    return problem.Run(handle, bufferOnHost, workspaceInBytesOnHost, info, Xhetrs::Launch, Xhetrs::LaunchPack);
}
