/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cann_ops_solver.h"
aclsolverStatus_t aclsolverDnSgesvdaStridedBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t, int, int,
                                                              int, const float*, int, long long, const float*,
                                                              long long, const float*, int, long long, const float*,
                                                              int, long long, int*, int)
{
    return handle ? ACLSOLVER_STATUS_ARCH_MISMATCH : ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
}
aclsolverStatus_t aclsolverDnSgesvdaStridedBatched(aclsolverHandle_t handle, aclsolverEigMode_t, int, int, int,
                                                   const float*, int, long long, float*, long long, float*, int,
                                                   long long, float*, int, long long, float*, int, int*, double*, int)
{
    return handle ? ACLSOLVER_STATUS_ARCH_MISMATCH : ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
}
