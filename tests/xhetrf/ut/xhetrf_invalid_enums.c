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

// Exercise the C ABI without creating out-of-range enum values in the C++ test driver.
int CheckInvalidEnum(aclsolverHandle_t handle, void* matrix, int* info, int invalidUplo)
{
    const aclsolverFillMode_t uplo = invalidUplo ? (aclsolverFillMode_t)2 : ACLSOLVER_FILL_MODE_LOWER;
    const aclsolverDataType_t type = invalidUplo ? ACLSOLVER_C_32F : (aclsolverDataType_t)4;
    const aclsolverStatus_t expected = invalidUplo ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_NOT_SUPPORTED;
    size_t device = 33;
    size_t host = 44;
    const aclsolverStatus_t query =
        aclsolverDnXhetrf_bufferSize(handle, NULL, uplo, 2, type, matrix, 2, NULL, type, &device, &host);
    const aclsolverStatus_t result =
        aclsolverDnXhetrf(handle, NULL, uplo, 2, type, matrix, 2, NULL, type, NULL, 0, NULL, 0, info);
    return query == expected && device == 33 && host == 44 && result == expected && *info == (invalidUplo ? -2 : -4);
}
