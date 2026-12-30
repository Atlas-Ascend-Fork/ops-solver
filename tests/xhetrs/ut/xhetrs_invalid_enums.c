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

// Out-of-range enum values enter through C, where they are representable.
int CheckInvalidEnum(aclsolverHandle_t handle, int* info, int invalidUplo)
{
    const aclsolverFillMode_t uplo = invalidUplo ? (aclsolverFillMode_t)2 : ACLSOLVER_FILL_MODE_LOWER;
    const aclsolverDataType_t type = invalidUplo ? ACLSOLVER_C_32F : (aclsolverDataType_t)4;
    const aclsolverStatus_t expected = invalidUplo ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_NOT_SUPPORTED;
    size_t d = 33;
    size_t h = 44;
    const aclsolverStatus_t query =
        aclsolverDnXhetrs_bufferSize(handle, NULL, uplo, 2, 1, type, NULL, 2, NULL, type, NULL, 2, &d, &h);
    const aclsolverStatus_t result =
        aclsolverDnXhetrs(handle, NULL, uplo, 2, 1, type, NULL, 2, NULL, type, NULL, 2, NULL, 0, NULL, 0, info);
    return query == expected && d == 33 && h == 44 && result == expected && *info == (invalidUplo ? -2 : -5);
}
