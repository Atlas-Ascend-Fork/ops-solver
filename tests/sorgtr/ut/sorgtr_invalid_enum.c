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

// Pass an out-of-range enumerator through the C ABI.
int InvalidEnum(aclsolverHandle_t handle, int* info)
{
    int size = -1;
    const aclsolverFillMode_t bad = (aclsolverFillMode_t)2;
    return aclsolverDnSorgtr_bufferSize(handle, bad, 2, NULL, 2, NULL, &size) == ACLSOLVER_STATUS_INVALID_VALUE &&
           size == -1 &&
           aclsolverDnSorgtr(handle, bad, 2, NULL, 2, NULL, NULL, 0, info) == ACLSOLVER_STATUS_INVALID_VALUE &&
           *info == -1;
}
