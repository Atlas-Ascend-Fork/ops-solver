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

extern "C" aclsolverStatus_t aclsolverDnXhetrs_bufferSize(aclsolverHandle_t, aclsolverParams_t, aclsolverFillMode_t,
                                                          int64_t, int64_t, aclsolverDataType_t, const void*, int64_t,
                                                          const int64_t*, aclsolverDataType_t, void*, int64_t, size_t*,
                                                          size_t*)
{
    return ACLSOLVER_STATUS_ARCH_MISMATCH;
}

extern "C" aclsolverStatus_t aclsolverDnXhetrs(aclsolverHandle_t, aclsolverParams_t, aclsolverFillMode_t, int64_t,
                                               int64_t, aclsolverDataType_t, const void*, int64_t, const int64_t*,
                                               aclsolverDataType_t, void*, int64_t, void*, size_t, void*, size_t, int*)
{
    return ACLSOLVER_STATUS_ARCH_MISMATCH;
}
