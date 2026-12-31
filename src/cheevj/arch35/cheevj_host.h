/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "cann_ops_solver.h"

namespace Cheevj
{
// A batch of one still honors sortEig and does not publish a single-matrix result.
struct Batch
{
    int count;
    bool batched;
};

aclsolverStatus_t QueryWorkspace(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, int n,
                                 int lda, int* lwork, aclsolverSyevjInfo_t params, Batch batch);

aclsolverStatus_t Execute(aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo, int n,
                          aclsolverFloatComplex* a, int lda, float* w, aclsolverFloatComplex* work, int lwork,
                          int* info, aclsolverSyevjInfo_t params, Batch batch);
}  // namespace Cheevj
