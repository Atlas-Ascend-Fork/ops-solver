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

#include "cann_ops_solver_common.h"

// Independent of the solver handle. Only the batched solver consults sortEig.
struct aclsolverSyevjInfo
{
    double tolerance = 0.0;  // Use the machine accuracy of the solver's scalar type.
    int maxSweeps = 100;
    bool sortEig = true;

    // Publish the two Host scalars together once a single-matrix solve completes.
    // A batched solve must invalidate any previous single-matrix result, even for batchSize == 1.
    struct Result
    {
        aclsolverStatus_t status = ACLSOLVER_STATUS_INTERNAL_ERROR;
        double residual = 0.0;
        int executedSweeps = 0;
    } result;

    void RecordResult(double residual, int executedSweeps)
    {
        result = {ACLSOLVER_STATUS_SUCCESS, residual, executedSweeps};
    }
    void RecordBatched() { result = {ACLSOLVER_STATUS_NOT_SUPPORTED}; }
};
