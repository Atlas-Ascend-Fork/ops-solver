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

#include <limits>

#include "cann_ops_solver.h"
#include "complex_qr.h"

struct ComplexQrCall
{
    ComplexQrOperation operation;
    int m;
    int n;
    int k;
    int rhs;
    int side;
    int trans;
    int lda;
    int ldb;
    int ldx;
    const aclsolverFloatComplex* a;
    const aclsolverFloatComplex* tau;
    const aclsolverFloatComplex* b;
    aclsolverFloatComplex* x;
};

// The common runtime owns resource/error handling only. Each operator supplies
// its argument contract, workspace layout, validation and execution callbacks.
struct ComplexQrPolicy
{
    // query=true 为 bufferSize 查询路径：数据缓冲（A/tau/B/C/X）不参与尺寸推导也不被
    // 读取，允许传 nullptr（两段式用法可在分配数据缓冲前先查询，对齐实数族
    // sgeqrf/sorgqr/sgels 与 #671/#1248 口径）；维度/leading dimension/任务范围等
    // 标量校验与执行路径保持一致。
    int (*check)(const ComplexQrCall&, bool query);
    bool (*empty)(const ComplexQrCall&);
    bool (*workspace)(const ComplexQrCall&, size_t&);
    int (*executionCheck)(const ComplexQrCall&, int*, bool);
    void (*validate)(const float*, const float*, const float*, int*, ComplexQrShape, void*);
    void (*execute)(float*, float*, float*, float*, float*, int*, ComplexQrShape, void*);
    int workspaceArgument;
    int infoArgument;
    const char* op;
};
inline bool ComplexQrAddWorkspace(uint64_t& elements, uint64_t count, uint64_t size)
{
    const uint64_t limit = (std::numeric_limits<size_t>::max() - 31) / sizeof(aclsolverFloatComplex);
    if (elements > limit)
    {
        return false;
    }
    if (count == 0)
    {
        return true;
    }
    if (size > (limit - elements) / count)
    {
        return false;
    }
    elements += count * size;
    return true;
}
aclsolverStatus_t ComplexQrQuery(const ComplexQrPolicy& policy, aclsolverHandle_t handle, const ComplexQrCall& call,
                                 int* elements);
aclsolverStatus_t ComplexQrQueryBytes(const ComplexQrPolicy& policy, aclsolverHandle_t handle,
                                      const ComplexQrCall& call, size_t* bytes);
aclsolverStatus_t ComplexQrRun(const ComplexQrPolicy& policy, aclsolverHandle_t handle, const ComplexQrCall& call,
                               void* workspace, size_t bytes, int* info, int* niter = nullptr);

inline bool ComplexQrWorkspaceBytes(uint64_t elements, uint64_t scratch, size_t& bytes)
{
    if (!ComplexQrAddWorkspace(elements, 1, scratch))
    {
        return false;
    }
    bytes = (elements * sizeof(aclsolverFloatComplex) + 31) & ~size_t(31);
    return true;
}
