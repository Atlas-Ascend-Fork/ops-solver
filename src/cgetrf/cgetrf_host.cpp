/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <vector>

#include "../utils/complex_solver_host.h"

namespace
{
constexpr const char* OP_NAME = "aclsolverCgetrf";

int InvalidShape(int m, int n, int lda)
{
    if (m < 0 || m > ComplexSolver::MAX_ORDER) return 1;
    if (n < 0 || n > 8192) return 2;
    if (lda < std::max(1, m)) return 4;
    return 0;
}

// 四视图两两重叠校验（对齐 cgetri_host.cpp #370 与实数 LU 族 real_lu::CheckViewOverlaps 口径）：
// {A(3), Workspace(5), devIpiv(6), devInfo(7)}；与 devInfo 重叠时其区间本身不可信，
// 不再回写 info、直接返回 INVALID_VALUE。
aclsolverStatus_t CheckBufferOverlaps(const ComplexSolver::ExtraView* views, size_t count, int* info,
                                      aclrtStream stream, uint32_t blocks)
{
    for (size_t i = 0; i < count; ++i)
    {
        for (size_t j = i + 1; j < count; ++j)
        {
            if (views[i].bytes != 0 && views[j].bytes != 0 &&
                ComplexSolver::Overlap(views[i].data, views[i].bytes, views[j].data, views[j].bytes))
            {
                if (views[j].argument == 7)
                {
                    return ACLSOLVER_STATUS_INVALID_VALUE;
                }
                return ComplexSolver::Reject(OP_NAME, views[j].argument, info, 1, stream, blocks);
            }
        }
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace

aclsolverStatus_t aclsolverCgetrf_bufferSize(aclsolverHandle_t handle, int m, int n, aclFloatComplex* A, int lda,
                                             int* Lwork)
{
    aclrtStream stream = nullptr;
    uint32_t blocks = 0;
    // 查询入口不消费流（requireStream=false，检视 #665）：未绑定流的 handle 查询
    // workspace 保持可用，与 real_lu 家族 bufferSize 不设空流守卫的口径一致。
    auto status = ComplexSolver::Context(handle, stream, blocks, OP_NAME, false);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    int bad = InvalidShape(m, n, lda);
    if (bad != 0) return ComplexSolver::Reject(OP_NAME, bad, nullptr, 0, stream, blocks);
    if (Lwork == nullptr) return ComplexSolver::Reject(OP_NAME, 5, nullptr, 0, stream, blocks);
    // A 不参与 workspace 尺寸推导（既不读内容也不读地址），允许传 nullptr，
    // 对齐 aclsolverCgetri_bufferSize 与 QR/Cholesky 家族两段式调用口径。
    (void)A;
    // Distributed panels use a reusable two-plane panel and synchronization scratch.
    *Lwork = ComplexSolverGetrfWorkspace(m, n);
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t aclsolverCgetrf(aclsolverHandle_t handle, int m, int n, aclFloatComplex* A, int lda,
                                  aclFloatComplex* Workspace, int* devIpiv, int* devInfo)
{
    aclrtStream stream = nullptr;
    uint32_t blocks = 0;
    auto status = ComplexSolver::Context(handle, stream, blocks, OP_NAME);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    int bad = InvalidShape(m, n, lda);
    if (bad != 0) return ComplexSolver::Reject(OP_NAME, bad, devInfo, 1, stream, blocks);
    status = ComplexSolver::DeviceSpan(devInfo, static_cast<uint64_t>(1) * sizeof(int), alignof(int), OP_NAME, 7);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    if (m > 0 && n > 0)
    {
        const uint64_t aBytes = static_cast<uint64_t>(lda) * n * sizeof(*A);
        const uint64_t pivotBytes = static_cast<uint64_t>(std::min(m, n)) * sizeof(int);
        status = ComplexSolver::PointerArgument(A, false, OP_NAME, 3, devInfo, 1, stream, blocks, aBytes,
                                                alignof(aclFloatComplex));
        if (status != ACLSOLVER_STATUS_SUCCESS) return status;
        status = ComplexSolver::PointerArgument(devIpiv, true, OP_NAME, 6, devInfo, 1, stream, blocks, pivotBytes,
                                                alignof(int));
        if (status != ACLSOLVER_STATUS_SUCCESS) return status;
        int work = ComplexSolverGetrfWorkspace(m, n);
        const uint64_t workBytes = static_cast<uint64_t>(work) * sizeof(aclFloatComplex);
        status = ComplexSolver::PointerArgument(Workspace, work == 0, OP_NAME, 5, devInfo, 1, stream, blocks,
                                                workBytes, alignof(aclFloatComplex));
        if (status != ACLSOLVER_STATUS_SUCCESS) return status;
        const ComplexSolver::ExtraView views[] = {
            {A, aBytes, 3},
            {Workspace, Workspace == nullptr ? 0 : workBytes, 5},
            {devIpiv, devIpiv == nullptr ? 0 : pivotBytes, 6},
            {devInfo, sizeof(int), 7},
        };
        status = CheckBufferOverlaps(views, 4, devInfo, stream, blocks);
        if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    }
    ComplexSolverFillInfo(devInfo, 1, 0, 1, stream);
    if (m > 0 && n > 0) ComplexSolverGetrf({m, n, lda, 0, 1}, A, Workspace, devIpiv, devInfo, blocks, stream);
    return ComplexSolver::LaunchStatus(OP_NAME);
}
