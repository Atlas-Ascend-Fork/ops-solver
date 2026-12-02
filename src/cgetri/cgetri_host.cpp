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
constexpr const char* OP_NAME = "aclsolverCgetri";

int InvalidShape(int n, int lda)
{
    if (n < 0 || n > ComplexSolver::MAX_ORDER) return 1;
    if (lda < std::max(1, n)) return 3;
    return 0;
}

aclsolverStatus_t ValidateBuffers(int n, int lda, aclFloatComplex* a, int* pivots, aclFloatComplex* workspace,
                                  int* info, aclrtStream stream, uint32_t blocks)
{
    const void* pointers[] = {a, pivots, workspace};
    const int arguments[] = {2, 4, 5};
    const uint64_t bytes[] = {static_cast<uint64_t>(lda) * n * sizeof(*a), static_cast<uint64_t>(n) * sizeof(int),
                              static_cast<uint64_t>(n) * n * sizeof(*workspace)};
    const size_t alignments[] = {alignof(aclFloatComplex), alignof(int), alignof(aclFloatComplex)};
    for (int i = 0; i < 3; ++i)
    {
        auto status = ComplexSolver::PointerArgument(pointers[i], i == 1, OP_NAME, arguments[i], info, 1, stream,
                                                     blocks, bytes[i], alignments[i]);
        if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    }
    // 四视图两两重叠校验（issue #370，对齐实数 LU 族 real_lu::CheckViewOverlaps 口径）：
    // {A(2), pivots(4), workspace(5), devInfo(7)}；与 devInfo 重叠时其区间本身不可信，
    // 不再回写 info、直接返回 INVALID_VALUE（实数族 j==3 同口径）。
    const struct
    {
        const void* data;
        uint64_t bytes;
        int argument;
    } views[] = {{a, static_cast<uint64_t>(lda) * n * sizeof(*a), 2},
                 {pivots, pivots == nullptr ? 0 : static_cast<uint64_t>(n) * sizeof(int), 4},
                 {workspace, static_cast<uint64_t>(n) * n * sizeof(*workspace), 5},
                 {info, sizeof(int), 7}};
    for (int i = 0; i < 4; ++i)
    {
        for (int j = i + 1; j < 4; ++j)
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

aclsolverStatus_t aclsolverCgetri_bufferSize(aclsolverHandle_t handle, int n, aclFloatComplex* A, int lda, int* Lwork)
{
    aclrtStream stream = nullptr;
    uint32_t blocks = 0;
    // 查询入口不消费流（requireStream=false，检视 #665）：未绑定流的 handle 查询
    // workspace 保持可用，与 real_lu 家族 bufferSize 不设空流守卫的口径一致。
    auto status = ComplexSolver::Context(handle, stream, blocks, OP_NAME, false);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    int bad = InvalidShape(n, lda);
    if (bad != 0) return ComplexSolver::Reject(OP_NAME, bad, nullptr, 0, stream, blocks);
    if (Lwork == nullptr) return ComplexSolver::Reject(OP_NAME, 4, nullptr, 0, stream, blocks);
    // A 不参与尺寸推导（既不读内容也不读地址），因此允许传 nullptr（issue #671）：
    // 调用方常在分配 A 之前先查 workspace 尺寸，强制校验 A 会让两段式调用流程在
    // 第一步即失败；与 sgeqrf/sorgqr/sormqr/sgels/xlarft 的 bufferSize 入口口径一致。
    (void)A;
    *Lwork = n * n;
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t aclsolverCgetri(aclsolverHandle_t handle, int n, aclFloatComplex* A, int lda, int* devIpiv,
                                  aclFloatComplex* Workspace, int Lwork, int* devInfo)
{
    aclrtStream stream = nullptr;
    uint32_t blocks = 0;
    auto status = ComplexSolver::Context(handle, stream, blocks, OP_NAME);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    int bad = InvalidShape(n, lda);
    if (bad != 0) return ComplexSolver::Reject(OP_NAME, bad, devInfo, 1, stream, blocks);
    if (Lwork < n * n) return ComplexSolver::Reject(OP_NAME, 6, devInfo, 1, stream, blocks);
    status = ComplexSolver::DeviceSpan(devInfo, static_cast<uint64_t>(1) * sizeof(int), alignof(int), OP_NAME, 7);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    if (n == 0)
    {
        ComplexSolverFillInfo(devInfo, 1, 0, 1, stream);
        return ComplexSolver::LaunchStatus(OP_NAME);
    }
    status = ValidateBuffers(n, lda, A, devIpiv, Workspace, devInfo, stream, blocks);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    ComplexSolverGetri({n, n, lda, n, 1}, A, devIpiv, Workspace, devInfo, false, blocks, stream);
    ComplexSolverCopyInverse(n, lda, Workspace, A, devInfo, blocks, stream);
    return ComplexSolver::CompleteGetri(devIpiv, devInfo, 1, stream, OP_NAME);
}
