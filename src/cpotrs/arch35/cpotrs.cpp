/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../utils/cholesky/cholesky.h"
#include "../../utils/cholesky/cholesky_span.h"
#include "../../utils/complex_solver_host.h"

extern "C" aclsolverStatus_t aclsolverCpotrs(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
                                             const aclsolverFloatComplex* a, int lda, aclsolverFloatComplex* b, int ldb,
                                             int* info)
{
    // 空句柄优先于 DeviceSpan 校验，避免 handle 为空时误先触发设备指针错误（对齐 Finish/QueryWorkspace 口径）。
    if (!handle)
    {
        return Cholesky::ReportError(ACLSOLVER_STATUS_NOT_INITIALIZED, "Cholesky handle is null");
    }
    int arg = Cholesky::SolveArg(uplo, n, nrhs, a, lda, b, ldb);
    if (!arg && !info)
    {
        arg = 8;
    }
    // info 回写前校验设备范围（issue #670，对齐实数 spotrfBatched 的 CheckInfoSpan
    // 口径）：Finish 的 InfoKernel 按设备地址语义写 info，Host 指针或容量不足会
    // 产生设备侧越界写；校验失败直接返回，不再下发设备写。
    if (info)
    {
        auto span = ComplexSolver::DeviceSpan(info, sizeof(int), alignof(int), "aclsolverCpotrs", 8);
        if (span != ACLSOLVER_STATUS_SUCCESS)
        {
            return span;
        }
    }
    auto status = Cholesky::Finish(handle, info, arg);
    if (status != ACLSOLVER_STATUS_SUCCESS || n == 0 || nrhs == 0)
    {
        return status;
    }
    // 数据缓冲设备归属与容量校验（issue #1212，对齐复数 QR CheckDataSpans 家族口径）：
    // kernel 按设备地址语义访存 A/B，Host 指针或容量不足在 kernel 下发前拒绝；足迹按
    // 列主序逻辑字节计（A 为 n 列×lda 行、B 为 nrhs 列×ldb 行），校验失败原码透传
    // （INVALID_VALUE），不再下发 kernel，info 维持 Finish 既有回写。
    auto spanA = Cholesky::CheckDataSpan(a, Cholesky::DataFootprint(n, lda), "aclsolverCpotrs", 4);
    if (spanA != ACLSOLVER_STATUS_SUCCESS)
    {
        return spanA;
    }
    auto spanB = Cholesky::CheckDataSpan(b, Cholesky::DataFootprint(nrhs, ldb), "aclsolverCpotrs", 6);
    if (spanB != ACLSOLVER_STATUS_SUCCESS)
    {
        return spanB;
    }
    aclrtStream stream = nullptr;
    aclsolverFloatComplex* work = nullptr;
    size_t bytes = static_cast<size_t>(Cholesky::SolveWorkspace(n, nrhs)) * sizeof(aclsolverFloatComplex);
    status = Cholesky::AcquireScratch(handle, &stream, bytes, &work);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    Cholesky::Solve(stream, Cholesky::IsUpper(uplo), n, nrhs, a, nullptr, lda, b, nullptr, ldb, 1, work);
    // Kernel launches are asynchronous; do not report success when enqueueing failed
    // (issue #366，对齐实数 Cholesky LaunchStatus 与 getrs/QR 族口径)。
    return ComplexSolver::LaunchStatus("aclsolverCpotrs");
}
