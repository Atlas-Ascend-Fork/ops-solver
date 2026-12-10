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
#include "../../utils/host_common.h"

namespace Cholesky
{
// 执行入口入参校验错误码（FactorArg 非零直通；5=workspace 缺失、6=lwork 不足、
// 7=info 缺失）。独立成函数保持 RunInPlace 圈复杂度在阈值内（同 !201 整改口径）；
// FactorArg 非零时立即透传，与原实现的 !arg 短路语义一致。
int InPlaceError(aclsolverFillMode_t uplo, int n, const aclsolverFloatComplex* a, int lda,
                 const aclsolverFloatComplex* work, int lwork, const int* info, bool inverse)
{
    int arg = FactorArg(uplo, n, a, lda);
    if (arg != 0) return arg;
    int required = inverse ? InverseWorkspace(n) : FactorWorkspace(n);
    bool needsWork = inverse ? n > 0 : lwork > 0 || required > 0;
    if (!work && needsWork)
    {
        return 5;
    }
    if (lwork < required)
    {
        return 6;
    }
    if (!info)
    {
        return 7;
    }
    return 0;
}
aclsolverStatus_t RunInPlace(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, aclsolverFloatComplex* a,
                             int lda, aclsolverFloatComplex* work, int lwork, int* info, bool inverse)
{
    // 空句柄优先于 DeviceSpan 校验，避免 handle 为空时误先触发设备指针错误（对齐 Finish/QueryWorkspace 口径）。
    if (!handle)
    {
        return ReportError(ACLSOLVER_STATUS_NOT_INITIALIZED, "Cholesky handle is null");
    }
    int arg = InPlaceError(uplo, n, a, lda, work, lwork, info, inverse);
    // info 回写前校验设备范围（issue #670，对齐实数 spotrfBatched 的 CheckInfoSpan
    // 口径）：Finish 的 InfoKernel 按设备地址语义写 info，Host 指针或容量不足会
    // 产生设备侧越界写；校验失败直接返回，不再下发设备写。
    if (info)
    {
        auto span = ComplexSolver::DeviceSpan(info, sizeof(int), alignof(int),
                                              inverse ? "aclsolverCpotri" : "aclsolverCpotrf", 7);
        if (span != ACLSOLVER_STATUS_SUCCESS)
        {
            return span;
        }
    }
    auto status = Finish(handle, info, arg);
    if (status != ACLSOLVER_STATUS_SUCCESS || n == 0)
    {
        return status;
    }
    // 数据缓冲设备归属与容量校验（issue #1212，对齐复数 QR CheckDataSpans 家族口径）：
    // kernel 按设备地址语义访存 A/work，Host 指针或容量不足（含分配小于 bufferSize 查询值）
    // 在 kernel 下发前拒绝；足迹按列主序逻辑字节计，空指针与零足迹不产生访存、放行。
    // 校验失败原码透传（INVALID_VALUE），不再下发 kernel，info 维持 Finish 既有回写。
    auto span = CheckSingleMatrixSpans(a, n, lda, work, inverse);
    if (span != ACLSOLVER_STATUS_SUCCESS)
    {
        return span;
    }
    aclrtStream stream = nullptr;
    // 双段空流守卫（issue #897，对齐 #811/#665 双段校验口径）：GetStream 失败透传底层
    // 错误码，未绑定流的 handle 在消费点拒绝执行，不再静默改跑默认流。
    status = ResolveEntryStream(handle, stream);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return ReportError(status, status == ACLSOLVER_STATUS_INVALID_VALUE ? "Cholesky handle has no bound stream"
                                                                            : "cannot obtain Cholesky stream");
    }
    if (inverse)
    {
        Inverse(stream, IsUpper(uplo), n, a, lda, work, info);
    }
    else
    {
        Factor(stream, IsUpper(uplo), n, a, nullptr, lda, info, 1, work);
    }
    // Kernel launches are asynchronous; do not report success when enqueueing failed
    // (issue #366，对齐实数 Cholesky LaunchStatus 与 getrs/QR 族口径)。
    return ComplexSolver::LaunchStatus(inverse ? "aclsolverCpotri" : "aclsolverCpotrf");
}
}  // namespace Cholesky

extern "C" aclsolverStatus_t aclsolverCpotrf_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                                        aclsolverFloatComplex* a, int lda, int* lwork)
{
    return Cholesky::QueryWorkspace(handle, uplo, n, a, lda, lwork, false);
}

extern "C" aclsolverStatus_t aclsolverCpotrf(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                             aclsolverFloatComplex* a, int lda, aclsolverFloatComplex* work, int lwork,
                                             int* info)
{
    return Cholesky::RunInPlace(handle, uplo, n, a, lda, work, lwork, info, false);
}
