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

extern "C" aclsolverStatus_t aclsolverCpotrsBatched(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
                                                    const aclsolverFloatComplex* const aarray[], int lda,
                                                    aclsolverFloatComplex* barray[], int ldb, int* info, int batch)
{
    // 空句柄优先于 DeviceSpan 校验，避免 handle 为空时误先触发设备指针错误（对齐 Finish/QueryWorkspace 口径）。
    if (!handle)
    {
        return Cholesky::ReportError(ACLSOLVER_STATUS_NOT_INITIALIZED, "Cholesky handle is null");
    }
    int arg = Cholesky::SolveArg(uplo, n, nrhs, aarray, lda, barray, ldb, batch == 0);
    if (!arg && n > 0 && batch > 0 && nrhs != 1)
    {
        arg = 3;
    }
    if (!arg && !info)
    {
        arg = 8;
    }
    if (!arg && (batch < 0 || batch > Cholesky::MAX_BATCH))
    {
        arg = 9;
    }
    // info 回写前校验设备范围（issue #670，口径见 cholesky_span.h CheckInfoTableSpan 说明）：
    // Finish 预写 info[0]，batch>0 时后续 Solve 错误/成功路径按 batch 全量写 info；
    // Host 指针或容量不足会产生设备侧越界写，校验失败直接返回。
    auto span = Cholesky::CheckInfoTableSpan(info, batch, "aclsolverCpotrsBatched", 8);
    if (span != ACLSOLVER_STATUS_SUCCESS)
    {
        return span;
    }
    auto status = Cholesky::Finish(handle, info, arg);
    if (status != ACLSOLVER_STATUS_SUCCESS || n == 0 || batch == 0)
    {
        return status;
    }
    aclrtStream stream = nullptr;
    // 指针表防御校验（issue #1212，口径见 cholesky_span.h CheckBatchedSpans 说明）：先取流，
    // kernel 把 Aarray/Barray 当 uint64_t 设备地址表读取，Host 指针表/容量不足在下载层拒绝，
    // 元素矩阵容量不足按列主序逻辑足迹在容量层拒绝；空槽维持现状放行（Device 侧按 info
    // 负值语义逐矩阵回写）。校验失败不再进入 kernel，info 维持 Finish 既有回写。
    const Cholesky::BatchedPointerView views[] = {{aarray, 4, Cholesky::DataFootprint(n, lda)},
                                                  {barray, 6, Cholesky::DataFootprint(nrhs, ldb)}};
    status = Cholesky::CheckBatchedSpans(handle, stream, views, 2, batch, "aclsolverCpotrsBatched");
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    aclsolverFloatComplex* work = nullptr;
    size_t bytes =
        static_cast<size_t>(Cholesky::SolveWorkspace(n, nrhs, batch)) * sizeof(aclsolverFloatComplex) * batch;
    status = Cholesky::AcquireScratch(handle, &stream, bytes, &work);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    Cholesky::Solve(stream, Cholesky::IsUpper(uplo), n, nrhs, nullptr, aarray, lda, nullptr, barray, ldb, batch, work);
    // Kernel launches are asynchronous; do not report success when enqueueing failed
    // (issue #366，对齐实数 Cholesky LaunchStatus 与 getrs/QR 族口径)。
    return ComplexSolver::LaunchStatus("aclsolverCpotrsBatched");
}
