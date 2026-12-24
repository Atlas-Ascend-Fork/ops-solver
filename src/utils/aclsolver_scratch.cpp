/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <new>

#include "aclsolver_handle_internal.h"
#include "aclsolver_logger.h"
#include "assert.h"
#include "cholesky/cholesky.h"

namespace Cholesky
{
aclsolverStatus_t ReportError(aclsolverStatus_t status, const char* message)
{
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "aclsolver", message);
    }
    SOLVER_ECHECK(status == ACLSOLVER_STATUS_SUCCESS, message, status);
    return status;
}

namespace
{
aclsolverStatus_t AllocateScratch(std::vector<_aclsolver_handle::Scratch>& scratch, aclrtStream stream, size_t capacity,
                                  aclsolverFloatComplex** work)
{
    void* ptr = nullptr;
    if (aclrtMalloc(&ptr, capacity, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return ReportError(ACLSOLVER_STATUS_ALLOC_FAILED, "Cholesky scratch allocation failed");
    }
    try
    {
        scratch.push_back({ptr, capacity, stream});
    }
    catch (const std::bad_alloc&)
    {
        aclrtFree(ptr);
        return ReportError(ACLSOLVER_STATUS_ALLOC_FAILED, "Cholesky scratch allocation failed");
    }
    *work = static_cast<aclsolverFloatComplex*>(ptr);
    return ACLSOLVER_STATUS_SUCCESS;
}
}  // namespace

aclsolverStatus_t ReleaseScratchForGrowth(std::vector<_aclsolver_handle::Scratch>& scratch,
                                          std::vector<_aclsolver_handle::Scratch>::reverse_iterator it,
                                          aclrtStream stream)
{
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return ReportError(ACLSOLVER_STATUS_EXECUTION_FAILED,
                           "cannot synchronize Cholesky stream before scratch growth");
    }
    if (aclrtFree(it->ptr) != ACL_SUCCESS)
    {
        return ReportError(ACLSOLVER_STATUS_EXECUTION_FAILED, "cannot release Cholesky scratch before growth");
    }
    scratch.erase(std::next(it).base());
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t AcquireScratch(aclsolverHandle_t handle, aclrtStream* stream, size_t bytes,
                                 aclsolverFloatComplex** work)
{
    if (!handle || !stream || !work)
    {
        return ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "invalid Cholesky scratch argument");
    }
    *work = nullptr;
    auto status = aclsolverGetStream(handle, stream);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return ReportError(status, "cannot get Cholesky stream");
    }
    // 空流守卫（issue #811/#897 口径）：未绑定流的 handle 继续执行会在默认流上运行，破坏调用方的
    // 流语义。AcquireScratch 是复数批量分解/求解入口取得 stream 的唯一位置，在此统一拒绝。
    // 守卫必须先于下面的零工作区早退：aclsolverCpotrfBatched 在 n<=32（或 batchSize>=16 且 n<=64）
    // 时 bytes 为 0，若先早退，未绑定流的 handle 会拿到 SUCCESS 并把 kernel 发到默认流上。
    if (*stream == nullptr)
    {
        return ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "Cholesky handle has no bound stream");
    }
    if (!bytes)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    auto& scratch = reinterpret_cast<_aclsolver_handle*>(handle)->choleskyScratch;
    size_t capacity = bytes;
    for (auto it = scratch.rbegin(); it != scratch.rend(); ++it)
    {
        if (it->stream != *stream)
        {
            continue;
        }
        if (it->bytes >= bytes)
        {
            *work = static_cast<aclsolverFloatComplex*>(it->ptr);
        }
        else
        {
            capacity = bytes > 2 * it->bytes ? bytes : 2 * it->bytes;
            // 扩容后旧块若不释放，会随每次变长请求按流累积驻留设备内存（issue #323）。
            // 旧块上的在途任务可能仍未完成，先同步该流再释放，避免设备侧 UAF；
            // 同步或释放失败时按执行失败上报，旧块保留在句柄内交由销毁统一回收。
            auto releaseStatus = ReleaseScratchForGrowth(scratch, it, *stream);
            if (releaseStatus != ACLSOLVER_STATUS_SUCCESS)
            {
                return releaseStatus;
            }
        }
        break;
    }
    if (*work)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    return AllocateScratch(scratch, *stream, capacity, work);
}
}  // namespace Cholesky
