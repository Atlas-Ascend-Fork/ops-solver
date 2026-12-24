/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../complex_qr_host.h"

#include <algorithm>
#include <climits>
#include <limits>

#include "../../cholesky/cholesky_span.h"
#include "../../complex_solver_host.h"
#include "../../host_common.h"

namespace
{

aclsolverStatus_t Report(aclrtStream stream, int* info, int error)
{
    if (info)
    {
        ComplexQrInfo(info, -error, stream);
        if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS)
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
    }
    return ACLSOLVER_STATUS_INVALID_VALUE;
}
struct ComplexQrSpan
{
    const void* pointer;
    uint64_t bytes;
    int argument;
};

// 数据缓冲区的设备归属与容量校验（对齐实数五入口 #495 的 QRDeviceSpan 与 #689 的 info 口径）：
// A/tau/B/X/workspace 均按设备地址语义被 kernel 访存，Host 指针或容量不足在 kernel 下发前拒绝。
// 参数序号（不计 handle）与各入口签名一致，当前操作不适用的缓冲为空指针或零足迹、不校验；
// 失败返回参数序号，由 ComplexQrRun 按既有口径回写 -参数序号并返回 INVALID_VALUE。
// 列主序缓冲足迹复用 Cholesky::DataFootprint（cholesky_span.h，#1212 公共实现，口径一致）：
// 真实入口对当前操作不使用的缓冲传 leading dimension 0，列数为 0 时足迹为 0、不参与校验；
// 列数非 0 而 leading dimension 非正、以及乘法溢出按 SIZE_MAX 饱和，交由 DeviceSpan 拒绝。
int CheckDataSpans(const ComplexQrPolicy& policy, const ComplexQrCall& c, void* workspace, uint64_t needed)
{
    const size_t operation = static_cast<size_t>(c.operation);
    // 行依次为 Factor（cgeqrf）/ Generate（cungqr）/ Apply（cunmqr）/ LeastSquares（ccgels），列为 {A, tau, B/C, X}：
    // 列主序逻辑足迹的列数（leading dimension 依次取 lda / 1 / ldb / ldx，0 表示该操作不使用此缓冲）与参数序号。
    const int columns[4][4] = {
        {c.n, std::min(c.m, c.n), 0, 0}, {c.n, c.k, 0, 0}, {c.k, c.k, c.n, 0}, {c.n, 0, c.rhs, c.rhs}};
    static const int ARGUMENT[4][4] = {{3, 5, 0, 0}, {4, 6, 0, 0}, {6, 8, 9, 0}, {4, 0, 6, 8}};
    const ComplexQrSpan spans[] = {{c.a, Cholesky::DataFootprint(columns[operation][0], c.lda), ARGUMENT[operation][0]},
                                   {c.tau, Cholesky::DataFootprint(columns[operation][1], 1), ARGUMENT[operation][1]},
                                   {c.b, Cholesky::DataFootprint(columns[operation][2], c.ldb), ARGUMENT[operation][2]},
                                   {c.x, Cholesky::DataFootprint(columns[operation][3], c.ldx), ARGUMENT[operation][3]},
                                   {workspace, needed, policy.workspaceArgument}};
    for (const ComplexQrSpan& span : spans)
    {
        if (span.pointer && span.bytes &&
            ComplexSolver::DeviceSpan(span.pointer, span.bytes, alignof(aclsolverFloatComplex), policy.op,
                                      span.argument) != ACLSOLVER_STATUS_SUCCESS)
        {
            return span.argument;
        }
    }
    return 0;
}

int CheckExecution(const ComplexQrPolicy& policy, const ComplexQrCall& c, void* workspace, size_t bytes, int* niter)
{
    int error = policy.check(c, false);
    if (!error)
    {
        error = policy.executionCheck(c, nullptr, false);
    }
    size_t needed = 0;
    if (!error && (!policy.workspace(c, needed) || bytes < needed || bytes == SIZE_MAX))
    {
        error = policy.workspaceArgument + 1;
    }
    if (!error && needed && !workspace)
    {
        error = policy.workspaceArgument;
    }
    // 数据缓冲区（A/tau/B/X/workspace）的设备归属校验：空问题不下发 kernel、不访存数据缓冲，跳过。
    if (!error && !policy.empty(c))
    {
        error = CheckDataSpans(policy, c, workspace, needed);
    }

    if (!error)
    {
        error = policy.executionCheck(c, niter, true);
    }
    return error;
}

aclsolverStatus_t ValidateDeviceInput(const ComplexQrPolicy& policy, const ComplexQrCall& c, int* info,
                                      ComplexQrShape shape, aclrtStream stream)
{
    policy.validate(reinterpret_cast<const float*>(c.a), reinterpret_cast<const float*>(c.tau),
                    reinterpret_cast<const float*>(c.b), info, shape, stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    // Required to return INVALID_VALUE for nonfinite Device input, as specified by the task.
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    int deviceInfo = 0;
    if (aclrtMemcpy(&deviceInfo, sizeof(deviceInfo), info, sizeof(deviceInfo), ACL_MEMCPY_DEVICE_TO_HOST) !=
        ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_MAPPING_ERROR;
    }
    if (deviceInfo)
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

bool PrepareHostNiter(int* niter)
{
    if (!niter)
    {
        return true;
    }
    aclrtPtrAttributes attributes{};
    // niter 为 Host 侧标量输出指针，传入 Device 指针时拒绝解引用，防止 Host 侧段错误。
    if (aclrtPointerGetAttributes(niter, &attributes) == ACL_SUCCESS &&
        attributes.location.type == ACL_MEM_LOCATION_TYPE_DEVICE)
    {
        return false;
    }
    *niter = 0;
    return true;
}

aclsolverStatus_t PrepareEntry(const ComplexQrPolicy& policy, aclsolverHandle_t handle, const ComplexQrCall& c,
                               void* workspace, size_t bytes, int* info, int* niter, aclrtStream& stream)
{
    if (!handle)
    {
        return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    }
    // 双段空流守卫（issue #897，对齐 complex_solver_host.h Context 的 #811 口径）：
    // GetStream 失败透传底层错误码，未绑定流的 handle 在消费点拒绝执行，不再静默
    // 改跑默认流。
    const auto streamStatus = ResolveEntryStream(handle, stream);
    if (streamStatus != ACLSOLVER_STATUS_SUCCESS)
    {
        return streamStatus;
    }
    if (const auto soc = ComplexSolver::RequireAscend950(policy.op); soc != ACLSOLVER_STATUS_SUCCESS)
    {
        return soc;
    }
    // info 回写前校验设备范围（issue #689，对齐 cgetrf/cpotrs 既有红线口径）：Report、
    // 空问题路径与 policy.validate/execute 均按设备地址语义写 info，Host 指针或容量不足
    // 会产生设备侧越界写；校验失败直接返回，不下发设备写。
    if (info)
    {
        const auto span = ComplexSolver::DeviceSpan(info, sizeof(int), alignof(int), policy.op, policy.infoArgument);
        if (span != ACLSOLVER_STATUS_SUCCESS)
        {
            return span;
        }
    }
    const int error = CheckExecution(policy, c, workspace, bytes, niter);
    if (!info || error)
    {
        return Report(stream, info, error ? error : policy.infoArgument);
    }
    if (!PrepareHostNiter(niter))
    {
        return Report(stream, info, policy.infoArgument - 1);
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

}  // namespace

aclsolverStatus_t ComplexQrQueryBytes(const ComplexQrPolicy& policy, aclsolverHandle_t handle,
                                      const ComplexQrCall& call, size_t* bytes)
{
    if (!handle)
    {
        return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    }
    // 查询入口与执行入口共享 Ascend950 运行时归属守卫（issue #1146 契约）：非 950 SoC
    // 不访问输入/输出，直接返回 ARCH_MISMATCH，避免 bufferSize 在错误硬件上成功返回。
    if (const auto soc = ComplexSolver::RequireAscend950(policy.op); soc != ACLSOLVER_STATUS_SUCCESS)
    {
        return soc;
    }
    if (!QRHostOutput(bytes) || policy.check(call, true))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    if (!policy.workspace(call, *bytes))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t ComplexQrQuery(const ComplexQrPolicy& policy, aclsolverHandle_t handle, const ComplexQrCall& call,
                                 int* elements)
{
    if (!handle)
    {
        return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    }
    if (const auto soc = ComplexSolver::RequireAscend950(policy.op); soc != ACLSOLVER_STATUS_SUCCESS)
    {
        return soc;
    }
    if (!QRHostOutput(elements))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    size_t bytes = 0;
    const auto status = ComplexQrQueryBytes(policy, handle, call, &bytes);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    if (bytes / sizeof(aclsolverFloatComplex) > INT_MAX)
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    *elements = static_cast<int>(bytes / sizeof(aclsolverFloatComplex));
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t ComplexQrRun(const ComplexQrPolicy& policy, aclsolverHandle_t handle, const ComplexQrCall& c,
                               void* workspace, size_t bytes, int* info, int* niter)
{
    aclrtStream stream = nullptr;
    // 入口清线程陈旧错误（issue #1580）：上一次调用遗留的线程级错误不得经 Peek 误判本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    const auto prepStatus = PrepareEntry(policy, handle, c, workspace, bytes, info, niter, stream);
    if (prepStatus != ACLSOLVER_STATUS_SUCCESS)
    {
        return prepStatus;
    }
    if (policy.empty(c))
    {
        ComplexQrInfo(info, 0, stream);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ACLSOLVER_STATUS_SUCCESS
                                                                        : ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    const ComplexQrShape shape = {c.operation,     uint32_t(c.m),    uint32_t(c.n),     uint32_t(c.k),
                                  uint32_t(c.rhs), uint32_t(c.side), uint32_t(c.trans), uint64_t(c.lda),
                                  uint64_t(c.ldb), uint64_t(c.ldx)};
    const auto validation = ValidateDeviceInput(policy, c, info, shape, stream);
    if (validation != ACLSOLVER_STATUS_SUCCESS)
    {
        return validation;
    }
    policy.execute(reinterpret_cast<float*>(const_cast<aclsolverFloatComplex*>(c.a)),
                   reinterpret_cast<float*>(const_cast<aclsolverFloatComplex*>(c.tau)),
                   reinterpret_cast<float*>(const_cast<aclsolverFloatComplex*>(c.b)), reinterpret_cast<float*>(c.x),
                   static_cast<float*>(workspace), info, shape, stream);
    // Kernel launches are asynchronous; do not report success when enqueueing
    // failed. Device execution errors are still observed by stream synchronization.
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ACLSOLVER_STATUS_SUCCESS
                                                                    : ACLSOLVER_STATUS_EXECUTION_FAILED;
}
