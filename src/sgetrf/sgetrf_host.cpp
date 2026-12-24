/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../utils/real_lu_common.h"
#include "tiling/platform/platform_ascendc.h"

extern "C" int real_lu_vector_cores()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    return platform == nullptr ? 1 : std::max(1, static_cast<int>(platform->GetCoreNumAiv()));
}
extern "C" int real_lu_cube_cores()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    return platform == nullptr ? 1 : std::max(1, static_cast<int>(platform->GetCoreNumAic()));
}

aclsolverStatus_t aclsolverSgetrf_bufferSize(aclsolverHandle_t handle, int m, int n, float *A, int lda, int *Lwork)
{
    if (handle == nullptr)
    {
        return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    }
    // 瘦板路径（real_lu::ThinFactor）列装载/回写把行间隙字节 (lda - m) * 4 直填
    // DataCopyExtParams 间隙字段，硬件描述符按 16 位截断（对齐 sgetrs_host.cpp 的先例
    // 口径，issue #953）：lda - m > 16383 时间隙回绕静默算错，bufferSize 与 exec 同步拒绝。
    // m > 8192 仅在命中 legacy 分块谓词（real_lu::BlockedFactorLegacy，n >= 64）时放行
    // （issue #685）：向量核缓冲写入上限 8192 行（sgetrf_kernel.cpp），瘦板/向量形状继续拒绝。
    // 与文档 / UT / adapter 守卫三方同口径（issue #1467），950 tall 分支不参与大 m 入口放行。
    // 放行的分块形状还需满足分块链各 kernel 的 m 线性常驻 UB 容量上界
    // （real_lu::BlockedCapacityFits，issue #1493）：kernel 侧 pack/panel/unpack 缓冲
    // 随 m 线性增长，超限时设备侧 InitBuffer 失败而 host 异步返回 SUCCESS——
    // bufferSize/exec 两入口同步拒绝，避免异步失败无指向。
    if (m < 0 || (m > 8192 && (!real_lu::BlockedFactorLegacy(m, n) || !real_lu::BlockedCapacityFits(m, n))) || n < 0 ||
        lda < std::max(1, m) || (real_lu::ThinFactor(m, n) && lda - m > 16383) || Lwork == nullptr ||
        real_lu::Device(Lwork) || (A != nullptr && !real_lu::Device(A)))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    int size = real_lu::FactorWorkspace(m, n);
    if (size < 0)
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    *Lwork = m == 0 || n == 0 ? 0 : size;
    return ACLSOLVER_STATUS_SUCCESS;
}

namespace
{
int FactorArgument(int m, int n, float *a, int lda, float *workspace, int *piv, int *info)
{
    // 与 bufferSize 同款：m > 8192 仅放行 BlockedFactorLegacy 分块路径且需满足
    // 分块链 UB 容量上界（issue #685/#1467/#1493）。
    if (m < 0 || (m > 8192 && (!real_lu::BlockedFactorLegacy(m, n) || !real_lu::BlockedCapacityFits(m, n))))
    {
        return 1;
    }
    if (n < 0 || real_lu::FactorWorkspace(m, n) < 0)
    {
        return 2;
    }
    if (m > 0 && n > 0 && !real_lu::Device(a))
    {
        return 3;
    }
    // 与 bufferSize 同款：瘦板路径行间隙 (lda - m) * 4 超 16 位字段回绕（issue #953）
    if (lda < std::max(1, m) || (real_lu::ThinFactor(m, n) && lda - m > 16383))
    {
        return 4;
    }
    if (m > 0 && n > 0 && !real_lu::Device(workspace))
    {
        return 5;
    }
    if (piv != nullptr && !real_lu::Device(piv))
    {
        return 6;
    }
    return real_lu::Device(info) ? 0 : 7;
}
aclsolverStatus_t LaunchFactor(aclsolverHandle_t handle, int m, int n, float *a, int lda, float *workspace, int *piv,
                               int *info)
{
    if (real_lu::ThinFactor(m, n))
    {
        real_lu_thin_factor_do(a, workspace, m, n, lda, piv, info, real_lu::Stream(handle));
    }
    else if (real_lu::BlockedFactor(m, n))
    {
        if (real_lu_blocked_factor_do(a, workspace, piv, info, m, n, lda, real_lu::Stream(handle)) != 0)
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
    }
    else
    {
        real_lu_factor_do(a, m, n, lda, piv, info, real_lu::Stream(handle));
    }
    return real_lu::Launched();
}
}  // namespace

aclsolverStatus_t aclsolverSgetrf(aclsolverHandle_t handle, int m, int n, float *A, int lda, float *Workspace,
                                  int *devIpiv, int *devInfo)
{
    // handle 判空对齐 950 家族契约；空流守卫（issue #811，检视 #665）：经共享
    // GuardStream 显式区分未绑定流与流查询失败，绑定空流或未绑定流的 handle
    // 静默改跑默认流会破坏调用方流语义，在消费点拒绝执行。
    aclrtStream stream = nullptr;
    const aclsolverStatus_t guard = real_lu::GuardStream(handle, stream);
    if (guard != ACLSOLVER_STATUS_SUCCESS) return guard;
    // 入口清线程陈旧错误（issue #1580）：上一次调用遗留的线程级错误不得经 Peek 误判本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    int arg = FactorArgument(m, n, A, lda, Workspace, devIpiv, devInfo);
    if (arg)
    {
        return real_lu::Invalid(handle, devInfo, 1, arg);
    }
    if (m == 0 || n == 0)
    {
        return real_lu::EmptyInfo(handle, devInfo, 1);
    }
    auto status =
        real_lu::CheckSingle(handle, m, n, A, lda, devIpiv, Workspace, real_lu::FactorWorkspace(m, n), devInfo, false);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    status = real_lu::CheckFinite(handle, A, m, n, lda, 1, false, devInfo, 3);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    return LaunchFactor(handle, m, n, A, lda, Workspace, devIpiv, devInfo);
}
