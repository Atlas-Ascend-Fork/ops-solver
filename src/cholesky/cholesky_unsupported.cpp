/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cann_ops_solver.h"

namespace
{
aclsolverStatus_t Unsupported(aclsolverHandle_t handle)
{
    return handle ? ACLSOLVER_STATUS_ARCH_MISMATCH : ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
}

// 复数族空句柄返回 NOT_INITIALIZED（与 docs/zh/cpotrf*.md、cpotrs*.md 及 950 实现一致），
// 区别于实数族的 HANDLE_IS_NULLPTR；非 950 桩与 950 实现在同一调用上应返回同一状态码
aclsolverStatus_t UnsupportedComplex(aclsolverHandle_t handle)
{
    return handle ? ACLSOLVER_STATUS_ARCH_MISMATCH : ACLSOLVER_STATUS_NOT_INITIALIZED;
}
}  // namespace

// Non-950 builds keep the public ABI without accessing device data or outputs.
extern "C"
{
    aclsolverStatus_t aclsolverSpotrf_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t, int, float *, int,
                                                 int *)
    {
        return Unsupported(handle);
    }
    aclsolverStatus_t aclsolverSpotri_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t, int, float *, int,
                                                 int *)
    {
        return Unsupported(handle);
    }
    aclsolverStatus_t aclsolverSpotrf(aclsolverHandle_t handle, aclsolverFillMode_t, int, float *, int, float *, int,
                                      int *)
    {
        return Unsupported(handle);
    }
    aclsolverStatus_t aclsolverSpotri(aclsolverHandle_t handle, aclsolverFillMode_t, int, float *, int, float *, int,
                                      int *)
    {
        return Unsupported(handle);
    }
    aclsolverStatus_t aclsolverSpotrs(aclsolverHandle_t handle, aclsolverFillMode_t, int, int, const float *, int,
                                      float *, int, int *)
    {
        return Unsupported(handle);
    }
    aclsolverStatus_t aclsolverSpotrfBatched(aclsolverHandle_t handle, aclsolverFillMode_t, int, float *[], int, int *,
                                             int)
    {
        return Unsupported(handle);
    }
    aclsolverStatus_t aclsolverSpotrsBatched(aclsolverHandle_t handle, aclsolverFillMode_t, int, int, float *[], int,
                                             float *[], int, int *, int)
    {
        return Unsupported(handle);
    }
    aclsolverStatus_t aclsolverCpotrf_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t, int,
                                                 aclsolverFloatComplex *, int, int *)
    {
        return UnsupportedComplex(handle);
    }
    aclsolverStatus_t aclsolverCpotri_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t, int,
                                                 aclsolverFloatComplex *, int, int *)
    {
        return UnsupportedComplex(handle);
    }
    aclsolverStatus_t aclsolverCpotrf(aclsolverHandle_t handle, aclsolverFillMode_t, int, aclsolverFloatComplex *,
                                      int, aclsolverFloatComplex *, int, int *)
    {
        return UnsupportedComplex(handle);
    }
    aclsolverStatus_t aclsolverCpotri(aclsolverHandle_t handle, aclsolverFillMode_t, int, aclsolverFloatComplex *,
                                      int, aclsolverFloatComplex *, int, int *)
    {
        return UnsupportedComplex(handle);
    }
    aclsolverStatus_t aclsolverCpotrs(aclsolverHandle_t handle, aclsolverFillMode_t, int, int,
                                      const aclsolverFloatComplex *, int, aclsolverFloatComplex *, int, int *)
    {
        return UnsupportedComplex(handle);
    }
    aclsolverStatus_t aclsolverCpotrfBatched(aclsolverHandle_t handle, aclsolverFillMode_t, int,
                                             aclsolverFloatComplex *[], int, int *, int)
    {
        return UnsupportedComplex(handle);
    }
    aclsolverStatus_t aclsolverCpotrsBatched(aclsolverHandle_t handle, aclsolverFillMode_t, int, int,
                                             const aclsolverFloatComplex *const[], int, aclsolverFloatComplex *[], int,
                                             int *, int)
    {
        return UnsupportedComplex(handle);
    }
}
