/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../sgebrd/arch35/bidiagonal_host.h"
void cungbr_kernel_do(void* stream, GM_ADDR a, GM_ADDR tau, GM_ADDR info, int m, int n, int ld, int k, int right);
aclsolverStatus_t aclsolverDnCungbr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n, int k,
                                               const aclsolverFloatComplex* A, int lda,
                                               const aclsolverFloatComplex* tau, int* lwork)
{
    auto status =
        BidiagonalHost::Run(handle, true, lwork, 0, nullptr,
                            [&](bool execute, aclrtStream stream)
                            {
                                return BidiagonalHost::Generate<aclsolverFloatComplex>(
                                    execute, side, m, n, k, nullptr, lda, tau, nullptr, stream, cungbr_kernel_do);
                            });
    if (status == ACLSOLVER_STATUS_SUCCESS) *lwork = 0;
    return status;
}
aclsolverStatus_t aclsolverDnCungbr(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n, int k,
                                    aclsolverFloatComplex* A, int lda, const aclsolverFloatComplex* tau,
                                    aclsolverFloatComplex* work, int lwork, int* devInfo)
{
    return BidiagonalHost::Run(handle, false, nullptr, lwork, devInfo,
                               [&](bool execute, aclrtStream stream)
                               {
                                   return BidiagonalHost::Generate<aclsolverFloatComplex>(
                                       execute, side, m, n, k, A, lda, tau, devInfo, stream, cungbr_kernel_do);
                               });
}
