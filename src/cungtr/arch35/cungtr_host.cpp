/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../utils/form_q/host.h"
#include "../kernel/cungtr_launch.h"

extern "C" aclsolverStatus_t aclsolverDnCungtr_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                                          const aclsolverFloatComplex*, int lda,
                                                          const aclsolverFloatComplex*, int* lwork)
{
    return FormQ::Query<aclsolverFloatComplex>(handle, uplo, n, lda, lwork);
}

extern "C" aclsolverStatus_t aclsolverDnCungtr(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
                                               aclsolverFloatComplex* A, int lda, const aclsolverFloatComplex* tau,
                                               aclsolverFloatComplex* work, int lwork, int* devInfo)
{
    return FormQ::Run(handle, uplo, n, A, lda, tau, work, lwork, devInfo, Cungtr::Launch);
}
