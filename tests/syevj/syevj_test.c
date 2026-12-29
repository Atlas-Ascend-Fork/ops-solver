/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <stdio.h>

#include "cann_ops_solver.h"

int main(void)
{
    aclsolverSyevjInfo_t info = NULL;
    if (aclsolverDnCreateSyevjInfo(&info) != ACLSOLVER_STATUS_SUCCESS || info == NULL)
    {
        fprintf(stderr, "Failed to create SyevjInfo\n");
        return 1;
    }

    /* Exercise the public C ABI without a device context. A failed query must preserve its output. */
    double residual = -1.0;
    int sweeps = -1;
    int valid = aclsolverDnXsyevjSetTolerance(info, 1e-6) == ACLSOLVER_STATUS_SUCCESS &&
                aclsolverDnXsyevjSetMaxSweeps(info, 20) == ACLSOLVER_STATUS_SUCCESS &&
                aclsolverDnXsyevjSetSortEig(info, 0) == ACLSOLVER_STATUS_SUCCESS &&
                aclsolverDnXsyevjGetResidual(NULL, info, &residual) == ACLSOLVER_STATUS_HANDLE_IS_NULLPTR &&
                aclsolverDnXsyevjGetSweeps(NULL, info, &sweeps) == ACLSOLVER_STATUS_HANDLE_IS_NULLPTR &&
                residual == -1.0 && sweeps == -1;
#ifdef HAVE_SSYEVJ
    int lwork = -1;
    valid = valid &&
            aclsolverDnSsyevj_bufferSize(NULL, ACLSOLVER_EIG_MODE_VECTOR, ACLSOLVER_FILL_MODE_LOWER, 2, NULL, 2, NULL,
                                         &lwork, info) == ACLSOLVER_STATUS_HANDLE_IS_NULLPTR &&
            aclsolverDnSsyevj(NULL, ACLSOLVER_EIG_MODE_NOVECTOR, ACLSOLVER_FILL_MODE_UPPER, 0, NULL, 1, NULL, NULL, 0,
                              NULL, info) == ACLSOLVER_STATUS_HANDLE_IS_NULLPTR &&
            lwork == -1;
#endif
    if (aclsolverDnDestroySyevjInfo(info) != ACLSOLVER_STATUS_SUCCESS || !valid)
    {
        fprintf(stderr, "SyevjInfo C API check failed\n");
        return 1;
    }
    return 0;
}
