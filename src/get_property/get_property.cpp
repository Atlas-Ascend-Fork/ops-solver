/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../utils/aclsolver_version_internal.h"
#include "cann_ops_solver.h"

extern "C" aclsolverStatus_t aclsolverGetProperty(aclsolverLibraryPropertyType_t type, int* value)
{
    if (value == nullptr)
    {
        return ReportVersionError(ACLSOLVER_STATUS_INVALID_VALUE, "property value output is null");
    }

    switch (type)
    {
        case ACLSOLVER_MAJOR_VERSION:
            *value = OPS_SOLVER_VERSION_MAJOR;
            break;
        case ACLSOLVER_MINOR_VERSION:
            *value = OPS_SOLVER_VERSION_MINOR;
            break;
        case ACLSOLVER_PATCH_LEVEL:
            *value = OPS_SOLVER_VERSION_PATCH;
            break;
        default:
            return ReportVersionError(ACLSOLVER_STATUS_INVALID_VALUE, "unsupported library property type");
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
