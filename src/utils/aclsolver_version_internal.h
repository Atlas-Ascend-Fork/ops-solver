/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "aclsolver_logger.h"
#include "assert.h"

// Version queries can run before aclInit, without linking the handle or workspace APIs.
inline aclsolverStatus_t ReportVersionError(aclsolverStatus_t status, const char* message)
{
    AclsolverLogger::Reject("aclsolver", message);
    SOLVER_ECHECK(status == ACLSOLVER_STATUS_SUCCESS, message, status);
    return status;
}
