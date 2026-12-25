/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclsolver_params.h
 * \brief Read access to the parameter object of the generic (X-prefixed) interfaces.
 */

#ifndef ACLSOLVER_UTILS_PARAMS_H
#define ACLSOLVER_UTILS_PARAMS_H

#include "cann_ops_solver_common.h"

namespace AclsolverParams
{
/**
 * @brief Algorithm that a generic (X-prefixed) routine must use for @p function.
 *
 * A generic routine calls this with the parameter object it received and the routine's own
 * aclsolverFunction_t value. It returns the algorithm stored by aclsolverDnSetAdvOptions, so a routine
 * needs no knowledge of how the object is stored or validated.
 *
 * @param params Parameter object passed to the routine; nullptr selects the default parameters.
 * @param function The calling routine.
 * @return The selected algorithm, or ACLSOLVER_ALG_0 when @p params is nullptr, is not a live object
 *         created by aclsolverDnCreateParams, or @p function is outside its enumeration.
 */
aclsolverAlgMode_t SelectedAlgorithm(aclsolverParams_t params, aclsolverFunction_t function);
}  // namespace AclsolverParams

#endif  // ACLSOLVER_UTILS_PARAMS_H
