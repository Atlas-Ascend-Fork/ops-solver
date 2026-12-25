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
#include <optional>
#include "cann_ops_solver_common.h"

struct aclsolverGesvdjInfo
{
    // Unset selects the machine epsilon of the solver's real precision.
    std::optional<double> tolerance;
    int maxSweeps = 100;
    int sortEig = 1;

    // Solver publishes a complete Host snapshot after device results are ready.
    enum class State
    {
        Empty,
        Single,
        Batched
    };
    struct Result
    {
        State state = State::Empty;
        double residual = 0;
        int sweeps = 0;
    } result;
};
