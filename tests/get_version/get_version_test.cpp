/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <climits>
#include <cstdio>
#include <cstdlib>

#include "cann_ops_solver.h"

int main(int argc, char** argv)
{
    if (argc != 2 || aclsolverGetVersion(nullptr) != ACLSOLVER_STATUS_INVALID_VALUE)
    {
        return 1;
    }

    // Compare the loaded library against the version from this build before aclInit.
    const long long expected = std::strtoll(argv[1], nullptr, 10);
    for (int i = 0; i < 2; ++i)
    {
        int actual = -1;
        const auto status = aclsolverGetVersion(&actual);
        if (expected > INT_MAX)
        {
            if (status != ACLSOLVER_STATUS_INTERNAL_ERROR || actual != -1)
            {
                return 1;
            }
        }
        else if (status != ACLSOLVER_STATUS_SUCCESS || actual != expected)
        {
            std::fprintf(stderr, "Expected version %lld, got %d (status %d)\n", expected, actual, status);
            return 1;
        }
    }
    return 0;
}
