/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <string>

#include "cann_ops_solver.h"

static_assert(ACLSOLVER_MAJOR_VERSION == 0 && ACLSOLVER_MINOR_VERSION == 1 && ACLSOLVER_PATCH_LEVEL == 2);

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        return 1;
    }

    // No aclInit, device selection, or solver handle is required.
    int major = -1;
    int minor = -1;
    int patch = -1;
    if (aclsolverGetProperty(ACLSOLVER_MAJOR_VERSION, &major) != ACLSOLVER_STATUS_SUCCESS ||
        aclsolverGetProperty(ACLSOLVER_MINOR_VERSION, &minor) != ACLSOLVER_STATUS_SUCCESS ||
        aclsolverGetProperty(ACLSOLVER_PATCH_LEVEL, &patch) != ACLSOLVER_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "Version query failed before aclInit\n");
        return 1;
    }
    const auto version = std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
    if (version != argv[1])
    {
        std::fprintf(stderr, "Expected %s, got %s\n", argv[1], version.c_str());
        return 1;
    }

    // 3 is representable by this enum but has no assigned property.
    int sentinel = 7777;
    if (aclsolverGetProperty(static_cast<aclsolverLibraryPropertyType_t>(3), &sentinel) !=
            ACLSOLVER_STATUS_INVALID_VALUE ||
        sentinel != 7777 || aclsolverGetProperty(ACLSOLVER_MAJOR_VERSION, nullptr) != ACLSOLVER_STATUS_INVALID_VALUE)
    {
        std::fprintf(stderr, "Invalid argument handling failed\n");
        return 1;
    }
    if (aclsolverGetProperty(ACLSOLVER_MAJOR_VERSION, &sentinel) != ACLSOLVER_STATUS_SUCCESS || sentinel != major)
    {
        std::fprintf(stderr, "Repeated query failed after an invalid argument\n");
        return 1;
    }
    std::printf("ops-solver %s\n", version.c_str());
    return 0;
}
