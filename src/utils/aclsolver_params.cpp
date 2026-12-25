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
 * \file aclsolver_params.cpp
 * \brief aclsolver parameter object of the generic (X-prefixed) interfaces.
 */

#include "aclsolver_params.h"

#include <mutex>
#include <new>
#include <set>
#include <string>

#include "aclsolver_logger.h"
#include "cann_ops_solver.h"

namespace
{
constexpr int FUNCTION_COUNT = ACLSOLVER_FUNC_GEEV + 1;
constexpr const char* UNKNOWN_PARAMS = "params was not created by aclsolverDnCreateParams or was already destroyed";

// The object records the algorithm selected for each routine through aclsolverDnSetAdvOptions; generic
// routines read it with AclsolverParams::SelectedAlgorithm.
struct SolverParams
{
    aclsolverAlgMode_t algorithms[FUNCTION_COUNT];
};

static_assert(ACLSOLVER_ALG_0 == 0, "a value-initialized object must select the default algorithm");

// The routine and algorithm combinations accepted by aclsolverDnSetAdvOptions. Any other combination
// is a wrong combination and is rejected with INVALID_VALUE.
bool IsSupportedCombination(aclsolverFunction_t function, aclsolverAlgMode_t algo)
{
    const bool alg0OrAlg1 = (algo == ACLSOLVER_ALG_0 || algo == ACLSOLVER_ALG_1);
    switch (function)
    {
        case ACLSOLVER_FUNC_GETRF:
        case ACLSOLVER_FUNC_SYEVBATCHED:
        case ACLSOLVER_FUNC_GESVD:
        case ACLSOLVER_FUNC_GEEV:
            return alg0OrAlg1;
        case ACLSOLVER_FUNC_SYEVD:
            return alg0OrAlg1 || algo == ACLSOLVER_ALG_2;
        case ACLSOLVER_FUNC_POTRF:
        case ACLSOLVER_FUNC_GEQRF:
            return algo == ACLSOLVER_ALG_0;
        default:
            return false;
    }
}

std::mutex& RegistryMutex()
{
    static std::mutex mutex;
    return mutex;
}

// Every object returned by aclsolverDnCreateParams is registered. Destroy and configure consult the
// registry under the same lock before touching the pointer, so a pointer that was never created or
// was already destroyed is rejected instead of freed or written through.
std::set<void*>& Registry()
{
    static std::set<void*> objects;
    return objects;
}

// params is a host output: an address in Device memory is rejected instead of being dereferenced.
// This is a copy of the helper in aclsolver_auxiliary.cpp, which existing host tests extract by text
// from that file and therefore cannot share it.
bool PointsToDeviceMemory(const void* pointer)
{
    if (pointer == nullptr)
    {
        return false;
    }
    aclrtPtrAttributes attributes{};
    return aclrtPointerGetAttributes(pointer, &attributes) == ACL_SUCCESS &&
           attributes.location.type == ACL_MEM_LOCATION_TYPE_DEVICE;
}

using AclsolverLogger::Reject;
using AclsolverLogger::Trace;
}  // namespace

extern "C"
{
    aclsolverStatus_t aclsolverDnCreateParams(aclsolverParams_t* params)
    {
        if (params == nullptr)
        {
            Reject("aclsolverDnCreateParams", "params is null");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        if (PointsToDeviceMemory(params))
        {
            Reject("aclsolverDnCreateParams", "params points to Device memory");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        auto* object = new (std::nothrow) SolverParams();
        if (object == nullptr)
        {
            Reject("aclsolverDnCreateParams", "memory allocation failed");
            return ACLSOLVER_STATUS_ALLOC_FAILED;
        }
        bool registered = false;
        {
            std::lock_guard<std::mutex> guard(RegistryMutex());
            try
            {
                registered = Registry().insert(object).second;
            }
            catch (...)
            {
                // Allocation failures of any kind keep the status code path; nothing may escape the
                // C entry point.
            }
            if (!registered)
            {
                delete object;
            }
        }
        // Logging runs a user callback, so it must happen after the registry lock is released.
        if (!registered)
        {
            Reject("aclsolverDnCreateParams", "memory allocation failed");
            return ACLSOLVER_STATUS_ALLOC_FAILED;
        }
        // The previous content of *params is overwritten.
        *params = object;
        Trace("aclsolverDnCreateParams", "created");
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnDestroyParams(aclsolverParams_t params)
    {
        if (params == nullptr)
        {
            Reject("aclsolverDnDestroyParams", "params is null");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        bool destroyed = false;
        {
            std::lock_guard<std::mutex> guard(RegistryMutex());
            if (Registry().erase(params) != 0)
            {
                delete static_cast<SolverParams*>(params);
                destroyed = true;
            }
        }
        if (!destroyed)
        {
            Reject("aclsolverDnDestroyParams", UNKNOWN_PARAMS);
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        Trace("aclsolverDnDestroyParams", "destroyed");
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnSetAdvOptions(aclsolverParams_t params, aclsolverFunction_t function,
                                               aclsolverAlgMode_t algo)
    {
        if (params == nullptr)
        {
            Reject("aclsolverDnSetAdvOptions", "params is null");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        if (!IsSupportedCombination(function, algo))
        {
            Reject("aclsolverDnSetAdvOptions", "wrong combination of function and algo");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        bool stored = false;
        {
            std::lock_guard<std::mutex> guard(RegistryMutex());
            if (Registry().count(params) != 0)
            {
                static_cast<SolverParams*>(params)->algorithms[function] = algo;
                stored = true;
            }
        }
        if (!stored)
        {
            Reject("aclsolverDnSetAdvOptions", UNKNOWN_PARAMS);
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        const std::string detail = "function=" + std::to_string(static_cast<int>(function)) +
                                   " algo=" + std::to_string(static_cast<int>(algo));
        Trace("aclsolverDnSetAdvOptions", detail.c_str());
        return ACLSOLVER_STATUS_SUCCESS;
    }
}  // extern "C"

namespace AclsolverParams
{
aclsolverAlgMode_t SelectedAlgorithm(aclsolverParams_t params, aclsolverFunction_t function)
{
    // nullptr selects the default parameters.
    if (params == nullptr || function < ACLSOLVER_FUNC_GETRF || function > ACLSOLVER_FUNC_GEEV)
    {
        return ACLSOLVER_ALG_0;
    }
    std::lock_guard<std::mutex> guard(RegistryMutex());
    if (Registry().count(params) == 0)
    {
        return ACLSOLVER_ALG_0;
    }
    return static_cast<SolverParams*>(params)->algorithms[function];
}
}  // namespace AclsolverParams
