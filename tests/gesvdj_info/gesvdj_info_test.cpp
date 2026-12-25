/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cann_ops_solver.h"
#include "gesvdj/aclsolver_gesvdj_info_internal.h"
#include <climits>
#include <cmath>
#include <cstdio>

namespace
{
constexpr auto SUCCESS = ACLSOLVER_STATUS_SUCCESS;
constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;
constexpr auto NULL_HANDLE = ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;

struct Resources
{
    bool initialized = false;
    bool deviceSet = false;
    aclsolverHandle_t handle = nullptr;
    aclrtStream stream = nullptr;
    void* device = nullptr;
    aclsolverGesvdjInfo_t first = nullptr;
    aclsolverGesvdjInfo_t second = nullptr;
};

bool Initialize(Resources& r)
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return false;
    }
    r.initialized = true;
    if (aclrtSetDevice(0) != ACL_SUCCESS)
    {
        return false;
    }
    r.deviceSet = true;
    const char* soc = aclrtGetSocName();
    if (soc != nullptr)
    {
        std::puts(soc);
    }
    return aclsolverCreate(&r.handle) == SUCCESS && r.handle && aclrtCreateStream(&r.stream) == ACL_SUCCESS &&
           r.stream && aclsolverSetStream(r.handle, r.stream) == SUCCESS &&
           aclrtMalloc(&r.device, 64, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS && r.device;
}

bool Release(Resources& r)
{
    bool ok = true;
    if (r.second && r.second != r.first && aclsolverDnDestroyGesvdjInfo(r.second) != SUCCESS)
    {
        ok = false;
    }
    if (r.first && aclsolverDnDestroyGesvdjInfo(r.first) != SUCCESS)
    {
        ok = false;
    }
    if (r.device && aclrtFree(r.device) != ACL_SUCCESS)
    {
        ok = false;
    }
    if (r.handle && aclsolverDestroy(r.handle) != SUCCESS)
    {
        ok = false;
    }
    if (r.stream && aclrtDestroyStream(r.stream) != ACL_SUCCESS)
    {
        ok = false;
    }
    if (r.deviceSet && aclrtResetDevice(0) != ACL_SUCCESS)
    {
        ok = false;
    }
    if (r.initialized && aclFinalize() != ACL_SUCCESS)
    {
        ok = false;
    }
    return ok;
}

bool TestCreate(Resources& r)
{
    if (aclsolverDnCreateGesvdjInfo(nullptr) != INVALID || aclsolverDnDestroyGesvdjInfo(nullptr) != SUCCESS ||
        aclsolverDnCreateGesvdjInfo(&r.first) != SUCCESS || !r.first)
    {
        return false;
    }
    auto existing = r.first;
    if (aclsolverDnCreateGesvdjInfo(&existing) != INVALID || existing != r.first)
    {
        return false;
    }
    return aclsolverDnCreateGesvdjInfo(&r.second) == SUCCESS && r.second && r.second != r.first;
}

bool TestSettings(aclsolverGesvdjInfo_t a, aclsolverGesvdjInfo_t b)
{
    if (aclsolverDnXgesvdjSetTolerance(nullptr, 1) != INVALID || aclsolverDnXgesvdjSetSortEig(nullptr, 1) != INVALID ||
        aclsolverDnXgesvdjSetMaxSweeps(nullptr, 1) != INVALID)
    {
        return false;
    }
    for (int n : {INT_MIN, -1, 0, 1, 2, INT_MAX})
    {
        if (aclsolverDnXgesvdjSetSortEig(a, n) != SUCCESS || a->sortEig != n ||
            aclsolverDnXgesvdjSetMaxSweeps(a, n) != SUCCESS || a->maxSweeps != n)
        {
            return false;
        }
    }
    for (double t : {-1., -0., 0., 1e-7, HUGE_VAL, std::nan("")})
    {
        if (aclsolverDnXgesvdjSetTolerance(a, t) != SUCCESS || !a->tolerance)
        {
            return false;
        }
        if (std::isnan(t) ? !std::isnan(*a->tolerance) : *a->tolerance != t)
        {
            return false;
        }
    }
    return !b->tolerance && b->maxSweeps == 100 && b->sortEig == 1;
}

bool CheckQuery(aclsolverHandle_t handle, aclsolverGesvdjInfo_t info, aclsolverStatus_t expected,
                int expectedSweeps = -777, double expectedResidual = -777.0)
{
    int sweeps = -777;
    double residual = -777.0;
    auto sweepStatus = aclsolverDnXgesvdjGetSweeps(handle, info, &sweeps);
    auto residualStatus = aclsolverDnXgesvdjGetResidual(handle, info, &residual);
    return sweepStatus == expected && residualStatus == expected && sweeps == expectedSweeps &&
           residual == expectedResidual;
}

bool TestInvalidPointers(const Resources& r)
{
    auto h = r.handle;
    auto a = r.first;
    auto dev = r.device;
    bool validDeviceChecks = aclsolverDnCreateGesvdjInfo(static_cast<aclsolverGesvdjInfo_t*>(dev)) == INVALID &&
                             aclsolverDnXgesvdjGetSweeps(h, a, static_cast<int*>(dev)) == INVALID &&
                             aclsolverDnXgesvdjGetResidual(h, a, static_cast<double*>(dev)) == INVALID &&
                             CheckQuery(h, static_cast<aclsolverGesvdjInfo_t>(dev), INVALID) &&
                             CheckQuery(dev, a, INVALID);
    if (!validDeviceChecks)
    {
        return false;
    }
    return CheckQuery(nullptr, a, NULL_HANDLE) && CheckQuery(h, nullptr, INVALID) &&
           aclsolverDnXgesvdjGetResidual(h, a, nullptr) == INVALID &&
           aclsolverDnXgesvdjGetSweeps(h, a, nullptr) == INVALID &&
           aclsolverDnXgesvdjGetResidual(nullptr, nullptr, nullptr) == NULL_HANDLE &&
           aclsolverDnXgesvdjGetSweeps(nullptr, nullptr, nullptr) == NULL_HANDLE;
}

bool TestResults(aclsolverHandle_t h, aclsolverGesvdjInfo_t a, aclsolverGesvdjInfo_t b)
{
    if (!CheckQuery(h, b, SUCCESS, 0, 0.0) || !CheckQuery(h, a, SUCCESS, 0, 0.0) || !CheckQuery(h, a, SUCCESS, 0, 0.0))
    {
        return false;
    }
    std::puts("GesvdjInfo before PASS: sweeps=0 residual=0.0");
    // Inject snapshots until the Jacobi SVD solver publishes them directly.
    a->result = {aclsolverGesvdjInfo::State::Single, 0.25, 5};
    if (aclsolverDnXgesvdjSetTolerance(a, 1e-7) != SUCCESS || aclsolverDnXgesvdjSetMaxSweeps(a, 1) != SUCCESS ||
        aclsolverDnXgesvdjSetSortEig(a, 0) != SUCCESS || !CheckQuery(h, a, SUCCESS, 5, 0.25) ||
        !CheckQuery(h, b, SUCCESS, 0, 0.0))
    {
        return false;
    }
    a->result.state = aclsolverGesvdjInfo::State::Batched;
    if (!CheckQuery(h, a, ACLSOLVER_STATUS_NOT_SUPPORTED) || !CheckQuery(h, b, SUCCESS, 0, 0.0))
    {
        return false;
    }
    a->result = {aclsolverGesvdjInfo::State::Single, 0.125, 1};
    if (!CheckQuery(h, a, SUCCESS, 1, 0.125))
    {
        return false;
    }
    a->result.state = aclsolverGesvdjInfo::State::Empty;
    return CheckQuery(h, a, SUCCESS, 0, 0.0);
}

bool Run(Resources& r)
{
    if (!Initialize(r))
    {
        std::fputs("Device setup failed\n", stderr);
        return false;
    }
    if (!TestCreate(r) || !TestSettings(r.first, r.second))
    {
        std::fputs("Configuration checks failed\n", stderr);
        return false;
    }
    if (!TestInvalidPointers(r))
    {
        std::fputs("Pointer checks failed\n", stderr);
        return false;
    }
    return TestResults(r.handle, r.first, r.second);
}
}  // namespace

int main()
{
    Resources resources;
    bool passed = Run(resources);
    bool released = Release(resources);
    if (!passed || !released)
    {
        std::fprintf(stderr, "GesvdjInfo failed (test=%d, cleanup=%d)\n", passed, released);
        return 1;
    }
    std::puts("GesvdjInfo PASS");
    return 0;
}
