/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <new>
#include <stdexcept>

#include "cann_ops_solver.h"
#include "src/utils/jacobi/syevj_info_internal.h"

static bool failAllocation = false;

void* operator new(std::size_t size, const std::nothrow_t&) noexcept
{
    return failAllocation ? nullptr : ::operator new(size);
}

namespace
{
void Require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void CheckQueries(aclsolverHandle_t handle, aclsolverSyevjInfo_t info, aclsolverStatus_t expected,
                  double expectedResidual = -1.0, int expectedSweeps = -1)
{
    double residual = -1.0;
    int sweeps = -1;
    Require(aclsolverDnXsyevjGetResidual(handle, info, &residual) == expected, "unexpected GetResidual status");
    Require(aclsolverDnXsyevjGetSweeps(handle, info, &sweeps) == expected, "unexpected GetSweeps status");
    Require(residual == expectedResidual && sweeps == expectedSweeps, "unexpected Jacobi query outputs");
}

void CheckInvalidPointers(aclsolverHandle_t handle, aclsolverSyevjInfo_t info)
{
    CheckQueries(nullptr, info, ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    CheckQueries(handle, nullptr, ACLSOLVER_STATUS_INVALID_VALUE);
    Require(aclsolverDnXsyevjGetResidual(handle, info, nullptr) == ACLSOLVER_STATUS_INVALID_VALUE,
            "GetResidual accepted a null output");
    Require(aclsolverDnXsyevjGetSweeps(handle, info, nullptr) == ACLSOLVER_STATUS_INVALID_VALUE,
            "GetSweeps accepted a null output");

    double residual = -1.0;
    int sweeps = -1;
    devicePointer = &residual;
    Require(aclsolverDnXsyevjGetResidual(handle, info, &residual) == ACLSOLVER_STATUS_INVALID_VALUE,
            "GetResidual accepted a device output");
    devicePointer = &sweeps;
    Require(aclsolverDnXsyevjGetSweeps(handle, info, &sweeps) == ACLSOLVER_STATUS_INVALID_VALUE,
            "GetSweeps accepted a device output");
    Require(residual == -1.0 && sweeps == -1, "failed queries modified device outputs");

    devicePointer = handle;
    CheckQueries(handle, info, ACLSOLVER_STATUS_INVALID_VALUE);
    devicePointer = info;
    for (aclsolverSyevjInfo_t invalid : {aclsolverSyevjInfo_t{}, info})
    {
        Require(aclsolverDnXsyevjSetMaxSweeps(invalid, 9) == ACLSOLVER_STATUS_INVALID_VALUE,
                "SetMaxSweeps accepted invalid info");
        Require(aclsolverDnXsyevjSetTolerance(invalid, 0.1) == ACLSOLVER_STATUS_INVALID_VALUE,
                "SetTolerance accepted invalid info");
        Require(aclsolverDnXsyevjSetSortEig(invalid, 0) == ACLSOLVER_STATUS_INVALID_VALUE,
                "SetSortEig accepted invalid info");
        CheckQueries(handle, invalid, ACLSOLVER_STATUS_INVALID_VALUE);
        Require(aclsolverDnDestroySyevjInfo(invalid) == ACLSOLVER_STATUS_INVALID_VALUE,
                "DestroySyevjInfo accepted invalid info");
    }
    devicePointer = nullptr;
}

void CheckSyevjInfo()
{
    aclsolverSyevjInfo_t info = nullptr;
    Require(aclsolverDnCreateSyevjInfo(nullptr) == ACLSOLVER_STATUS_INVALID_VALUE, "create accepted a null output");
    devicePointer = &info;
    Require(aclsolverDnCreateSyevjInfo(&info) == ACLSOLVER_STATUS_INVALID_VALUE, "create accepted a device output");
    devicePointer = nullptr;
    failAllocation = true;
    const auto allocationStatus = aclsolverDnCreateSyevjInfo(&info);
    failAllocation = false;
    Require(allocationStatus == ACLSOLVER_STATUS_ALLOC_FAILED && info == nullptr,
            "unexpected allocation failure result");
    Require(aclsolverDnCreateSyevjInfo(&info) == ACLSOLVER_STATUS_SUCCESS && info != nullptr, "create info failed");
    const auto original = info;
    Require(aclsolverDnCreateSyevjInfo(&info) == ACLSOLVER_STATUS_INVALID_VALUE && info == original,
            "create failed to preserve an occupied output");
    Require(info->maxSweeps == 100 && info->tolerance == 0.0 && info->sortEig, "incorrect Jacobi defaults");

    aclsolverHandle_t handle = nullptr;
    Require(aclsolverCreate(&handle) == ACLSOLVER_STATUS_SUCCESS, "create solver handle failed");
    int stream = 0;
    Require(aclsolverSetStream(handle, &stream) == ACLSOLVER_STATUS_SUCCESS, "set stream failed");
    Require(aclsolverDnXsyevjSetMaxSweeps(info, 17) == ACLSOLVER_STATUS_SUCCESS, "set sweep limit failed");
    Require(aclsolverDnXsyevjSetMaxSweeps(info, 0) == ACLSOLVER_STATUS_INVALID_VALUE, "accepted a zero sweep limit");
    Require(aclsolverDnXsyevjSetMaxSweeps(info, -1) == ACLSOLVER_STATUS_INVALID_VALUE,
            "accepted a negative sweep limit");
    Require(aclsolverDnXsyevjSetTolerance(info, 1e-12) == ACLSOLVER_STATUS_SUCCESS, "set tolerance failed");
    Require(aclsolverDnXsyevjSetSortEig(info, 0) == ACLSOLVER_STATUS_SUCCESS && !info->sortEig,
            "disable sorting failed");
    Require(aclsolverDnXsyevjSetSortEig(info, -1) == ACLSOLVER_STATUS_SUCCESS && info->sortEig,
            "enable sorting failed");
    CheckQueries(handle, info, ACLSOLVER_STATUS_INTERNAL_ERROR);

    // Exercise the same result handoff used by a solver, including reuse across execution modes.
    info->RecordResult(2.5e-14, 6);
    CheckInvalidPointers(handle, info);
    Require(info->maxSweeps == 17 && info->tolerance == 1e-12 && info->sortEig, "invalid calls changed settings");
    CheckQueries(handle, info, ACLSOLVER_STATUS_SUCCESS, 2.5e-14, 6);
    aclsolverSyevjInfo_t other = nullptr;
    Require(aclsolverDnCreateSyevjInfo(&other) == ACLSOLVER_STATUS_SUCCESS, "create second info failed");
    CheckQueries(handle, other, ACLSOLVER_STATUS_INTERNAL_ERROR);
    Require(aclsolverDnDestroySyevjInfo(other) == ACLSOLVER_STATUS_SUCCESS, "destroy second info failed");
    info->RecordBatched();
    CheckQueries(handle, info, ACLSOLVER_STATUS_NOT_SUPPORTED);
    info->RecordResult(0.0, 0);
    CheckQueries(handle, info, ACLSOLVER_STATUS_SUCCESS, 0.0, 0);
    Require(aclsolverDnDestroySyevjInfo(info) == ACLSOLVER_STATUS_SUCCESS, "destroy info failed");
    Require(aclsolverDestroy(handle) == ACLSOLVER_STATUS_SUCCESS, "destroy solver handle failed");
}
}  // namespace

int main()
{
    try
    {
        CheckSyevjInfo();
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
