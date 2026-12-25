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
#include "aclsolver_handle_internal.h"
#include <climits>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string_view>

namespace
{
constexpr auto SUCCESS = ACLSOLVER_STATUS_SUCCESS;
constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;

bool TestCreate()
{
    aclsolverGesvdjInfo_t a = nullptr;
    devicePointer = &a;
    if (aclsolverDnCreateGesvdjInfo(nullptr) != INVALID || aclsolverDnCreateGesvdjInfo(&a) != INVALID || a)
    {
        return false;
    }
    devicePointer = nullptr;
    if (aclsolverDnCreateGesvdjInfo(&a) != SUCCESS || !a)
    {
        return false;
    }
    using Owner = std::unique_ptr<aclsolverGesvdjInfo, decltype(&aclsolverDnDestroyGesvdjInfo)>;
    Owner first(a, aclsolverDnDestroyGesvdjInfo);
    if (aclsolverDnCreateGesvdjInfo(&a) != INVALID || a != first.get())
    {
        return false;
    }
    aclsolverGesvdjInfo_t b = nullptr;
    if (aclsolverDnCreateGesvdjInfo(&b) != SUCCESS || !b || a == b)
    {
        return false;
    }
    Owner second(b, aclsolverDnDestroyGesvdjInfo);
    if (a->tolerance || a->maxSweeps != 100 || a->sortEig != 1)
    {
        return false;
    }
    a->maxSweeps = 1;
    return b->maxSweeps == 100;
}

bool TestDestroy()
{
    aclsolverGesvdjInfo device;
    devicePointer = &device;
    if (aclsolverDnDestroyGesvdjInfo(nullptr) != SUCCESS || aclsolverDnDestroyGesvdjInfo(&device) != INVALID)
    {
        return false;
    }
    aclsolverGesvdjInfo_t info = nullptr;
    if (aclsolverDnCreateGesvdjInfo(&info) != SUCCESS || !info)
    {
        return false;
    }
    return aclsolverDnDestroyGesvdjInfo(info) == SUCCESS;
}

bool TestTolerance()
{
    aclsolverGesvdjInfo info;
    aclsolverGesvdjInfo device;
    devicePointer = &device;
    if (aclsolverDnXgesvdjSetTolerance(nullptr, 1) != INVALID ||
        aclsolverDnXgesvdjSetTolerance(&device, 1) != INVALID || device.tolerance)
    {
        return false;
    }
    for (double v : {-1., -0., 0., 1e-7, HUGE_VAL, std::nan("")})
    {
        if (aclsolverDnXgesvdjSetTolerance(&info, v) != SUCCESS || !info.tolerance)
        {
            return false;
        }
        if (std::isnan(v) ? !std::isnan(*info.tolerance) : *info.tolerance != v)
        {
            return false;
        }
    }
    return true;
}

bool TestIntegerSetter(aclsolverStatus_t (*setter)(aclsolverGesvdjInfo_t, int), int aclsolverGesvdjInfo::*field)
{
    aclsolverGesvdjInfo info;
    aclsolverGesvdjInfo device;
    devicePointer = &device;
    if (setter(nullptr, 1) != INVALID || setter(&device, 2) != INVALID)
    {
        return false;
    }
    for (int v : {INT_MIN, -1, 0, 1, 2, INT_MAX})
    {
        if (setter(&info, v) != SUCCESS || info.*field != v)
        {
            return false;
        }
    }
    return true;
}

template <class T>
bool CheckQuery(aclsolverStatus_t (*query)(aclsolverHandle_t, aclsolverGesvdjInfo_t, T*), T expected)
{
    aclsolverGesvdjInfo info;
    _aclsolver_handle hostHandle{};
    aclsolverHandle_t handle = &hostHandle;
    T value = -1;
    if (query(nullptr, &info, &value) != ACLSOLVER_STATUS_HANDLE_IS_NULLPTR ||
        query(handle, nullptr, &value) != INVALID || query(handle, &info, nullptr) != INVALID)
    {
        return false;
    }
    devicePointer = &value;
    if (query(handle, &info, &value) != INVALID || query(devicePointer, &info, &value) != INVALID || value != -1)
    {
        return false;
    }
    devicePointer = nullptr;
    if (query(handle, &info, &value) != SUCCESS || value != 0)
    {
        return false;
    }
    info.result = {aclsolverGesvdjInfo::State::Single, 0.25, 5};
    if (query(handle, &info, &value) != SUCCESS || value != expected)
    {
        return false;
    }
    info.result.state = aclsolverGesvdjInfo::State::Batched;
    return query(handle, &info, &value) == ACLSOLVER_STATUS_NOT_SUPPORTED && value == expected;
}

bool Run(std::string_view api)
{
    if (api == "CreateGesvdjInfo")
    {
        return TestCreate();
    }
    if (api == "DestroyGesvdjInfo")
    {
        return TestDestroy();
    }
    if (api == "XgesvdjSetTolerance")
    {
        return TestTolerance();
    }
    if (api == "XgesvdjSetMaxSweeps")
    {
        return TestIntegerSetter(aclsolverDnXgesvdjSetMaxSweeps, &aclsolverGesvdjInfo::maxSweeps);
    }
    if (api == "XgesvdjSetSortEig")
    {
        return TestIntegerSetter(aclsolverDnXgesvdjSetSortEig, &aclsolverGesvdjInfo::sortEig);
    }
    if (api == "XgesvdjGetResidual")
    {
        return CheckQuery(aclsolverDnXgesvdjGetResidual, 0.25);
    }
    if (api == "XgesvdjGetSweeps")
    {
        return CheckQuery(aclsolverDnXgesvdjGetSweeps, 5);
    }
    return false;
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        return 1;
    }
    if (!Run(argv[1]))
    {
        std::fprintf(stderr, "Failed Host test for aclsolverDn%s\n", argv[1]);
        return 1;
    }
    return 0;
}
