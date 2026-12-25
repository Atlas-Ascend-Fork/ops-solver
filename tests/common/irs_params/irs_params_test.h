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

#include <cmath>
#include <cstdio>
#include <limits>
#include <new>

#include "cann_ops_solver.h"
#include "utils/irs_params/aclsolver_irs_params_internal.h"

namespace irs_test
{
using Params = aclsolverDnIRSParams_t;
constexpr auto kSuccess = ACLSOLVER_STATUS_SUCCESS;

// Keep the checks active in release builds.
#define REQUIRE(expr)                                                              \
    do                                                                             \
    {                                                                              \
        if (!(expr))                                                               \
        {                                                                          \
            std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
            return false;                                                          \
        }                                                                          \
    } while (false)

constexpr auto kInvalid = ACLSOLVER_STATUS_IRS_PARAMS_INVALID;
constexpr auto kMissing = ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED;

// Single-API packages can omit the other entry points used to arrange or inspect a fixture.
// CheckApi always invokes the public function under test directly.
inline Params CreateFixture()
{
#ifdef OPS_SOLVER_IRS_NO_CREATE
    return new (std::nothrow) aclsolverDnIRSParams();
#else
    Params params = nullptr;
    return aclsolverDnIRSParamsCreate(&params) == kSuccess ? params : nullptr;
#endif
}

inline bool PreparePrecisions(Params params, aclsolverPrecType_t mainPrecision, aclsolverPrecType_t lowestPrecision)
{
#ifdef OPS_SOLVER_IRS_NO_SET_SOLVER_PRECISIONS
    params->mainPrecision = mainPrecision;
    params->lowestPrecision = lowestPrecision;
    return params->mainPrecision == mainPrecision && params->lowestPrecision == lowestPrecision;
#else
    return aclsolverDnIRSParamsSetSolverPrecisions(params, mainPrecision, lowestPrecision) == kSuccess;
#endif
}

inline bool PrepareMaxIters(Params params, int limit)
{
#ifdef OPS_SOLVER_IRS_NO_SET_MAX_ITERS
    params->maxIters = limit;
    return params->maxIters == limit;
#else
    return aclsolverDnIRSParamsSetMaxIters(params, limit) == kSuccess;
#endif
}

inline bool PrepareMaxItersInner(Params params, int limit)
{
#ifdef OPS_SOLVER_IRS_NO_SET_MAX_ITERS_INNER
    params->maxItersInner = limit;
    return params->maxItersInner == limit;
#else
    return aclsolverDnIRSParamsSetMaxItersInner(params, limit) == kSuccess;
#endif
}

inline bool CheckMaxIters(Params params, int expected)
{
#ifdef OPS_SOLVER_IRS_NO_GET_MAX_ITERS
    return params->maxIters == expected;
#else
    int observed = 123;
    return aclsolverDnIRSParamsGetMaxIters(params, &observed) == kSuccess && observed == expected;
#endif
}

inline bool SameTolerance(double actual, double expected)
{
    if (std::isnan(expected))
    {
        return std::isnan(actual);
    }
    return actual == expected && std::signbit(actual) == std::signbit(expected);
}

inline bool Unchanged(const aclsolverDnIRSParams& actual, const aclsolverDnIRSParams& original)
{
    return actual.mainPrecision == original.mainPrecision && actual.lowestPrecision == original.lowestPrecision &&
           actual.refinementSolver == original.refinementSolver && actual.hasExplicitTol == original.hasExplicitTol &&
           SameTolerance(actual.tol, original.tol) && SameTolerance(actual.tolInner, original.tolInner) &&
           actual.maxIters == original.maxIters && actual.maxItersInner == original.maxItersInner;
}

constexpr double kTolerances[] = {
    0.0,
    -0.0,
    -1.0,
    std::numeric_limits<double>::denorm_min(),
    std::numeric_limits<double>::min(),
    1e-12,
    1e-4,
    1.0,
    2.0,
    std::numeric_limits<double>::max(),
    -std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::quiet_NaN(),
    1e-7,
};

// Each executable links exactly one API test with the common test driver.
bool CheckApi(Params params, aclsolverStatus_t expected);
}  // namespace irs_test
