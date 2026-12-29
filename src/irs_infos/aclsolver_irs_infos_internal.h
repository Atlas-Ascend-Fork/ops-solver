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

#include <cstddef>
#include <cstdlib>

#include "cann_ops_solver_common.h"

// Host-side result state of one iterative refinement solve.
// A solver records one result per call through the irs_infos helpers below;
// reusing the object for another solve overwrites the previous result.
struct aclsolverDnIRSInfos
{
    enum class State
    {
        Empty,    // Created before any solve started.
        Running,  // A solve is populating this object.
        Ready,    // CompleteSolve recorded the final result.
        Failed,   // The current solve failed; resultStatus records the reason.
    };

    int niters = 0;       // Signed; negative values report fallback or failure codes.
    int outerNiters = 0;  // Meaningful for two-level refinement.
    int maxIters = 0;     // Snapshot of the iteration limit in effect for this solve.
    bool residualRequested = false;
    State state = State::Empty;
    aclsolverStatus_t resultStatus = ACLSOLVER_STATUS_SUCCESS;
    void* residualHistory = nullptr;
    size_t residualHistoryBytes = 0;
    size_t residualElementSize = 0;

    aclsolverDnIRSInfos() = default;
    aclsolverDnIRSInfos(const aclsolverDnIRSInfos&) = delete;
    aclsolverDnIRSInfos& operator=(const aclsolverDnIRSInfos&) = delete;
    ~aclsolverDnIRSInfos() { std::free(residualHistory); }

    bool IsResidualRequested() const { return residualRequested; }
    bool HasResult() const { return state == State::Ready; }
};

namespace irs_infos
{
constexpr int kResidualHistoryColumns = 2;

// Return the element size of residual norms for the given main precision.
// Supported main precisions are real or complex 32F (float) and 64F (double);
// other values return 0.
size_t ResidualElementSize(aclsolverPrecType_t mainPrecision);

// Begin one solve, overwriting the previous result and snapshotting maxIters.
// When residual history was requested, release the previous buffer and allocate
// a zero-initialized (maxIters + 1, 2) matrix owned by infos.
// Returns ALLOC_FAILED if the history allocation fails and IRS_PARAMS_INVALID
// if maxIters is negative or mainPrecision cannot select a residual type.
aclsolverStatus_t BeginSolve(aclsolverDnIRSInfos_t infos, int maxIters, aclsolverPrecType_t mainPrecision);

// Record the completed solve. Signed niters values are stored unchanged.
// Ignored unless called after a successful BeginSolve on a non-null object.
void CompleteSolve(aclsolverDnIRSInfos_t infos, int niters, int outerNiters);

// Mark the current solve as failed, discard partial results and residual history,
// and store status for the solver's error path. A success status or null object is ignored.
void FailSolve(aclsolverDnIRSInfos_t infos, aclsolverStatus_t status);

// Store one outer-iteration row in the residual history matrix:
// column 0 receives totalIters and column 1 receives residualNorm, using the
// element type selected by BeginSolve. If residual history was not requested,
// this is a no-op and returns success. Otherwise BeginSolve must have succeeded
// and outerIndex must be in [0, maxIters].
aclsolverStatus_t RecordResidual(aclsolverDnIRSInfos_t infos, int outerIndex, int totalIters, double residualNorm);
}  // namespace irs_infos
