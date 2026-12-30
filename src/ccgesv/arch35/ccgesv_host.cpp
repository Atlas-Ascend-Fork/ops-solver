/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "../../utils/complex_qr/complex_qr.h"
#include "../../utils/complex_solver_host.h"
#include "../../utils/host_common.h"
#include "ccgesv_internal.h"

namespace
{
constexpr const char* OP_NAME = "aclsolverDnCCgesv";
// Argument numbers exclude the handle: dWorkspace is 10, niter is 12 and dinfo is 13.
constexpr int WORKSPACE_ARGUMENT = 10;
constexpr int NITER_ARGUMENT = 12;
constexpr int INFO_ARGUMENT = 13;
constexpr int SINGULAR = -3;

struct Problem
{
    int n;
    int nrhs;
    int lda;
    int ldb;
    int ldx;
};

// Buffer footprint of one argument, used for the Device range and alias checks.
struct View
{
    const void* data;
    uint64_t bytes;
    int argument;
};

// Workspace partitioning in float slots: LU copy, three RHS buffers, tail.
struct Workspace
{
    uint64_t lu;
    uint64_t y;
    uint64_t residual;
    uint64_t correction;
    uint64_t norms;
    uint64_t status;
    uint64_t floats;
};

aclsolverStatus_t Report(aclrtStream stream, int* info, int error)
{
    if (info)
    {
        ComplexQrInfo(info, -error, stream);
        if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS)
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
    }
    return ACLSOLVER_STATUS_INVALID_VALUE;
}

// Row-norm partial slots per matrix: one for every THREADS rows.
inline uint32_t NormTiles(int n) { return (static_cast<uint32_t>(n) + Ccgesv::THREADS - 1) / Ccgesv::THREADS; }

// Argument index of the first invalid scalar, or zero. n and nrhs have no upper bound; the workspace grows with
// n squared and with n times nrhs, so the usable size is bounded by the available device memory.
int InvalidShape(const Problem& p)
{
    if (p.n < 0) return 1;
    if (p.nrhs < 0) return 2;
    if (p.lda < std::max(1, p.n)) return 4;
    if (p.ldb < std::max(1, p.n)) return 7;
    if (p.ldx < std::max(1, p.n)) return 9;
    return 0;
}

// Appends a partition of the given size, rounded up to a multiple of four floats (16 bytes, two complex elements).
bool Place(uint64_t floats, uint64_t& offset, uint64_t& total)
{
    const uint64_t limit = (std::numeric_limits<size_t>::max() - 31) / sizeof(float);
    if (floats > (std::numeric_limits<uint64_t>::max() - 3)) return false;
    const uint64_t rounded = (floats + 3) & ~uint64_t(3);
    offset = total;
    if (total > limit || rounded > limit - total) return false;
    total += rounded;
    return true;
}

// Product that must fit a uint64_t, such as the byte size of a buffer view.
bool Scale(uint64_t first, uint64_t second, uint64_t third, uint64_t& result)
{
    if (first != 0 && second > std::numeric_limits<uint64_t>::max() / first) return false;
    const uint64_t product = first * second;
    if (product != 0 && third > std::numeric_limits<uint64_t>::max() / product) return false;
    result = product * third;
    return true;
}

bool PlanWorkspace(const Problem& p, Workspace& workspace)
{
    const uint64_t order = p.n, rhs = p.nrhs, system = order * rhs;
    return Place(2 * static_cast<uint64_t>(p.lda) * order, workspace.lu, workspace.floats) &&
           Place(2 * system, workspace.y, workspace.floats) &&
           Place(2 * system, workspace.residual, workspace.floats) &&
           Place(2 * system, workspace.correction, workspace.floats) &&
           Place(3 * NormTiles(p.n), workspace.norms, workspace.floats) &&
           Place(Ccgesv::STATUS_FLOATS, workspace.status, workspace.floats);
}

bool WorkspaceBytes(const Problem& p, uint64_t& bytes)
{
    Workspace workspace{};
    if (!PlanWorkspace(p, workspace) || workspace.floats > (std::numeric_limits<size_t>::max() - 31) / sizeof(float))
    {
        return false;
    }
    bytes = (workspace.floats * sizeof(float) + 31) & ~uint64_t(31);
    return true;
}

// Device ownership, alignment and capacity of dA, dipiv, dB, dX, dWorkspace and dinfo.
aclsolverStatus_t CheckBuffers(const View views[], int* info, aclrtStream stream, uint32_t blocks)
{
    for (int index = 0; index <= 5; ++index)
    {
        const View& view = views[index];
        const size_t alignment = index == 1 || index == 5 ? alignof(int) : alignof(aclsolverFloatComplex);
        auto status = ComplexSolver::PointerArgument(view.data, false, OP_NAME, view.argument, info, 1, stream, blocks,
                                                     view.bytes, alignment, INFO_ARGUMENT);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

// dipiv, dX and dWorkspace are written, so each must be disjoint from every other buffer.
// dinfo is written on every path and must not alias any data buffer either.
// dB is only read, but it must still be disjoint from every written buffer: the factorization writes dipiv
// before B is read, so an overlap would silently replace the right-hand sides.
aclsolverStatus_t CheckAliases(const View views[], int* info, aclrtStream stream, uint32_t blocks)
{
    // views[0] (dA) is read first and written only when niter is -5 or -50; views[2] (dB) is read after dipiv has
    // been written and while dX is being written. Neither may overlap a buffer that is written.
    for (int written = 1; written <= 5; ++written)
    {
        if (written == 2)
        {
            continue;
        }
        for (int other = 0; other < written; ++other)
        {
            if (!ComplexSolver::Overlap(views[written].data, views[written].bytes, views[other].data,
                                        views[other].bytes))
            {
                continue;
            }
            if (written == 5)
            {
                return ACLSOLVER_STATUS_INVALID_VALUE;
            }
            return ComplexSolver::Reject(OP_NAME, views[written].argument, info, 1, stream, blocks, INFO_ARGUMENT);
        }
    }
    // The pair (dipiv, dB) has dB as the second buffer, so the loop above never visits it.
    if (ComplexSolver::Overlap(views[2].data, views[2].bytes, views[1].data, views[1].bytes))
    {
        return ComplexSolver::Reject(OP_NAME, views[1].argument, info, 1, stream, blocks, INFO_ARGUMENT);
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t ValidateInput(const float* a, const float* b, int* info, const Problem& p, aclrtStream stream)
{
    Ccgesv::Matrix system{static_cast<uint32_t>(p.n), static_cast<uint32_t>(p.n), static_cast<uint64_t>(p.lda)};
    Ccgesv::Validate(a, b, info, system, p.nrhs, p.ldb, stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    int deviceInfo = 0;
    if (aclrtMemcpy(&deviceInfo, sizeof(deviceInfo), info, sizeof(deviceInfo), ACL_MEMCPY_DEVICE_TO_HOST) !=
        ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_MAPPING_ERROR;
    }
    return deviceInfo ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS;
}

// Solves LU * result = P * rhs for every right-hand side column.
aclsolverStatus_t Solve(const Problem& p, const float* lu, const int* pivots, const float* rhs, uint64_t rhsStride,
                        float* y, float* result, uint64_t ldr, int* info, aclrtStream stream)
{
    Ccgesv::LowerSolve(lu, p.lda, pivots, rhs, rhsStride, y, info, p.n, p.nrhs, stream);
    Ccgesv::UpperSolve(lu, p.lda, y, result, ldr, info, p.n, p.nrhs, stream);
    return ComplexSolver::LaunchStatus(OP_NAME);
}

// Residual of the current solution, its infinity norms and the convergence flag.
aclsolverStatus_t Assess(const Problem& p, const float* a, const float* b, const float* x, uint64_t ldx,
                         const Workspace& workspace, float* work, int* info, aclrtStream stream, int* host)
{
    float* residual = work + workspace.residual;
    float* norms = work + workspace.norms;
    int* status = reinterpret_cast<int*>(work + workspace.status);
    Ccgesv::Residual(a, p.lda, x, ldx, b, p.ldb, residual, p.n, p.nrhs, stream);
    const uint32_t tiles = NormTiles(p.n);
    Ccgesv::RowNorms(residual, p.n, p.n, p.nrhs, norms, Ccgesv::NORM_R * tiles, stream);
    Ccgesv::RowNorms(x, ldx, p.n, p.nrhs, norms, Ccgesv::NORM_X * tiles, stream);
    Ccgesv::Finalize(norms, info, status, std::sqrt(static_cast<float>(p.n)), tiles, stream);
    auto result = ComplexSolver::LaunchStatus(OP_NAME);
    if (result != ACLSOLVER_STATUS_SUCCESS)
    {
        return result;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    if (aclrtMemcpy(host, 2 * sizeof(int), status, 2 * sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    {
        return ACLSOLVER_STATUS_MAPPING_ERROR;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

// An unconverged solve exposes the factorization of A in dA, as a plain main-precision solve would.
// The copy is synchronized so that a successful return always implies completed outputs.
aclsolverStatus_t ExposeFactorization(const Problem& p, const float* lu, float* a, aclrtStream stream, int flag,
                                      int* niter)
{
    Ccgesv::CopyMatrix(lu, a, p.n, p.n, p.lda, p.lda, stream);
    auto status = ComplexSolver::LaunchStatus(OP_NAME);
    if (status == ACLSOLVER_STATUS_SUCCESS && aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        status = ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    *niter = flag == Ccgesv::NONFINITE ? Ccgesv::NONFINITE : -Ccgesv::ITERATIONS;
    // The solve failed; niter and dinfo describe why, and the status says so.
    return ACLSOLVER_STATUS_IRS_OUT_OF_RANGE;
}

aclsolverStatus_t ApplyCorrection(const Problem& p, const float* lu, const int* pivots, float* x,
                                  const Workspace& workspace, float* work, int* info, aclrtStream stream)
{
    float* residual = work + workspace.residual;
    float* correction = work + workspace.correction;
    auto status = Solve(p, lu, pivots, residual, p.n, work + workspace.y, correction, p.n, info, stream);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    Ccgesv::Accumulate(x, p.ldx, correction, p.n, p.nrhs, stream);
    return ComplexSolver::LaunchStatus(OP_NAME);
}

aclsolverStatus_t Refine(const Problem& p, const float* a, const float* b, const float* lu, const int* pivots, float* x,
                         const Workspace& workspace, float* work, int* info, aclrtStream stream, int* niter)
{
    auto status = Solve(p, lu, pivots, b, p.ldb, work + workspace.y, x, p.ldx, info, stream);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    int host[2] = {Ccgesv::CONTINUE, 0};
    for (int iteration = 1;; ++iteration)
    {
        status = Assess(p, a, b, x, p.ldx, workspace, work, info, stream, host);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
        if (host[Ccgesv::STATUS_INFO] != 0)
        {
            *niter = SINGULAR;  // U(i,i) is exactly zero, so X was never written.
            // A failed solve is a numerical error: niter and dinfo describe it, and the status says so.
            return ACLSOLVER_STATUS_IRS_OUT_OF_RANGE;
        }
        if (host[Ccgesv::STATUS_FLAG] == Ccgesv::CONVERGED)
        {
            *niter = iteration;
            return ACLSOLVER_STATUS_SUCCESS;
        }
        if (host[Ccgesv::STATUS_FLAG] == Ccgesv::NONFINITE || iteration == Ccgesv::ITERATIONS)
        {
            return ExposeFactorization(p, lu, const_cast<float*>(a), stream, host[Ccgesv::STATUS_FLAG], niter);
        }
        status = ApplyCorrection(p, lu, pivots, x, workspace, work, info, stream);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            return status;
        }
    }
}

// Factors a private copy of A, then iteratively refines X = A \ B against dA, which is only overwritten
// after the refinement has failed.
aclsolverStatus_t Execute(const Problem& p, const float* a, int* pivots, const float* b, float* x, float* work,
                          const Workspace& workspace, int* info, aclrtStream stream, uint32_t blocks, int* niter)
{
    float* lu = work + workspace.lu;
    Ccgesv::CopyMatrix(a, lu, p.n, p.n, p.lda, p.lda, stream);
    Ccgesv::SetInfo(info, 0, stream);
    Ccgesv::LuFactorize(lu, p.lda, pivots, info, p.n, stream);
    Ccgesv::RowNorms(a, p.lda, p.n, p.n, work + workspace.norms, Ccgesv::NORM_A * NormTiles(p.n), stream);
    auto status = ComplexSolver::LaunchStatus(OP_NAME);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    return Refine(p, a, b, lu, pivots, x, workspace, work, info, stream, niter);
}

// Reject an info pointer that aliases any caller data buffer before writing a negative argument index.
bool InfoOverlapsData(const View views[])
{
    for (int index = 0; index < 5; ++index)
    {
        if (views[index].data != nullptr && views[index].bytes != 0 &&
            ComplexSolver::Overlap(views[5].data, views[5].bytes, views[index].data, views[index].bytes))
        {
            return true;
        }
    }
    return false;
}

aclsolverStatus_t CheckEntry(const View views[], uint64_t needed, size_t bytes, int* info, int* niter,
                             aclrtStream stream, uint32_t blocks)
{
    if (InfoOverlapsData(views))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    if (bytes < needed)
    {
        return Report(stream, info, WORKSPACE_ARGUMENT + 1);
    }
    auto status = CheckBuffers(views, info, stream, blocks);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    status = CheckAliases(views, info, stream, blocks);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    if (!ComplexSolver::HostOutput(niter))
    {
        return Report(stream, info, NITER_ARGUMENT);
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
// Handles an empty problem: touches no matrix, only writes niter = 0 and dinfo = 0.
aclsolverStatus_t RunEmptyProblem(int* niter, int* info, aclrtStream stream)
{
    if (!ComplexSolver::HostOutput(niter))
    {
        return Report(stream, info, NITER_ARGUMENT);
    }
    *niter = 0;
    ComplexQrInfo(info, 0, stream);
    return ComplexSolver::LaunchStatus(OP_NAME);
}

// Builds the buffer views of the call and checks their sizes, the workspace and the aliases.
aclsolverStatus_t CheckCallBuffers(const Problem& problem, int nrhs, aclsolverFloatComplex* a, int* pivots,
                                   aclsolverFloatComplex* b, aclsolverFloatComplex* x, void* work, size_t bytes,
                                   int* info, int* niter, aclrtStream stream, uint32_t blocks, Workspace& workspace)
{
    uint64_t needed = 0;
    if (!PlanWorkspace(problem, workspace) || !WorkspaceBytes(problem, needed))
    {
        return Report(stream, info, WORKSPACE_ARGUMENT + 1);
    }
    const uint64_t complex = sizeof(aclsolverFloatComplex);
    uint64_t matrixBytes = 0, pivotBytes = 0, rightBytes = 0, solutionBytes = 0;
    if (!Scale(static_cast<uint64_t>(problem.lda), static_cast<uint64_t>(problem.n), complex, matrixBytes))
    {
        return Report(stream, info, 3);
    }
    if (!Scale(static_cast<uint64_t>(problem.n), sizeof(int), 1, pivotBytes))
    {
        return Report(stream, info, 5);
    }
    if (!Scale(static_cast<uint64_t>(problem.ldb), static_cast<uint64_t>(nrhs), complex, rightBytes))
    {
        return Report(stream, info, 6);
    }
    if (!Scale(static_cast<uint64_t>(problem.ldx), static_cast<uint64_t>(nrhs), complex, solutionBytes))
    {
        return Report(stream, info, 8);
    }
    View views[] = {{a, matrixBytes, 3},
                    {pivots, pivotBytes, 5},
                    {b, rightBytes, 6},
                    {x, solutionBytes, 8},
                    {work, needed, WORKSPACE_ARGUMENT},
                    {info, sizeof(int), INFO_ARGUMENT}};
    return CheckEntry(views, needed, bytes, info, niter, stream, blocks);
}
}  // namespace

extern "C" aclsolverStatus_t aclsolverDnCCgesv_bufferSize(aclsolverHandle_t handle, int n, int nrhs,
                                                          aclsolverFloatComplex* a, int lda, int* pivots,
                                                          aclsolverFloatComplex* b, int ldb, aclsolverFloatComplex* x,
                                                          int ldx, void* work, size_t* bytes)
{
    (void)a;
    (void)pivots;
    (void)b;
    (void)x;
    (void)work;
    aclrtStream stream = nullptr;
    uint32_t blocks = 0;
    // The query consumes no stream: an unbound handle may still size its workspace.
    auto status = ComplexSolver::Context(handle, stream, blocks, OP_NAME, false);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    const Problem problem{n, nrhs, lda, ldb, ldx};
    uint64_t needed = 0;
    if (!QRHostOutput(bytes) || InvalidShape(problem) || !WorkspaceBytes(problem, needed))
    {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    *bytes = needed;
    return ACLSOLVER_STATUS_SUCCESS;
}

extern "C" aclsolverStatus_t aclsolverDnCCgesv(aclsolverHandle_t handle, int n, int nrhs, aclsolverFloatComplex* a,
                                               int lda, int* pivots, aclsolverFloatComplex* b, int ldb,
                                               aclsolverFloatComplex* x, int ldx, void* work, size_t bytes, int* niter,
                                               int* info)
{
    aclrtStream stream = nullptr;
    uint32_t blocks = 0;
    auto status = ComplexSolver::Context(handle, stream, blocks, OP_NAME);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    // 入口清线程陈旧错误（issue #1580）：上一次调用遗留的线程级错误不得经 Peek 误判本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    const Problem problem{n, nrhs, lda, ldb, ldx};
    if (const int bad = InvalidShape(problem))
    {
        return ComplexSolver::Reject(OP_NAME, bad, info, 1, stream, blocks, INFO_ARGUMENT);
    }
    status = ComplexSolver::DeviceSpan(info, sizeof(int), alignof(int), OP_NAME, INFO_ARGUMENT);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    if (n == 0 || nrhs == 0)
    {
        return RunEmptyProblem(niter, info, stream);
    }
    Workspace workspace{};
    status = CheckCallBuffers(problem, nrhs, a, pivots, b, x, work, bytes, info, niter, stream, blocks, workspace);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    *niter = 0;
    const float* system = reinterpret_cast<const float*>(a);
    const float* rhs = reinterpret_cast<const float*>(b);
    status = ValidateInput(system, rhs, info, problem, stream);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    return Execute(problem, system, pivots, rhs, reinterpret_cast<float*>(x), static_cast<float*>(work), workspace,
                   info, stream, blocks, niter);
}
