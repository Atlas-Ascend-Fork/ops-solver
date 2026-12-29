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
 * \file gesvdj_host.h
 * \brief Shared argument validation, workspace planning and result publication for Jacobi SVD.
 */

#ifndef ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_HOST_H
#define ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_HOST_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "../../utils/host_common.h"
#include "../../utils/gesvdj/aclsolver_gesvdj_info_internal.h"

namespace GesvdjHost
{
struct Plan
{
    int32_t m = 0;
    int32_t n = 0;
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t uCols = 0;
    int32_t vCols = 0;
    int32_t batch = 0;
    int64_t rightOffset = 0;
    int64_t controlOffset = 0;
    int64_t workPerMatrix = 0;
    int64_t total = 0;
    bool vectors = false;
    bool swapped = false;
    bool batched = false;
};

struct Control
{
    float residual;
    int32_t sweeps;
};
static_assert(sizeof(Control) == sizeof(uint64_t), "Gesvdj control must occupy eight bytes");

inline int ParameterIndex(bool batched, int singleIndex, int batchedIndex)
{
    return batched ? batchedIndex : singleIndex;
}

// Return the one-based invalid argument index, excluding handle. Zero means valid.
inline int CheckScalar(aclsolverEigMode_t jobz, int econ, int m, int n, int lda, int ldu, int ldv, int batch,
                       bool batched)
{
    if (jobz != ACLSOLVER_EIG_MODE_NOVECTOR && jobz != ACLSOLVER_EIG_MODE_VECTOR)
    {
        return 1;
    }
    if (!batched && (econ != 0 && econ != 1))
    {
        return 2;
    }
    const int mIndex = batched ? 2 : 3;
    const int nIndex = batched ? 3 : 4;
    if (m < 0 || (batched && m > 32))
    {
        return mIndex;
    }
    if (n < 0 || (batched && n > 32))
    {
        return nIndex;
    }
    if (lda < std::max(1, m))
    {
        return ParameterIndex(batched, 6, 5);
    }
    if (ldu < std::max(1, m))
    {
        return ParameterIndex(batched, 9, 8);
    }
    if (ldv < std::max(1, n))
    {
        return ParameterIndex(batched, 11, 10);
    }
    if (batched && batch < 0)
    {
        return 15;
    }
    return 0;
}

inline bool MakePlan(aclsolverEigMode_t jobz, int econ, int m, int n, int batch, bool batched, Plan& plan)
{
    plan.m = m;
    plan.n = n;
    plan.rows = std::max(m, n);
    plan.cols = std::min(m, n);
    plan.batch = batched ? batch : 1;
    plan.vectors = jobz == ACLSOLVER_EIG_MODE_VECTOR;
    plan.swapped = m < n;
    plan.batched = batched;
    plan.uCols = batched ? m : (econ != 0 ? plan.cols : m);
    plan.vCols = batched ? n : (econ != 0 ? plan.cols : n);

    const int64_t matrixElements = static_cast<int64_t>(plan.rows) * plan.cols;
    const int64_t rightElements = plan.vectors ? static_cast<int64_t>(plan.cols) * plan.cols : 0;
    plan.rightOffset = matrixElements;
    plan.controlOffset = matrixElements + rightElements;
    // Nonempty batches keep both factors in private UB. Reserve only a status pair.
    plan.workPerMatrix = batched ? std::min<int64_t>(2, plan.controlOffset) : plan.controlOffset;
    if (batched && plan.workPerMatrix == 0)
    {
        // Keep each empty batch slot on a distinct, valid workspace address.
        plan.workPerMatrix = 1;
    }
    const int64_t controlElements = batched ? 0 : 2;
    if (plan.batch > 0 && plan.workPerMatrix > (std::numeric_limits<int32_t>::max() - controlElements) / plan.batch)
    {
        return false;
    }
    plan.total = plan.workPerMatrix * plan.batch + controlElements;
    return plan.total >= 0 && plan.total <= std::numeric_limits<int32_t>::max();
}

inline aclsolverStatus_t QueryWorkspace(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
                                        int lda, int ldu, int ldv, int* lwork, aclsolverGesvdjInfo_t params, int batch,
                                        bool batched)
{
    SOLVER_ECHECK(handle != nullptr, "Gesvdj workspace query: handle is null", ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    SOLVER_ECHECK(QRHostOutput(handle) && QRHostOutput(params) && QRHostOutput(lwork),
                  "Gesvdj workspace query: handle, params and lwork must be Host pointers",
                  ACLSOLVER_STATUS_INVALID_VALUE);
    const int bad = CheckScalar(jobz, econ, m, n, lda, ldu, ldv, batch, batched);
    SOLVER_ECHECK(bad == 0, "Gesvdj workspace query: invalid scalar argument", ACLSOLVER_STATUS_INVALID_VALUE);
    Plan plan;
    SOLVER_ECHECK(MakePlan(jobz, econ, m, n, batch, batched, plan),
                  "Gesvdj workspace query: workspace element count overflows int32", ACLSOLVER_STATUS_INVALID_VALUE);
    *lwork = static_cast<int>(plan.total);
    return ACLSOLVER_STATUS_SUCCESS;
}

inline bool CheckedBytes(uint64_t count, uint64_t elementSize, uint64_t& bytes)
{
    if (elementSize != 0 && count > std::numeric_limits<uint64_t>::max() / elementSize)
    {
        return false;
    }
    bytes = count * elementSize;
    return true;
}

inline bool MatrixBytes(int ld, int columns, int batch, uint64_t elementSize, uint64_t& bytes)
{
    if (columns == 0 || batch == 0)
    {
        bytes = 0;
        return true;
    }
    const uint64_t perMatrix = static_cast<uint64_t>(ld) * static_cast<uint64_t>(columns);
    if (perMatrix > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(batch))
    {
        return false;
    }
    return CheckedBytes(perMatrix * static_cast<uint64_t>(batch), elementSize, bytes);
}

inline bool Overlap(const void* lhs, uint64_t lhsBytes, const void* rhs, uint64_t rhsBytes)
{
    if (lhsBytes == 0 || rhsBytes == 0)
    {
        return false;
    }
    const uintptr_t lhsAddress = reinterpret_cast<uintptr_t>(lhs);
    const uintptr_t rhsAddress = reinterpret_cast<uintptr_t>(rhs);
    return lhsAddress <= rhsAddress ? rhsAddress - lhsAddress < lhsBytes : lhsAddress - rhsAddress < rhsBytes;
}

template <typename T>
struct Buffers
{
    T* a;
    int lda;
    float* s;
    T* u;
    int ldu;
    T* v;
    int ldv;
    T* work;
    int* info;
    int* DiagnosticInfo(aclsolverEigMode_t jobz, int econ, int m, int n, int batch, bool batched,
                        int workspaceExtent) const
    {
        if (batched && batch == 0)
        {
            return nullptr;
        }
        const int count = batched ? std::max(1, batch) : 1;
        const int k = std::max(0, std::min(m, n));
        const bool full = batched || econ == 0;
        const auto aliases = [&](const void* ptr, int ld, int columns, uint64_t width, int copies)
        {
            uint64_t size = 0;
            return ptr != nullptr &&
                   (ptr == info || !MatrixBytes(std::max(1, ld), std::max(0, columns), copies, width, size) ||
                    Overlap(info, sizeof(int), ptr, size));
        };
        if (aliases(a, lda, n, sizeof(T), count) || aliases(s, 1, k, sizeof(float), count) ||
            aliases(work, 1, workspaceExtent, sizeof(T), 1) ||
            (jobz == ACLSOLVER_EIG_MODE_VECTOR &&
             (aliases(u, ldu, full ? m : k, sizeof(T), count) || aliases(v, ldv, full ? n : k, sizeof(T), count))))
        {
            return nullptr;
        }
        return info;
    }
};

struct Span
{
    const void* pointer;
    uint64_t bytes;
    size_t alignment;
    int index;
};

template <typename Diagnostic>
inline aclsolverStatus_t ValidateSpans(const std::array<Span, 6>& spans, int infoIndex, Diagnostic diagnosticInfo)
{
    for (size_t i = 0; i < spans.size(); ++i)
    {
        if (spans[i].bytes == 0)
        {
            continue;
        }
        SOLVER_PARAM_CHECK(diagnosticInfo(),
                           ComplexSolver::DeviceSpan(spans[i].pointer, spans[i].bytes, spans[i].alignment, "Gesvdj",
                                                     spans[i].index) == ACLSOLVER_STATUS_SUCCESS,
                           spans[i].index, "Gesvdj: invalid device buffer or insufficient allocation");
        for (size_t j = 0; j < i; ++j)
        {
            if (spans[j].bytes == 0)
            {
                continue;
            }
            SOLVER_PARAM_CHECK(spans[i].index == infoIndex ? nullptr : diagnosticInfo(),
                               !Overlap(spans[i].pointer, spans[i].bytes, spans[j].pointer, spans[j].bytes),
                               spans[i].index, "Gesvdj: input, output, workspace and info buffers must not overlap");
        }
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

template <typename T, typename Diagnostic>
aclsolverStatus_t ValidateBuffers(const Buffers<T>& buffers, const Plan& plan, Diagnostic diagnosticInfo)
{
    const auto& [a, lda, s, u, ldu, v, ldv, work, info] = buffers;
    const bool batched = plan.batched;
    const int infoIndex = ParameterIndex(batched, 14, 13);
    const int workIndex = ParameterIndex(batched, 12, 11);
    std::array<Span, 6> spans{};
    struct Matrix
    {
        const void* data;
        int stride;
        int columns;
        size_t width;
        size_t alignment;
        int index;
    };
    const Matrix matrices[] = {
        {a, lda, plan.m > 0 ? plan.n : 0, sizeof(T), alignof(T), ParameterIndex(batched, 5, 4)},
        {s, 1, plan.cols, sizeof(float), alignof(float), ParameterIndex(batched, 7, 6)},
        {u, ldu, plan.vectors && plan.m > 0 ? plan.uCols : 0, sizeof(T), alignof(T), ParameterIndex(batched, 8, 7)},
        {v, ldv, plan.vectors && plan.n > 0 ? plan.vCols : 0, sizeof(T), alignof(T), ParameterIndex(batched, 10, 9)}};
    size_t count = 0;
    for (const auto& matrix : matrices)
    {
        uint64_t bytes = 0;
        const bool valid = MatrixBytes(matrix.stride, matrix.columns, plan.batch, matrix.width, bytes);
        SOLVER_PARAM_CHECK(diagnosticInfo(), valid, matrix.index, "Gesvdj: matrix buffer size overflows uint64");
        spans[count++] = {matrix.data, bytes, matrix.alignment, matrix.index};
    }
    uint64_t bytes = 0;
    const bool validSize = CheckedBytes(static_cast<uint64_t>(plan.total), sizeof(T), bytes);
    SOLVER_PARAM_CHECK(diagnosticInfo(), validSize, workIndex, "Gesvdj: workspace byte count overflows uint64");
    spans[count++] = {work, bytes, alignof(T), workIndex};
    spans[count] = {info, static_cast<uint64_t>(plan.batch) * sizeof(int32_t), alignof(int32_t), infoIndex};
    return ValidateSpans(spans, infoIndex, diagnosticInfo);
}

template <typename T, typename Launch>
aclsolverStatus_t LaunchSolver(aclrtStream stream, const Plan& plan, T* work, aclsolverGesvdjInfo_t params,
                               Launch launch)
{
    const bool batched = plan.batched;
    const float tolerance =
        params->tolerance.has_value() ? static_cast<float>(*params->tolerance) : std::numeric_limits<float>::epsilon();
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    launch(stream, plan, tolerance, params->maxSweeps, batched ? params->sortEig : 1);
    SOLVER_ECHECK(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS, "Gesvdj: kernel launch failed",
                  ACLSOLVER_STATUS_EXECUTION_FAILED);
    if (batched)
    {
        params->RecordBatched();
        return ACLSOLVER_STATUS_SUCCESS;
    }

    Control control{};
    const size_t controlBytes = plan.controlOffset * sizeof(T);
    const aclError copyStatus =
        aclrtMemcpyAsync(&control, sizeof(control), reinterpret_cast<const uint8_t*>(work) + controlBytes,
                         sizeof(control), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    SOLVER_ECHECK(copyStatus == ACL_SUCCESS, "Gesvdj: failed to enqueue convergence result readback",
                  ACLSOLVER_STATUS_MAPPING_ERROR);
    const aclError syncStatus = aclrtSynchronizeStream(stream);
    SOLVER_ECHECK(syncStatus == ACL_SUCCESS, "Gesvdj: device execution or result readback failed",
                  ACLSOLVER_STATUS_EXECUTION_FAILED);
    params->RecordResult(control.residual, control.sweeps);
    return ACLSOLVER_STATUS_SUCCESS;
}

template <typename T, typename Launch>
aclsolverStatus_t Execute(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n, T* a, int lda,
                          float* s, T* u, int ldu, T* v, int ldv, T* work, int lwork, int* info,
                          aclsolverGesvdjInfo_t params, int batch, bool batched, Launch launch)
{
    const int infoIndex = ParameterIndex(batched, 14, 13);
    const int paramsIndex = ParameterIndex(batched, 15, 14);
    const int lworkIndex = ParameterIndex(batched, 13, 12);
    SOLVER_ECHECK(handle != nullptr, "Gesvdj: handle is null", ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    SOLVER_ECHECK(QRHostOutput(handle), "Gesvdj: handle must be a Host pointer", ACLSOLVER_STATUS_INVALID_VALUE);
    if (!batched || batch != 0)
    {
        SOLVER_ECHECK(info != nullptr, "Gesvdj: info is null", ACLSOLVER_STATUS_INVALID_VALUE);
        SOLVER_ECHECK(ComplexSolver::DeviceSpan(info, sizeof(int32_t), alignof(int32_t), "Gesvdj", infoIndex) ==
                          ACLSOLVER_STATUS_SUCCESS,
                      "Gesvdj: info must be a current-device int32 buffer", ACLSOLVER_STATUS_INVALID_VALUE);
    }
    // Compute the protected extent before any diagnostic write, but keep the
    // original parameter error order. Never plan with negative dimensions.
    Plan plan;
    const bool planned = m >= 0 && n >= 0 && batch >= 0 && MakePlan(jobz, econ, m, n, batch, batched, plan);
    const int workspaceExtent = planned ? std::max(lwork, static_cast<int>(plan.total)) : lwork;
    // SOLVER_PARAM_CHECK evaluates this only on failure, including failures
    // before the full buffer validation. Never write diagnostics through an alias.
    const Buffers<T> buffers{a, lda, s, u, ldu, v, ldv, work, info};
    const auto diagnosticInfo = [&]()
    { return buffers.DiagnosticInfo(jobz, econ, m, n, batch, batched, workspaceExtent); };
    SOLVER_PARAM_CHECK(diagnosticInfo(), QRHostOutput(params), paramsIndex,
                       "Gesvdj: params must be a non-null Host pointer");
    const int bad = CheckScalar(jobz, econ, m, n, lda, ldu, ldv, batch, batched);
    SOLVER_PARAM_CHECK(diagnosticInfo(), bad == 0, bad == 0 ? 1 : bad, "Gesvdj: invalid scalar argument");

    SOLVER_PARAM_CHECK(diagnosticInfo(), planned, lworkIndex, "Gesvdj: workspace element count overflows int32");
    aclrtStream stream = nullptr;
    const aclsolverStatus_t streamStatus = ResolveEntryStream(handle, stream);
    SOLVER_ECHECK(streamStatus == ACLSOLVER_STATUS_SUCCESS, "Gesvdj: handle has no valid bound stream", streamStatus);
    if (batched && batch == 0)
    {
        params->RecordBatched();
        return ACLSOLVER_STATUS_SUCCESS;
    }
    SOLVER_PARAM_CHECK(diagnosticInfo(), static_cast<int64_t>(lwork) >= plan.total, lworkIndex,
                       "Gesvdj: lwork is smaller than the matching bufferSize result");

    const auto status = ValidateBuffers(buffers, plan, diagnosticInfo);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    return LaunchSolver(stream, plan, work, params, launch);
}
}  // namespace GesvdjHost

#endif  // ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_HOST_H
