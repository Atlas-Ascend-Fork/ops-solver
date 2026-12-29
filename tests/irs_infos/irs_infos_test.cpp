/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclsolver_irs_infos_internal.h"
#include "cann_ops_solver.h"

namespace
{
#ifdef OPS_SOLVER_IRS_ASCEND950
bool TestCreateAndQueries()
{
    aclsolverDnIRSInfos_t infos = nullptr;
    int niters = -1;
    int outerNiters = -1;
    int maxIters = -1;
    void* history = reinterpret_cast<void*>(0x1);
    return aclsolverDnIRSInfosCreate(nullptr) == ACLSOLVER_STATUS_INVALID_VALUE &&
           aclsolverDnIRSInfosCreate(&infos) == ACLSOLVER_STATUS_SUCCESS && infos != nullptr &&
           aclsolverDnIRSInfosGetNiters(infos, &niters) == ACLSOLVER_STATUS_SUCCESS && niters == 0 &&
           aclsolverDnIRSInfosGetOuterNiters(infos, &outerNiters) == ACLSOLVER_STATUS_SUCCESS && outerNiters == 0 &&
           aclsolverDnIRSInfosGetMaxIters(infos, &maxIters) == ACLSOLVER_STATUS_SUCCESS && maxIters == 0 &&
           aclsolverDnIRSInfosGetNiters(nullptr, &niters) == ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED &&
           aclsolverDnIRSInfosGetResidualHistory(infos, &history) == ACLSOLVER_STATUS_INVALID_VALUE &&
           history == reinterpret_cast<void*>(0x1) &&
           aclsolverDnIRSInfosRequestResidual(infos) == ACLSOLVER_STATUS_SUCCESS &&
           aclsolverDnIRSInfosGetResidualHistory(infos, &history) == ACLSOLVER_STATUS_SUCCESS && history == nullptr &&
           aclsolverDnIRSInfosDestroy(infos) == ACLSOLVER_STATUS_SUCCESS &&
           aclsolverDnIRSInfosDestroy(nullptr) == ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
}

bool CheckRecordedResult(aclsolverDnIRSInfos_t infos)
{
    int niters = -1;
    int outerNiters = -1;
    int maxIters = -1;
    void* history = nullptr;
    return aclsolverDnIRSInfosGetResidualHistory(infos, &history) == ACLSOLVER_STATUS_SUCCESS &&
           history == infos->residualHistory && history != nullptr && static_cast<float*>(history)[0] == 0.0f &&
           static_cast<float*>(history)[1] == 3.0f && static_cast<float*>(history)[2] == 0.0f &&
           static_cast<float*>(history)[3] == 1.0f && static_cast<float*>(history)[4] == 0.125f &&
           static_cast<float*>(history)[5] == 0.0f &&
           aclsolverDnIRSInfosGetNiters(infos, &niters) == ACLSOLVER_STATUS_SUCCESS && niters == 3 &&
           aclsolverDnIRSInfosGetOuterNiters(infos, &outerNiters) == ACLSOLVER_STATUS_SUCCESS && outerNiters == 1 &&
           aclsolverDnIRSInfosGetMaxIters(infos, &maxIters) == ACLSOLVER_STATUS_SUCCESS && maxIters == 2;
}

bool TestSolverRecording()
{
    aclsolverDnIRSInfos_t infos = nullptr;
    if (aclsolverDnIRSInfosCreate(&infos) != ACLSOLVER_STATUS_SUCCESS || infos == nullptr)
    {
        return false;
    }
    const bool requested = aclsolverDnIRSInfosRequestResidual(infos) == ACLSOLVER_STATUS_SUCCESS;
    const bool began = requested && irs_infos::BeginSolve(infos, 2, ACLSOLVER_PREC_R_32F) == ACLSOLVER_STATUS_SUCCESS;
    const bool recorded = began && irs_infos::RecordResidual(infos, 0, 0, 1.0) == ACLSOLVER_STATUS_SUCCESS &&
                          irs_infos::RecordResidual(infos, 1, 3, 0.125) == ACLSOLVER_STATUS_SUCCESS;
    irs_infos::CompleteSolve(infos, 3, 1);
    const bool valid = recorded && CheckRecordedResult(infos);
    const bool destroyed = aclsolverDnIRSInfosDestroy(infos) == ACLSOLVER_STATUS_SUCCESS;
    return requested && began && recorded && valid && destroyed &&
           aclsolverDnIRSInfosDestroy(nullptr) == ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED;
}
#else
bool TestUnsupportedBuild()
{
    aclsolverDnIRSInfos_t infos = nullptr;
    int value = 0;
    void* history = nullptr;
    return aclsolverDnIRSInfosCreate(&infos) == ACLSOLVER_STATUS_ARCH_MISMATCH && infos == nullptr &&
           aclsolverDnIRSInfosDestroy(nullptr) == ACLSOLVER_STATUS_ARCH_MISMATCH &&
           aclsolverDnIRSInfosGetNiters(nullptr, &value) == ACLSOLVER_STATUS_ARCH_MISMATCH &&
           aclsolverDnIRSInfosGetOuterNiters(nullptr, &value) == ACLSOLVER_STATUS_ARCH_MISMATCH &&
           aclsolverDnIRSInfosGetMaxIters(nullptr, &value) == ACLSOLVER_STATUS_ARCH_MISMATCH &&
           aclsolverDnIRSInfosRequestResidual(nullptr) == ACLSOLVER_STATUS_ARCH_MISMATCH &&
           aclsolverDnIRSInfosGetResidualHistory(nullptr, &history) == ACLSOLVER_STATUS_ARCH_MISMATCH;
}
#endif
}  // namespace

int main()
{
#ifdef OPS_SOLVER_IRS_ASCEND950
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS)
    {
        aclFinalize();
        return 1;
    }
    const bool passed = TestCreateAndQueries() && TestSolverRecording();
    const auto reset = aclrtResetDevice(0);
    const auto finalized = aclFinalize();
    return passed && reset == ACL_SUCCESS && finalized == ACL_SUCCESS ? 0 : 1;
#else
    return TestUnsupportedBuild() ? 0 : 1;
#endif
}
