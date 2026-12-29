# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for the IRS result object (IRSInfos) APIs."""

import shutil
import subprocess
from pathlib import Path

import pytest

from common import host_api

ROOT = Path(__file__).resolve().parents[2]

IRS_INFOS_SOURCES = [ROOT / "src" / "irs_infos" / "irs_infos.cpp"]


@pytest.fixture(scope="module")
def acl_stub(tmp_path_factory):
    build = tmp_path_factory.mktemp("irs_infos")
    acl = build / "acl"
    acl.mkdir()
    (acl / "acl_rt.h").write_text(
        "#pragma once\ntypedef int aclError;\ntypedef void* aclrtStream;\n",
        encoding="utf-8",
    )
    (acl / "acl.h").write_text(
        """#pragma once
#include "acl_rt.h"
using aclrtContext = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 2;
struct aclMemLocation { int type; unsigned long long id; };
struct aclrtPtrAttributes { aclMemLocation location; };
namespace Mock
{
inline int token = 0;
inline int calls = 0;
inline bool hasContext = true;
inline int contextStatus = ACL_SUCCESS;
inline const char* soc = "Ascend950PR";
inline const void* devicePointer = nullptr;
inline const void* failingPointer = nullptr;
}  // namespace Mock
inline aclError aclrtGetCurrentContext(aclrtContext* context)
{
    ++Mock::calls;
    *context = Mock::hasContext ? &Mock::token : nullptr;
    return Mock::contextStatus;
}
inline const char* aclrtGetSocName()
{
    ++Mock::calls;
    return Mock::soc;
}
inline aclError aclrtPointerGetAttributes(const void* pointer, aclrtPtrAttributes* attributes)
{
    ++Mock::calls;
    if (pointer == Mock::failingPointer)
    {
        return 1;
    }
    attributes->location.type =
        pointer == Mock::devicePointer ? ACL_MEM_LOCATION_TYPE_DEVICE : ACL_MEM_LOCATION_TYPE_HOST;
    return ACL_SUCCESS;
}
""",
        encoding="utf-8",
    )
    return build


def compile_driver(acl_stub, tmp_path, driver, ascend950):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Host C++ compiler is required for the IRSInfos tests")
    source = tmp_path / f"driver_{'950' if ascend950 else 'stub'}.cpp"
    source.write_text(driver, encoding="utf-8")
    binary = tmp_path / source.stem
    command = [
        compiler,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{acl_stub}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src' / 'irs_infos'}",
        *map(str, IRS_INFOS_SOURCES),
        str(source),
        "-o",
        str(binary),
    ]
    if ascend950:
        command.insert(1, "-DOPS_SOLVER_IRS_ASCEND950=1")
    subprocess.run(command, check=True, timeout=120)
    return binary


def test_irs_infos_c_header(tmp_path):
    host_api.compile_c_header(
        tmp_path,
        r"""
_Static_assert(ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED == 15, "IRS infos status value");
aclsolverStatus_t (*create_api)(aclsolverDnIRSInfos_t*) = aclsolverDnIRSInfosCreate;
aclsolverStatus_t (*destroy_api)(aclsolverDnIRSInfos_t) = aclsolverDnIRSInfosDestroy;
aclsolverStatus_t (*get_niters)(aclsolverDnIRSInfos_t, int*) = aclsolverDnIRSInfosGetNiters;
aclsolverStatus_t (*get_outer)(aclsolverDnIRSInfos_t, int*) = aclsolverDnIRSInfosGetOuterNiters;
aclsolverStatus_t (*get_max)(aclsolverDnIRSInfos_t, int*) = aclsolverDnIRSInfosGetMaxIters;
aclsolverStatus_t (*request)(aclsolverDnIRSInfos_t) = aclsolverDnIRSInfosRequestResidual;
aclsolverStatus_t (*history)(aclsolverDnIRSInfos_t, void**) =
    aclsolverDnIRSInfosGetResidualHistory;
""",
    )


ASCEND950_DRIVER = r"""
#include <cstdio>
#include "cann_ops_solver.h"

int main()
{
    aclsolverDnIRSInfos_t infos = nullptr;
    aclsolverDnIRSInfos_t other = nullptr;
    int value = 123;

    // Environment failures precede object validation.
    Mock::hasContext = false;
    int createNoContext = aclsolverDnIRSInfosCreate(&infos);
    Mock::hasContext = true;
    Mock::soc = "Ascend910B";
    int createWrongSoc = aclsolverDnIRSInfosCreate(&infos);
    Mock::soc = "Ascend950DT";

    // Output pointer guards for Create.
    int createNullOut = aclsolverDnIRSInfosCreate(nullptr);
    Mock::devicePointer = &infos;
    int createDeviceOut = aclsolverDnIRSInfosCreate(&infos);
    Mock::devicePointer = nullptr;
    Mock::failingPointer = &infos;
    int createFailedOut = aclsolverDnIRSInfosCreate(&infos);
    Mock::failingPointer = nullptr;

    int create = aclsolverDnIRSInfosCreate(&infos);
    aclsolverDnIRSInfos_t first = infos;
    int createAgain = aclsolverDnIRSInfosCreate(&infos);
    int createSecond = aclsolverDnIRSInfosCreate(&other);

    // Defaults and guard checks for the integer queries.
    int niters = 111;
    int outer = 222;
    int maxIters = 333;
    int getDefaultNiters = aclsolverDnIRSInfosGetNiters(infos, &niters);
    int getDefaultOuter = aclsolverDnIRSInfosGetOuterNiters(infos, &outer);
    int getDefaultMax = aclsolverDnIRSInfosGetMaxIters(infos, &maxIters);
    int nullInfosNiters = aclsolverDnIRSInfosGetNiters(nullptr, &value);
    int nullOutNiters = aclsolverDnIRSInfosGetNiters(infos, nullptr);
    value = 123;
    Mock::devicePointer = &value;
    int deviceOutNiters = aclsolverDnIRSInfosGetNiters(infos, &value);
    int afterDeviceNiters = value;
    Mock::devicePointer = nullptr;
    Mock::failingPointer = &value;
    int failedOutOuter = aclsolverDnIRSInfosGetOuterNiters(infos, &value);
    int afterFailedOuter = value;
    Mock::failingPointer = nullptr;
    Mock::devicePointer = &value;
    int deviceOutMax = aclsolverDnIRSInfosGetMaxIters(infos, &value);
    Mock::devicePointer = nullptr;

    // Residual history requires an explicit request.
    void* residual = reinterpret_cast<void*>(0x1234);
    int historyBeforeRequest = aclsolverDnIRSInfosGetResidualHistory(other, &residual);
    void* historyAfterInvalid = residual;
    int requestNull = aclsolverDnIRSInfosRequestResidual(nullptr);
    int request = aclsolverDnIRSInfosRequestResidual(other);
    int historyNullInfos = aclsolverDnIRSInfosGetResidualHistory(nullptr, &residual);
    int historyNullOut = aclsolverDnIRSInfosGetResidualHistory(other, nullptr);
    Mock::devicePointer = &residual;
    int historyDeviceOut = aclsolverDnIRSInfosGetResidualHistory(other, &residual);
    Mock::devicePointer = nullptr;
    Mock::failingPointer = &residual;
    int historyFailedOut = aclsolverDnIRSInfosGetResidualHistory(other, &residual);
    Mock::failingPointer = nullptr;
    int historyGet = aclsolverDnIRSInfosGetResidualHistory(other, &residual);
    int historyIsNull = residual == nullptr;

    // Queries require an active context and an Ascend 950 SoC.
    Mock::hasContext = false;
    int contextFailNiters = aclsolverDnIRSInfosGetNiters(infos, &value);
    int contextFailRequest = aclsolverDnIRSInfosRequestResidual(infos);
    int contextFailHistory = aclsolverDnIRSInfosGetResidualHistory(other, &residual);
    Mock::hasContext = true;
    Mock::soc = "Ascend910B";
    int socFailOuter = aclsolverDnIRSInfosGetOuterNiters(infos, &value);
    int socFailMax = aclsolverDnIRSInfosGetMaxIters(infos, &value);
    Mock::hasContext = false;
    int destroyAfterReset = aclsolverDnIRSInfosDestroy(infos);
    Mock::hasContext = true;
    Mock::soc = "Ascend950PR";
    int destroyOther = aclsolverDnIRSInfosDestroy(other);
    int destroyNull = aclsolverDnIRSInfosDestroy(nullptr);

    std::printf(
        "RESULT %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d "
        "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
        createNoContext, createWrongSoc, createNullOut, createDeviceOut, createFailedOut, create,
        first != nullptr, createAgain, createSecond, infos == first, other != first && other != nullptr,
        getDefaultNiters, niters, getDefaultOuter, outer, getDefaultMax, maxIters, nullInfosNiters,
        nullOutNiters, deviceOutNiters, afterDeviceNiters, failedOutOuter, afterFailedOuter,
        deviceOutMax, historyBeforeRequest, historyAfterInvalid == reinterpret_cast<void*>(0x1234),
        requestNull, request, historyNullInfos, historyNullOut, historyDeviceOut, historyFailedOut,
        historyGet, historyIsNull, contextFailNiters, contextFailRequest, contextFailHistory,
        socFailOuter, socFailMax, destroyAfterReset, destroyOther, destroyNull);
    return 0;
}
"""


def test_irs_infos_lifecycle_and_guards(acl_stub, tmp_path):
    binary = compile_driver(acl_stub, tmp_path, ASCEND950_DRIVER, ascend950=True)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True, timeout=30
    )
    fields = completed.stdout.split()
    assert fields == [
        "RESULT",
        "1",
        "8",
        "3",
        "3",
        "6",
        "0",
        "1",
        "3",
        "0",
        "1",
        "1",
        "0",
        "0",
        "0",
        "0",
        "0",
        "0",
        "15",
        "3",
        "3",
        "123",
        "6",
        "123",
        "3",
        "3",
        "1",
        "15",
        "0",
        "15",
        "3",
        "3",
        "6",
        "0",
        "1",
        "1",
        "1",
        "1",
        "8",
        "8",
        "0",
        "0",
        "15",
    ], completed.stdout + completed.stderr


UNSUPPORTED_DRIVER = r"""
#include <cstdio>
#include "cann_ops_solver.h"

int main()
{
    aclsolverDnIRSInfos_t infos = nullptr;
    int value = 0;
    void* history = nullptr;
    int r[7] = {
        aclsolverDnIRSInfosCreate(&infos),
        aclsolverDnIRSInfosDestroy(nullptr),
        aclsolverDnIRSInfosGetNiters(nullptr, &value),
        aclsolverDnIRSInfosGetOuterNiters(nullptr, &value),
        aclsolverDnIRSInfosGetMaxIters(nullptr, &value),
        aclsolverDnIRSInfosRequestResidual(nullptr),
        aclsolverDnIRSInfosGetResidualHistory(nullptr, &history),
    };
    std::printf("RESULT %d %d %d %d %d %d %d %d\n", r[0], r[1], r[2], r[3], r[4], r[5], r[6],
                Mock::calls);
    return 0;
}
"""


def test_irs_infos_unsupported_build(acl_stub, tmp_path):
    binary = compile_driver(acl_stub, tmp_path, UNSUPPORTED_DRIVER, ascend950=False)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True, timeout=30
    )
    assert completed.stdout.split() == ["RESULT", *("8" * 7), "0"], (
        completed.stdout + completed.stderr
    )


INTERNAL_DRIVER = r"""
#include <climits>
#include <cstdio>
#include <sys/resource.h>

#include "aclsolver_irs_infos_internal.h"
#include "cann_ops_solver.h"

static int failures = 0;

#define CHECK(condition)                                                   \
    do                                                                     \
    {                                                                      \
        if (!(condition))                                                  \
        {                                                                  \
            std::printf("FAIL line %d: %s\n", __LINE__, #condition);       \
            ++failures;                                                    \
        }                                                                  \
    } while (0)

int main()
{
    aclsolverDnIRSInfos_t infos = nullptr;
    CHECK(aclsolverDnIRSInfosCreate(&infos) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(infos != nullptr);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Empty);
    CHECK(!infos->HasResult());
    CHECK(!infos->IsResidualRequested());

    // CompleteSolve before BeginSolve is ignored.
    irs_infos::CompleteSolve(infos, 9, 8);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Empty);
    int niters = 111;
    int outerNiters = 222;
    int maxIters = 333;
    CHECK(aclsolverDnIRSInfosGetNiters(infos, &niters) == ACLSOLVER_STATUS_SUCCESS && niters == 0);
    CHECK(aclsolverDnIRSInfosGetOuterNiters(infos, &outerNiters) == ACLSOLVER_STATUS_SUCCESS &&
          outerNiters == 0);
    CHECK(aclsolverDnIRSInfosGetMaxIters(infos, &maxIters) == ACLSOLVER_STATUS_SUCCESS &&
          maxIters == 0);

    // Recording without a residual request is a no-op; null infos is rejected.
    CHECK(irs_infos::RecordResidual(infos, 0, 1, 2.0) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(irs_infos::RecordResidual(nullptr, 0, 1, 2.0) == ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED);
    CHECK(irs_infos::BeginSolve(nullptr, 1, ACLSOLVER_PREC_R_32F) ==
          ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED);

    // A solve without residual request snapshots maxIters and keeps signed niters.
    CHECK(irs_infos::BeginSolve(infos, 7, ACLSOLVER_PREC_R_32F) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Running);
    CHECK(infos->maxIters == 7);
    CHECK(infos->residualHistory == nullptr);
    void* history = reinterpret_cast<void*>(0x1234);
    CHECK(aclsolverDnIRSInfosGetResidualHistory(infos, &history) == ACLSOLVER_STATUS_INVALID_VALUE);
    CHECK(history == reinterpret_cast<void*>(0x1234));
    CHECK(irs_infos::RecordResidual(infos, 0, 0, 1.0) == ACLSOLVER_STATUS_SUCCESS);
    irs_infos::CompleteSolve(infos, -7, 2);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Ready);
    CHECK(infos->HasResult());
    CHECK(infos->resultStatus == ACLSOLVER_STATUS_SUCCESS);
    CHECK(aclsolverDnIRSInfosGetNiters(infos, &niters) == ACLSOLVER_STATUS_SUCCESS && niters == -7);
    CHECK(aclsolverDnIRSInfosGetOuterNiters(infos, &outerNiters) == ACLSOLVER_STATUS_SUCCESS &&
          outerNiters == 2);
    CHECK(aclsolverDnIRSInfosGetMaxIters(infos, &maxIters) == ACLSOLVER_STATUS_SUCCESS &&
          maxIters == 7);

    // Requesting residual history allocates (maxIters + 1, 2) FP32 storage on the next solve.
    CHECK(aclsolverDnIRSInfosRequestResidual(infos) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(infos->IsResidualRequested());
    CHECK(irs_infos::ResidualElementSize(ACLSOLVER_PREC_R_32F) == sizeof(float));
    CHECK(irs_infos::ResidualElementSize(ACLSOLVER_PREC_C_32F) == sizeof(float));
    CHECK(irs_infos::ResidualElementSize(ACLSOLVER_PREC_R_64F) == sizeof(double));
    CHECK(irs_infos::ResidualElementSize(ACLSOLVER_PREC_C_64F) == sizeof(double));
    CHECK(irs_infos::ResidualElementSize(ACLSOLVER_PREC_R_16F) == 0);
    CHECK(irs_infos::RecordResidual(infos, 0, 0, 1.0) == ACLSOLVER_STATUS_INVALID_VALUE);
    CHECK(irs_infos::BeginSolve(infos, 3, ACLSOLVER_PREC_R_32F) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Running);
    CHECK(infos->maxIters == 3);
    CHECK(infos->niters == 0 && infos->outerNiters == 0);
    CHECK(infos->residualHistory != nullptr);
    CHECK(infos->residualHistoryBytes == 4U * 2U * sizeof(float));
    CHECK(infos->residualElementSize == sizeof(float));
    float* history32 = static_cast<float*>(infos->residualHistory);
    for (int i = 0; i < 8; ++i)
    {
        CHECK(history32[i] == 0.0f);
    }
    history = nullptr;
    CHECK(aclsolverDnIRSInfosGetResidualHistory(infos, &history) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(history == infos->residualHistory);
    CHECK(irs_infos::RecordResidual(infos, 0, 0, 1.5) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(irs_infos::RecordResidual(infos, 1, 4, 0.25) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(irs_infos::RecordResidual(infos, 4, 4, 0.0) == ACLSOLVER_STATUS_INVALID_VALUE);
    CHECK(irs_infos::RecordResidual(infos, -1, 4, 0.0) == ACLSOLVER_STATUS_INVALID_VALUE);
    CHECK(history32[0] == 0.0f && history32[1] == 4.0f);
    CHECK(history32[2] == 0.0f && history32[3] == 0.0f);
    CHECK(history32[4] == 1.5f && history32[5] == 0.25f && history32[6] == 0.0f);
    irs_infos::CompleteSolve(infos, 4, 1);
    CHECK(aclsolverDnIRSInfosGetNiters(infos, &niters) == ACLSOLVER_STATUS_SUCCESS && niters == 4);
    CHECK(aclsolverDnIRSInfosGetOuterNiters(infos, &outerNiters) == ACLSOLVER_STATUS_SUCCESS &&
          outerNiters == 1);
    CHECK(aclsolverDnIRSInfosGetMaxIters(infos, &maxIters) == ACLSOLVER_STATUS_SUCCESS &&
          maxIters == 3);

    // Reusing infos overwrites the result and reallocates FP64 history with the new layout.
    CHECK(infos->IsResidualRequested());
    CHECK(irs_infos::BeginSolve(infos, 2, ACLSOLVER_PREC_C_64F) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(infos->residualHistory != nullptr);
    CHECK(infos->residualHistoryBytes == 3U * 2U * sizeof(double));
    CHECK(infos->residualElementSize == sizeof(double));
    double* history64 = static_cast<double*>(infos->residualHistory);
    for (int i = 0; i < 6; ++i)
    {
        CHECK(history64[i] == 0.0);
    }
    CHECK(irs_infos::RecordResidual(infos, 0, 0, 1.25) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(irs_infos::RecordResidual(infos, 1, 3, 0.5) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(history64[0] == 0.0 && history64[1] == 3.0 && history64[2] == 0.0);
    CHECK(history64[3] == 1.25 && history64[4] == 0.5 && history64[5] == 0.0);
    irs_infos::CompleteSolve(infos, 3, 1);
    CHECK(aclsolverDnIRSInfosGetMaxIters(infos, &maxIters) == ACLSOLVER_STATUS_SUCCESS &&
          maxIters == 2);

    // A failed solve discards partial history and blocks completion until the next BeginSolve.
    CHECK(irs_infos::BeginSolve(infos, 4, ACLSOLVER_PREC_R_64F) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(irs_infos::RecordResidual(infos, 0, 0, 2.0) == ACLSOLVER_STATUS_SUCCESS);
    irs_infos::FailSolve(infos, ACLSOLVER_STATUS_EXECUTION_FAILED);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Failed);
    CHECK(!infos->HasResult());
    CHECK(infos->resultStatus == ACLSOLVER_STATUS_EXECUTION_FAILED);
    CHECK(infos->residualHistory == nullptr && infos->residualHistoryBytes == 0);
    history = reinterpret_cast<void*>(0x1);
    CHECK(aclsolverDnIRSInfosGetResidualHistory(infos, &history) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(history == nullptr);
    CHECK(aclsolverDnIRSInfosGetNiters(infos, &niters) == ACLSOLVER_STATUS_SUCCESS && niters == 0);
    CHECK(irs_infos::RecordResidual(infos, 0, 0, 3.0) == ACLSOLVER_STATUS_EXECUTION_FAILED);
    irs_infos::CompleteSolve(infos, 10, 5);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Failed);
    CHECK(infos->niters == 0 && infos->outerNiters == 0);
    irs_infos::FailSolve(infos, ACLSOLVER_STATUS_SUCCESS);
    CHECK(infos->resultStatus == ACLSOLVER_STATUS_EXECUTION_FAILED);

    // Invalid residual precision or negative iteration limit fails before allocation.
    CHECK(irs_infos::BeginSolve(infos, 5, ACLSOLVER_PREC_NOT_SET) ==
          ACLSOLVER_STATUS_IRS_PARAMS_INVALID);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Failed);
    CHECK(infos->resultStatus == ACLSOLVER_STATUS_IRS_PARAMS_INVALID);
    CHECK(infos->residualHistory == nullptr);
    CHECK(irs_infos::BeginSolve(infos, 5, ACLSOLVER_PREC_R_16F) ==
          ACLSOLVER_STATUS_IRS_PARAMS_INVALID);
    CHECK(irs_infos::BeginSolve(infos, -1, ACLSOLVER_PREC_R_32F) ==
          ACLSOLVER_STATUS_IRS_PARAMS_INVALID);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Failed);

    // A later valid solve recovers from failure.
    CHECK(irs_infos::BeginSolve(infos, 1, ACLSOLVER_PREC_R_32F) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(infos->state == aclsolverDnIRSInfos::State::Running);
    CHECK(infos->residualHistory != nullptr);
    irs_infos::CompleteSolve(infos, 1, 1);
    CHECK(infos->HasResult());
    CHECK(aclsolverDnIRSInfosDestroy(infos) == ACLSOLVER_STATUS_SUCCESS);

    // A process address-space limit forces the residual history allocation to fail.
    aclsolverDnIRSInfos_t limited = nullptr;
    CHECK(aclsolverDnIRSInfosCreate(&limited) == ACLSOLVER_STATUS_SUCCESS);
    CHECK(aclsolverDnIRSInfosRequestResidual(limited) == ACLSOLVER_STATUS_SUCCESS);
    struct rlimit limit;
    limit.rlim_cur = 128ULL * 1024ULL * 1024ULL;
    limit.rlim_max = RLIM_INFINITY;
    if (setrlimit(RLIMIT_AS, &limit) == 0)
    {
        CHECK(irs_infos::BeginSolve(limited, INT_MAX, ACLSOLVER_PREC_R_64F) ==
              ACLSOLVER_STATUS_ALLOC_FAILED);
        CHECK(limited->state == aclsolverDnIRSInfos::State::Failed);
        CHECK(limited->resultStatus == ACLSOLVER_STATUS_ALLOC_FAILED);
        CHECK(limited->residualHistory == nullptr && limited->residualHistoryBytes == 0);
        int snapshot = 0;
        CHECK(aclsolverDnIRSInfosGetMaxIters(limited, &snapshot) == ACLSOLVER_STATUS_SUCCESS &&
              snapshot == INT_MAX);
        CHECK(aclsolverDnIRSInfosDestroy(limited) == ACLSOLVER_STATUS_SUCCESS);
    }
    else
    {
        CHECK(aclsolverDnIRSInfosDestroy(limited) == ACLSOLVER_STATUS_SUCCESS);
    }

    std::printf("FAILURES %d\n", failures);
    return failures == 0 ? 0 : 1;
}
"""


def test_irs_infos_solver_recording(acl_stub, tmp_path):
    binary = compile_driver(acl_stub, tmp_path, INTERNAL_DRIVER, ascend950=True)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=False, timeout=30
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
