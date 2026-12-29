# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for the deterministic mode APIs."""

import shutil
import subprocess
from pathlib import Path

import pytest

from common import host_api

ROOT = Path(__file__).resolve().parents[2]

AUXILIARY_SOURCE = ROOT / "src" / "utils" / "aclsolver_auxiliary.cpp"

DETERMINISTIC_PREAMBLE = r"""
#include <cstdio>
using aclrtStream = void*;
using aclsolverHandle_t = void*;
using aclsolverStatus_t = int;
constexpr int ACLSOLVER_STATUS_SUCCESS = 0,
              ACLSOLVER_STATUS_INVALID_VALUE = 3,
              ACLSOLVER_STATUS_HANDLE_IS_NULLPTR = 9;
enum aclsolverDeterministicMode_t
{
    ACLSOLVER_DETERMINISTIC_RESULTS = 1,
    ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS = 2
};
struct _aclsolver_handle
{
    aclrtStream stream;
    aclsolverDeterministicMode_t deterministicMode = ACLSOLVER_DETERMINISTIC_RESULTS;
};
inline _aclsolver_handle* ToInternal(aclsolverHandle_t handle) {
    return reinterpret_cast<_aclsolver_handle*>(handle);
}
namespace Cholesky {
inline aclsolverStatus_t ReportError(aclsolverStatus_t status, const char*) { return status; }
}
constexpr int ACL_SUCCESS = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0;
struct aclMemLocation { int type; unsigned long long id; };
struct aclrtPtrAttributes { aclMemLocation location; };
inline void* devicePointer = nullptr;
inline int aclrtPointerGetAttributes(const void* pointer, aclrtPtrAttributes* attributes) {
    if (pointer != devicePointer) return 1;
    attributes->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    return ACL_SUCCESS;
}
"""


def extract_auxiliary(marker, terminator="\n    }\n"):
    """Return the function text that starts at marker, taken verbatim from the production source."""
    text = AUXILIARY_SOURCE.read_text(encoding="utf-8")
    start = text.index(marker)
    end = text.index(terminator, start) + len(terminator)
    return text[start:end]


def test_deterministic_mode_c_header(tmp_path):
    """公开头文件提供确定性模式枚举及 Set/Get 原型。"""
    host_api.compile_c_header(
        tmp_path,
        r"""
_Static_assert(ACLSOLVER_DETERMINISTIC_RESULTS == 1, "deterministic mode value");
_Static_assert(ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS == 2, "non-deterministic mode value");
aclsolverStatus_t (*set_mode)(aclsolverHandle_t, aclsolverDeterministicMode_t) =
    aclsolverDnSetDeterministicMode;
aclsolverStatus_t (*get_mode)(aclsolverHandle_t, aclsolverDeterministicMode_t*) =
    aclsolverDnGetDeterministicMode;
""",
    )


DETERMINISTIC_DRIVER = r"""
int main() {
    _aclsolver_handle handle{};
    aclsolverDeterministicMode_t mode = static_cast<aclsolverDeterministicMode_t>(0);
    int getDefault = aclsolverDnGetDeterministicMode(&handle, &mode);
    int defaultMode = mode;
    int setNonDeterministic =
        aclsolverDnSetDeterministicMode(&handle, ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS);
    int getNonDeterministic = aclsolverDnGetDeterministicMode(&handle, &mode);
    int nonDeterministicMode = mode;
    int invalidSet = aclsolverDnSetDeterministicMode(
        &handle, static_cast<aclsolverDeterministicMode_t>(3));
    int modeAfterInvalidSet = handle.deterministicMode;
    int nullHandleSet = aclsolverDnSetDeterministicMode(nullptr, ACLSOLVER_DETERMINISTIC_RESULTS);
    int nullHandleGet = aclsolverDnGetDeterministicMode(nullptr, &mode);
    int nullMode = aclsolverDnGetDeterministicMode(&handle, nullptr);
    devicePointer = &mode;
    int deviceMode = aclsolverDnGetDeterministicMode(&handle, &mode);
    devicePointer = nullptr;
    int setDeterministic =
        aclsolverDnSetDeterministicMode(&handle, ACLSOLVER_DETERMINISTIC_RESULTS);
    int getDeterministic = aclsolverDnGetDeterministicMode(&handle, &mode);
    std::printf("RESULT %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n", getDefault,
                defaultMode, setNonDeterministic, getNonDeterministic, nonDeterministicMode,
                invalidSet, modeAfterInvalidSet, nullHandleSet, nullHandleGet, nullMode,
                deviceMode, setDeterministic, getDeterministic, mode);
    return 0;
}
"""


def test_deterministic_mode_set_get_and_guards(tmp_path):
    """默认确定性模式、Set/Get 往返、非法枚举与空/Device 输出守卫。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip(
            "Host g++ is required to run the extracted deterministic mode functions"
        )
    source = tmp_path / "deterministic_mode.cpp"
    source.write_text(
        DETERMINISTIC_PREAMBLE
        + extract_auxiliary("inline bool PointsToDeviceMemory(", "\n}\n")
        + extract_auxiliary("inline bool IsSupportedDeterministicMode(", "\n}\n")
        + extract_auxiliary("aclsolverStatus_t aclsolverDnSetDeterministicMode(")
        + extract_auxiliary("aclsolverStatus_t aclsolverDnGetDeterministicMode(")
        + DETERMINISTIC_DRIVER,
        encoding="utf-8",
    )
    binary = tmp_path / "deterministic_mode"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True
    )
    # RESULT <Get 默认> <默认值=1> <Set 非确定性> <Get 非确定性> <读回值=2>
    #        <非法模式 Set=INVALID_VALUE> <非法 Set 后保持 2> <空 handle Set=HANDLE_IS_NULLPTR>
    #        <空 handle Get=HANDLE_IS_NULLPTR> <空输出 Get=INVALID_VALUE>
    #        <Device 输出 Get=INVALID_VALUE> <Set 确定性> <Get 确定性> <最终值=1>
    assert completed.stdout.split() == [
        "RESULT",
        "0",
        "1",
        "0",
        "0",
        "2",
        "3",
        "2",
        "9",
        "9",
        "3",
        "3",
        "0",
        "0",
        "1",
    ], completed.stdout + completed.stderr
