# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cheevj_test 命令行整数解析的 Host 回归（#1009）：测试程序在 Host 编译，算子与运行时打桩。"""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
# 与 tests/host/test_getrs_cleanup.py 的 neg 用例同款运行时桩：空 handle / 未绑定流的 handle 被
# 入口以 ACL_ERROR_INVALID_PARAM 拒绝，SetStream(nullptr) 返回 ACLSOLVER_STATUS_INVALID_VALUE
ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 1;
struct aclFloat16 { unsigned short val; };
inline float aclFloat16ToFloat(aclFloat16 value) {
    return static_cast<float>(value.val);
}
inline int aclInit(const char*) { return ACL_SUCCESS; }
inline int aclFinalize() { return ACL_SUCCESS; }
inline int aclrtSetDevice(int) { return ACL_SUCCESS; }
inline int aclrtResetDevice(int) { return ACL_SUCCESS; }
inline int aclrtCreateStream(aclrtStream* stream) {
    static int token = 0;
    *stream = &token;
    return ACL_SUCCESS;
}
inline int aclrtDestroyStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtMallocHost(void** pointer, size_t size) {
    *pointer = new char[size]();
    return ACL_SUCCESS;
}
inline int aclrtFreeHost(void* pointer) {
    delete[] static_cast<char*>(pointer);
    return ACL_SUCCESS;
}
inline const char* aclGetRecentErrMsg() { return nullptr; }
"""
SOLVER_STUB = r"""#include "cann_ops_solver.h"
struct CheevjHandle { bool bound; };
static aclError Guard(aclsolverHandle_t handle) {
    if (handle == nullptr || !static_cast<CheevjHandle*>(handle)->bound) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}
aclsolverStatus_t aclsolverCreate(aclsolverHandle_t* handle) {
    *handle = new CheevjHandle{false};
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle) {
    delete static_cast<CheevjHandle*>(handle);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t handle,
                                      aclrtStream stream) {
    if (stream == nullptr) return ACLSOLVER_STATUS_INVALID_VALUE;
    static_cast<CheevjHandle*>(handle)->bound = true;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclError aclsolverCheevj(aclsolverHandle_t handle, aclsolverEigMode_t,
                         aclsolverFillMode_t, const int64_t, std::complex<float>*,
                         const int64_t, float*, int32_t* info) {
    if (info != nullptr) *info = 0;
    return Guard(handle);
}
"""
INVALID_CLI = "invalid integer CLI argument"
STREAM_GUARD_SUCCESS = "[Success] stream guard negative cases rejected as expected."


@pytest.fixture(scope="module")
def cheevj_test(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required to build cheevj_test on Host")
    directory = tmp_path_factory.mktemp("cheevj")
    (directory / "acl").mkdir()
    (directory / "acl/acl.h").write_text(ACL_STUB)
    (directory / "stub.cpp").write_text(SOLVER_STUB)
    binary = directory / "cheevj_test"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(directory),
            "-I" + str(ROOT / "include"),
            str(ROOT / "test" / "cheevj" / "cheevj_test.cpp"),
            str(directory / "stub.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def run(binary, *arguments):
    return subprocess.run(
        [str(binary), *arguments], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    "arguments",
    [("neg", "abc"), ("neg", "1x"), ("neg", "2147483648"), ("negzero", "abc")],
)
def test_neg_mode_rejects_non_integer_device_id(cheevj_test, arguments):
    """neg / negzero 的设备号须严格解析：非数字、残留字符与超出 int32 的值都以 1 退出，不再当成 0。"""
    result = run(cheevj_test, *arguments)
    assert result.returncode == 1, result.stdout + result.stderr
    assert INVALID_CLI in result.stderr


@pytest.mark.parametrize("arguments", [("neg",), ("neg", "0")])
def test_neg_mode_defaults_and_zero_device_id_still_run(cheevj_test, arguments):
    """未传设备号与显式 0 仍进入负向守卫用例并以 0 退出。"""
    result = run(cheevj_test, *arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    assert STREAM_GUARD_SUCCESS in result.stdout


@pytest.mark.parametrize("arguments", [("abc",), ("0", "x"), ("2147483648",)])
def test_main_rejects_non_integer_device_id_and_order(cheevj_test, arguments):
    """deviceId / n 须严格解析：非数字、残留字符与超出 int32 的设备号都在读取输入文件之前以 1 退出。"""
    result = run(cheevj_test, *arguments)
    assert result.returncode == 1, result.stdout + result.stderr
    assert INVALID_CLI in result.stderr


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("0", "0"), "cheevj_test requires n > 0."),
        (("0", "8", "X"), "jobz must be V or N"),
        (("0", "8", "V", "Q"), "uplo must be L or U"),
    ],
)
def test_main_still_validates_parsed_values(cheevj_test, arguments, message):
    """严格解析之后，n、jobz、uplo 的取值校验保持不变。"""
    result = run(cheevj_test, *arguments)
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stdout + result.stderr
