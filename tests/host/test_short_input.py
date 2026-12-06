# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cheevj_test / cgeqrf_test 读取输入矩阵后校验实际读取字节数：测试程序在 Host 编译，算子与运行时打桩。"""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
# 运行时桩：空 handle / 未绑定流的 handle 被入口拒绝，SetStream(nullptr) 返回 INVALID_VALUE；
# 算子入口直接返回成功，用例只关心读取输入这一步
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
inline const char* aclGetRecentErrMsg() { return nullptr; }
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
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
"""
SOLVER_STUB = r"""#include "cann_ops_solver.h"
#include <complex>
struct TestHandle { bool bound; };
static aclError Guard(aclsolverHandle_t handle) {
    if (handle == nullptr || !static_cast<TestHandle*>(handle)->bound) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}
aclsolverStatus_t aclsolverCreate(aclsolverHandle_t* handle) {
    *handle = new TestHandle{false};
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle) {
    delete static_cast<TestHandle*>(handle);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t handle,
                                      aclrtStream stream) {
    if (stream == nullptr) return ACLSOLVER_STATUS_INVALID_VALUE;
    static_cast<TestHandle*>(handle)->bound = true;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclError aclsolverCheevj(aclsolverHandle_t handle, aclsolverEigMode_t,
                         aclsolverFillMode_t, const int64_t, std::complex<float>*,
                         const int64_t, float*, int32_t* info) {
    if (info != nullptr) *info = 0;
    return Guard(handle);
}
extern "C" aclsolverStatus_t aclsolverCgeqrf(aclsolverHandle_t, int, int,
                                             aclsolverFloatComplex*, int,
                                             aclsolverFloatComplex*,
                                             aclsolverFloatComplex*, int,
                                             int32_t*) {
    return ACLSOLVER_STATUS_SUCCESS;
}
aclError aclsolverCgeqrf(aclsolverHandle_t handle, const int64_t, const int64_t,
                         std::complex<float>*, const int64_t, std::complex<float>*,
                         int32_t* info) {
    if (info != nullptr) *info = 0;
    return Guard(handle);
}
"""
# 算子 → (源文件, 命令行参数, 输入文件相对路径, 矩阵字节数, 读取失败时的输出)
CASES = {
    "cheevj": (
        "cheevj/cheevj_test.cpp",
        ("0", "8"),
        "test/cheevj/data/input/A_gm.bin",
        8 * 8 * 8,
        "Read input matrix failed",
    ),
    "cgeqrf": (
        "cgeqrf/cgeqrf_test.cpp",
        ("0", "8", "4"),
        "test/cgeqrf/data/input/A_gm.bin",
        8 * 4 * 8,
        "ReadFile A_gm.bin failed",
    ),
}


@pytest.mark.parametrize("operator", sorted(CASES))
def test_truncated_input_matrix_is_rejected(tmp_path, operator):
    """输入文件短于矩阵应有字节数时以非 0 退出并报告读取失败；完整输入仍返回 0。"""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required to build the test programs on Host")
    source, arguments, relative, size, failure = CASES[operator]
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(ACL_STUB)
    (tmp_path / "stub.cpp").write_text(SOLVER_STUB)
    binary = tmp_path / "program"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(tmp_path),
            "-I" + str(ROOT / "include"),
            str(ROOT / "test" / source),
            str(tmp_path / "stub.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    data = tmp_path / relative
    data.parent.mkdir(parents=True)

    def run():
        return subprocess.run(
            [str(binary), *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )

    data.write_bytes(bytes(size))
    complete = run()
    assert complete.returncode == 0, complete.stdout + complete.stderr
    data.write_bytes(bytes(8))
    truncated = run()
    assert truncated.returncode != 0, truncated.stdout + truncated.stderr
    assert failure in truncated.stdout + truncated.stderr
