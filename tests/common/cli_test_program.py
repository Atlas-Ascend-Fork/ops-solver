# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the CLI programs used by the Host input-validation tests."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# 句柄桩：两个入口桩共用——空 handle / 未绑定流的 handle 被 Guard 拒绝，aclsolverSetStream(nullptr) 返回 INVALID_VALUE
HANDLE_STUB = r"""struct TestHandle { bool bound; };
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
}"""
# CGEQRF_STUB_INFO 环境变量可让 cgeqrf 入口桩回写指定的 devInfo（默认 0）
SOLVER_STUB = (
    r"""#include "cann_ops_solver.h"
#include <complex>
#include <cstdlib>
"""
    + HANDLE_STUB
    + r"""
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
    if (info != nullptr) {
        const char* forced = std::getenv("CGEQRF_STUB_INFO");
        *info = forced == nullptr ? 0 : std::atoi(forced);
    }
    return Guard(handle);
}
"""
)
# cpotrf_test 的入口桩：Device 缓冲的 C-ABI 入口在句柄未绑定流或 devInfo 分配不足 sizeof(int) 时返回 INVALID_VALUE
# （对应程序开头的两个负向用例），Host 缓冲入口（C++ 重载）回写 info = 0 后返回成功
CPOTRF_STUB = (
    r"""#include <acl/acl.h>
#include "cann_ops_solver.h"
#include <complex>
"""
    + HANDLE_STUB
    + r"""
aclsolverStatus_t aclsolverCpotrf(aclsolverHandle_t handle, aclsolverFillMode_t,
                                  int, aclsolverFloatComplex*, int,
                                  aclsolverFloatComplex*, int, int* devInfo) {
    if (handle == nullptr || !static_cast<TestHandle*>(handle)->bound) {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    if (devInfo != nullptr && g_devSizes[devInfo] < sizeof(int32_t)) {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
aclError aclsolverCpotrf(aclsolverHandle_t handle, const char,
                         const int64_t, std::complex<float>*, const int64_t,
                         int32_t* info) {
    if (info != nullptr) *info = 0;
    return Guard(handle);
}
"""
)
STUBS = {"cpotrf": CPOTRF_STUB}
# 算子 → (源文件, 命令行参数, 输入文件相对路径, 矩阵字节数, 读取失败时的输出)
CASES = {
    "cheevj": (
        "cheevj/cheevj_test.cpp",
        ("0", "8"),
        "tests/cheevj/assets/data/input/A_gm.bin",
        8 * 8 * 8,
        "Read input matrix failed",
    ),
    "cgeqrf": (
        "cgeqrf/cgeqrf_test.cpp",
        ("0", "8", "4"),
        "tests/cgeqrf/assets/data/input/A_gm.bin",
        8 * 4 * 8,
        "ReadFile A_gm.bin failed",
    ),
    "cpotrf": (
        "cpotrf/cpotrf_test.cpp",
        ("0", "4"),
        "tests/cpotrf/assets/data/input/A_gm.bin",
        4 * 4 * 2 * 4,
        "size mismatch",
    ),
}


def build_program(tmp_path, operator):
    """在 Host 上用打桩的 ACL 运行时与算子入口编译测试程序，返回 (二进制, 默认命令行参数)。"""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required to build the test programs on Host")
    source, arguments = CASES[operator][:2]
    (tmp_path / "acl").mkdir()
    shutil.copyfile(ROOT / "tests/common/cli_acl_stub.h", tmp_path / "acl/acl.h")
    (tmp_path / "stub.cpp").write_text(STUBS.get(operator, SOLVER_STUB))
    binary = tmp_path / "program"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(tmp_path),
            "-I" + str(ROOT / "include"),
            str(ROOT / "tests" / source),
            str(tmp_path / "stub.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary, arguments
