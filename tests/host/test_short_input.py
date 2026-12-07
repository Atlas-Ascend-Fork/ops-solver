# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cheevj_test / cgeqrf_test / cpotrf_test 读取输入矩阵后校验实际读取字节数：测试程序在 Host 编译，算子与运行时打桩。"""

import os
from pathlib import Path
import shutil
import subprocess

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
# 运行时桩：空 handle / 未绑定流的 handle 被入口拒绝，SetStream(nullptr) 返回 INVALID_VALUE；
# 算子入口直接返回成功，用例只关心读取输入这一步
ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 1, ACL_MEM_MALLOC_HUGE_FIRST = 0;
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
// Device 内存桩：记录每块分配的字节数，供入口桩判断 devInfo 的容量
inline std::map<void*, size_t> g_devSizes;
inline int aclrtMalloc(void** pointer, size_t size, int) {
    *pointer = std::malloc(size ? size : 1);
    if (*pointer == nullptr) return 1;
    g_devSizes[*pointer] = size;
    return ACL_SUCCESS;
}
inline int aclrtFree(void* pointer) {
    g_devSizes.erase(pointer);
    std::free(pointer);
    return ACL_SUCCESS;
}
"""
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
    "cpotrf": (
        "cpotrf/cpotrf_test.cpp",
        ("0", "4"),
        "test/cpotrf/data/input/A_gm.bin",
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
    (tmp_path / "acl/acl.h").write_text(ACL_STUB)
    (tmp_path / "stub.cpp").write_text(STUBS.get(operator, SOLVER_STUB))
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
    return binary, arguments


@pytest.mark.parametrize("operator", sorted(CASES))
def test_truncated_input_matrix_is_rejected(tmp_path, operator):
    """输入文件短于矩阵应有字节数时以非 0 退出并报告读取失败；完整输入仍返回 0。"""
    binary, arguments = build_program(tmp_path, operator)
    _, _, relative, size, failure = CASES[operator]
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


def test_cgeqrf_cli_arguments_are_parsed_strictly(tmp_path):
    """cgeqrf_test 的命令行整数须完整解析，非法 deviceId 与字节数溢出的 M·N 在读取输入之前即被拒绝。"""
    binary, _ = build_program(tmp_path, "cgeqrf")
    rejected = {
        ("0", "8x", "4"): "Invalid integer argument for M or N.",
        ("-1", "8", "4"): "Invalid deviceId.",
        ("0", "2147483647", "2147483647"): "Invalid or overflowing M, N",
    }
    for arguments, message in rejected.items():
        run = subprocess.run(
            [str(binary), *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        output = run.stdout + run.stderr
        assert run.returncode != 0, " ".join(arguments) + "\n" + output
        assert message in output, " ".join(arguments) + "\n" + output
        assert "ReadFile" not in output, " ".join(arguments) + "\n" + output


def test_cgeqrf_reports_nonzero_device_info(tmp_path):
    """接口返回成功但 devInfo 非零（设备侧报告的参数错误）时，cgeqrf_test 须以非 0 退出并打印 info。"""
    binary, arguments = build_program(tmp_path, "cgeqrf")
    _, _, relative, size, _ = CASES["cgeqrf"]
    data = tmp_path / relative
    data.parent.mkdir(parents=True)
    data.write_bytes(bytes(size))
    run = subprocess.run(
        [str(binary), *arguments],
        cwd=tmp_path,
        env={**os.environ, "CGEQRF_STUB_INFO": "-4"},
        capture_output=True,
        text=True,
        check=False,
    )
    output = run.stdout + run.stderr
    assert run.returncode != 0, output
    assert "info: -4" in output, output
