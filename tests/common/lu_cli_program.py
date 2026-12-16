# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Build the LU test programs with CPU transport and stub solver entry points."""

import shutil
import subprocess
from pathlib import Path

import pytest
from common.acl_transport import ACL_STUB

ROOT = Path(__file__).resolve().parents[2]
# complex_solver_test.cpp 的容量/核数查询路径额外需要这三个符号（判定类 Host 测试
# 只编译不执行它们；其余 LU 程序不引用，追加无副作用）。
LU_ACL_EXTENSIONS = r"""
constexpr int ACL_MEM_MALLOC_NORMAL_ONLY = 0;
constexpr int ACL_DEV_ATTR_VECTOR_CORE_NUM = 0;
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
inline int aclrtGetDeviceInfo(int, int, void* value)
{
    if (value != nullptr) *static_cast<int*>(value) = 1;
    return 0;
}
inline int aclrtMemGetAddressRange(void*, void** base, size_t* size)
{
    if (base != nullptr) *base = nullptr;
    if (size != nullptr) *size = 0;
    return 0;
}
"""
SOLVER_STUB = r"""#include <acl/acl.h>
#include "cann_ops_solver.h"
#include <cstdio>
// Runtime and operator stubs used by the CLI and factorization status tests.
aclsolverStatus_t aclsolverCreate(aclsolverHandle_t* handle)
{
    *handle = new int(1);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle)
{
    delete static_cast<int*>(handle);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t, aclrtStream) { return ACLSOLVER_STATUS_SUCCESS; }
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream)
{
    static int token = 0;
    *stream = &token;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSgetrf_bufferSize(aclsolverHandle_t, int, int, float*, int, int* Lwork)
{
    *Lwork = 0;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSgetrf(aclsolverHandle_t, int, int, float*, int, float*, int*, int*)
{
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCgetrf_bufferSize(aclsolverHandle_t, int, int, aclFloatComplex*, int, int* Lwork)
{
    *Lwork = 0;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCgetrf(aclsolverHandle_t, int, int, aclFloatComplex*, int, aclFloatComplex*, int*, int* info)
{
    const char* result = std::getenv("SOLVER_LU_FACTOR_INFO");
    *info = result ? std::atoi(result) : 0;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCgetri_bufferSize(aclsolverHandle_t, int, aclFloatComplex*, int, int* Lwork)
{
    *Lwork = 0;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCgetri(aclsolverHandle_t, int, aclFloatComplex*, int, int*, aclFloatComplex*, int, int*)
{
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCgetriBatched(aclsolverHandle_t, int n, const aclFloatComplex* const* inputs, int,
                                       const int*, aclFloatComplex* const* outputs, int, int* info, int batch)
{
    std::puts("batch inversion reached");
    for (int i = 0; i < batch; ++i)
    {
        std::copy_n(inputs[i], n * n, outputs[i]);
        info[i] = 0;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCmatinvBatched(aclsolverHandle_t, int, const aclFloatComplex* const*, int,
                                          aclFloatComplex* const*, int, int*, int)
{
    return ACLSOLVER_STATUS_SUCCESS;
}
"""
# 测试程序 → (源文件, [(须被拒绝的参数, 输出中须包含的文本)], 能通过解析的整数参数)
# 完全不是数字的参数由 std::stoi 抛出异常，程序输出 stoi 并以非 0 退出
PROGRAMS = {
    "cgetrf": (
        "cgetrf/cgetrf_test.cpp",
        [
            (("0", "32x", "32"), "invalid integer argument for m: 32x"),
            (("x", "32", "32"), "stoi"),
        ],
        ("0", "32", "32"),
    ),
    "cgetri": (
        "cgetri/cgetri_test.cpp",
        [(("0", "32x"), "invalid integer argument for m: 32x"), (("x", "32"), "stoi")],
        ("0", "32"),
    ),
    "cgetri_batched": (
        "cgetri_batched/cgetri_batched_test.cpp",
        [
            (("0", "32x", "2"), "invalid integer argument for m: 32x"),
            (("x", "32", "2"), "stoi"),
        ],
        ("0", "32", "2"),
    ),
    "cmatinv_batched": (
        "cmatinv_batched/cmatinv_batched_test.cpp",
        [
            (("0", "3x", "2"), "invalid integer argument for m: 3x"),
            (("x", "3", "2"), "stoi"),
        ],
        ("0", "3", "2"),
    ),
    "sgetrf_subnormal_pivot": (
        "sgetrf/sgetrf_subnormal_pivot_test.cpp",
        [(("0x",), "device_id must be an integer"), (("x",), "stoi")],
        ("0",),
    ),
}


def build_program(tmp_path, program, source=None):
    """在 Host 上用打桩的 ACL 运行时与算子入口编译测试程序，返回二进制路径。"""
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++17 compiler required")
    if source is None:
        source = ROOT / "tests" / PROGRAMS[program][0]
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(ACL_STUB + LU_ACL_EXTENSIONS)
    (tmp_path / "stub.cpp").write_text(SOLVER_STUB)
    binary = tmp_path / program
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-ffunction-sections",
            "-fdata-sections",
            "-I" + str(tmp_path),
            "-I" + str(ROOT / "include"),
            str(source),
            str(tmp_path / "stub.cpp"),
            "-Wl,--gc-sections",
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )
    return binary
