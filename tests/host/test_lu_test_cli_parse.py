# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""复数 LU 家族四个测试程序与 sgetrf_subnormal_pivot_test 的命令行整数严格解析：程序在 Host 编译，运行时与算子打桩。"""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
# CPU 传输桩：复数 LU 家族测试程序及其工具头用到的 ACL 声明。命令行用例在创建会话之前就退出，
# 会话类接口只为满足链接而给出定义
ACL_STUB = r"""#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEM_MALLOC_NORMAL_ONLY = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
struct aclFloat16 { unsigned short val; };
inline float aclFloat16ToFloat(aclFloat16) { return 0.0f; }
inline int aclrtMalloc(void** p, size_t n, int)
{
    *p = std::malloc(n ? n : 1);
    return *p ? 0 : 1;
}
inline int aclrtFree(void* p) { std::free(p); return 0; }
inline int aclrtMemcpy(void* d, size_t capacity, const void* s, size_t n, int)
{
    if (!d || !s || n > capacity) return 1;
    std::copy_n(static_cast<const unsigned char*>(s), n,
                static_cast<unsigned char*>(d));
    return 0;
}
inline int aclrtMemset(void* d, size_t capacity, int v, size_t n)
{
    if (!d || n > capacity) return 1;
    std::fill_n(static_cast<unsigned char*>(d), n, static_cast<unsigned char>(v));
    return 0;
}
inline int aclrtSynchronizeStream(aclrtStream) { return 0; }
inline int aclrtMallocHost(void** p, size_t n)
{
    *p = std::malloc(n ? n : 1);
    return *p ? 0 : 1;
}
inline int aclrtFreeHost(void* p) { std::free(p); return 0; }
inline const char* aclGetRecentErrMsg() { return nullptr; }
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
inline int aclInit(const char*) { return 0; }
inline int aclFinalize() { return 0; }
inline int aclrtSetDevice(int) { return 0; }
inline int aclrtResetDevice(int) { return 0; }
inline int aclrtCreateStream(aclrtStream* stream)
{
    static int token = 0;
    *stream = &token;
    return 0;
}
inline int aclrtDestroyStream(aclrtStream) { return 0; }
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
        source = ROOT / "test" / PROGRAMS[program][0]
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(ACL_STUB)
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
    )
    return binary


def run_binary(binary, argv):
    """运行测试程序，返回 CompletedProcess（断言时把 stdout 与 stderr 合并后再看）。"""
    return subprocess.run(
        [str(binary), *argv], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    ("size", "error"), [(7, "short input"), (8, ""), (9, "extra input")]
)
def test_complex_lu_reader_requires_exact_matrix_size(tmp_path, size, error):
    source = tmp_path / "read_matrix.cpp"
    header = (ROOT / "test/utils/complex_solver_test.h").as_posix()
    source.write_text(
        f'#include "{header}"\n'
        "int main(int, char** argv) {\n"
        "    try { ComplexSolverTest::ReadMatrix(argv[1], 1, 1, 1); }\n"
        "    catch (const std::runtime_error& error) {\n"
        "        std::cerr << error.what() << '\\n';\n"
        "        return 1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    binary = build_program(tmp_path, "read_matrix", source)
    fixture = tmp_path / "A_gm.bin"
    fixture.write_bytes(bytes(size))
    result = run_binary(binary, [str(fixture)])
    assert result.returncode == (1 if error else 0), result.stdout + result.stderr
    assert result.stderr.startswith(error) if error else result.stderr == ""


def with_value_at(accepted, position, value):
    """把整数参数元组中第 position 个位置换成 value，其余位置保持不变。"""
    argv = list(accepted)
    argv[position] = value
    return argv


@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_non_integer_argument_is_rejected(tmp_path, program):
    """命令行里每个参数位置上的非整数参数（如 32x、0x）都须被拒绝并以非 0 退出，不能像 std::atoi 那样截成前缀数字继续执行。"""
    binary = build_program(tmp_path, program)
    _, rejected, accepted = PROGRAMS[program]

    for argv, message in rejected:
        outcome = run_binary(binary, argv)
        output = outcome.stdout + outcome.stderr
        assert outcome.returncode != 0, " ".join(argv) + output
        assert message in output, " ".join(argv) + output
    # 每个参数位置（device_id、m、n 或 batch）依次换成 32x：都须在解析阶段被拒绝并报告原因
    for position in range(len(accepted)):
        argv = with_value_at(accepted, position, "32x")
        outcome = run_binary(binary, argv)
        output = outcome.stdout + outcome.stderr
        assert outcome.returncode != 0, " ".join(argv) + output
        rejected_message = (
            "invalid integer argument for" in output or "must be an integer" in output
        )
        assert rejected_message, " ".join(argv) + output
    # 对照：整数参数能通过解析（之后的数值校验依赖设备，这里只看解析阶段）
    outcome = run_binary(binary, accepted)
    assert "invalid integer argument" not in outcome.stdout + outcome.stderr
    assert "must be an integer" not in outcome.stdout + outcome.stderr


@pytest.mark.parametrize("factor_info", [0, 1])
def test_cgetri_batched_checks_factorization_before_inversion(tmp_path, factor_info):
    binary = build_program(tmp_path, "cgetri_batched")
    data = tmp_path / "test/cgetri_batched/data"
    (data / "input").mkdir(parents=True)
    (data / "output").mkdir()
    (data / "input/A_gm.bin").write_bytes(bytes(16))
    result = subprocess.run(
        [str(binary), "0", "1", "2"],
        cwd=tmp_path,
        env=dict(os.environ, SOLVER_LU_FACTOR_INFO=str(factor_info)),
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == factor_info, output
    assert ("batch inversion reached" in output) == (factor_info == 0), output
    assert ("nonzero Device info from Cgetrf" in output) == (factor_info != 0), output


@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_out_of_range_argument_is_rejected(tmp_path, program):
    """每个参数位置上超出 int32 表示范围的整数（std::stoi 抛 std::out_of_range）都以非 0 退出，不能截断或回绕后继续执行。"""
    binary = build_program(tmp_path, program)
    accepted = PROGRAMS[program][2]
    for position in range(len(accepted)):
        for value in ("2147483648", "99999999999999999999"):
            argv = with_value_at(accepted, position, value)
            outcome = run_binary(binary, argv)
            output = outcome.stdout + outcome.stderr
            assert outcome.returncode != 0, " ".join(argv) + output
            assert "stoi" in output, " ".join(argv) + output
