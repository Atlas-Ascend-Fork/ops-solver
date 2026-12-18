# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cheevj_benchmark 的 Host 回归：提前退出时的资源释放，以及空/多字符
jobz/uplo 选项的拒绝。测试程序在 Host 编译，算子与运行时打桩。
"""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]
# 运行时桩：每个 ACL 调用向 stderr 打印一行「CALL <函数名>」，测试据此记录调用的先后顺序与次数
ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 1;
struct aclFloat16 { unsigned short val; };
inline float aclFloat16ToFloat(aclFloat16 value) {
    return static_cast<float>(value.val);
}
inline const char* aclGetRecentErrMsg() { return nullptr; }
inline int aclInit(const char*) {
    std::fprintf(stderr, "CALL aclInit\n");
    return ACL_SUCCESS;
}
inline int aclFinalize() {
    std::fprintf(stderr, "CALL aclFinalize\n");
    return ACL_SUCCESS;
}
inline int aclrtSetDevice(int) {
    std::fprintf(stderr, "CALL aclrtSetDevice\n");
    return ACL_SUCCESS;
}
inline int aclrtResetDevice(int) {
    std::fprintf(stderr, "CALL aclrtResetDevice\n");
    return ACL_SUCCESS;
}
inline int aclrtCreateStream(aclrtStream* stream) {
    std::fprintf(stderr, "CALL aclrtCreateStream\n");
    static int token = 0;
    *stream = &token;
    return ACL_SUCCESS;
}
inline int aclrtDestroyStream(aclrtStream) {
    std::fprintf(stderr, "CALL aclrtDestroyStream\n");
    return ACL_SUCCESS;
}
inline int aclrtSynchronizeStream(aclrtStream) {
    std::fprintf(stderr, "CALL aclrtSynchronizeStream\n");
    return ACL_SUCCESS;
}
inline int aclrtMallocHost(void** pointer, size_t size) {
    std::fprintf(stderr, "CALL aclrtMallocHost\n");
    *pointer = new char[size]();
    return ACL_SUCCESS;
}
inline int aclrtFreeHost(void* pointer) {
    std::fprintf(stderr, "CALL aclrtFreeHost\n");
    delete[] static_cast<char*>(pointer);
    return ACL_SUCCESS;
}
"""
SOLVER_STUB = r"""#include "cann_ops_solver.h"
#include <cstdio>
namespace {
struct CheevjHandle { bool bound; };
}  // namespace
aclsolverStatus_t aclsolverCreate(aclsolverHandle_t* handle) {
    std::fprintf(stderr, "CALL aclsolverCreate\n");
    *handle = new CheevjHandle{false};
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle) {
    std::fprintf(stderr, "CALL aclsolverDestroy\n");
    delete static_cast<CheevjHandle*>(handle);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t handle, aclrtStream stream) {
    if (stream == nullptr) return ACLSOLVER_STATUS_INVALID_VALUE;
    static_cast<CheevjHandle*>(handle)->bound = true;
    return ACLSOLVER_STATUS_SUCCESS;
}
// 阶数 3 是测试约定的失败标记：用于走 RunTimedCalls 的失败分支
aclError aclsolverCheevj(aclsolverHandle_t handle, aclsolverEigMode_t,
                         aclsolverFillMode_t, const int64_t order, std::complex<float>*,
                         const int64_t, float*, int32_t* info) {
    std::fprintf(stderr, "CALL aclsolverCheevj\n");
    if (order == 3) return 107008;  // ACL_ERROR_RT_ADDR_UNALIGNED
    if (info != nullptr) *info = 0;
    if (handle == nullptr || !static_cast<CheevjHandle*>(handle)->bound) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}
"""
ARGS = ["0", "4", "V", "L", "0", "1"]
ARGS_FAILING_ORDER = ["0", "3", "V", "L", "0", "1"]
# 运行时调用按发生顺序记录：先按固定顺序申请，退出时按申请的逆序释放，aclFinalize 必须最后
SETUP_CALLS = [
    "aclInit",
    "aclrtSetDevice",
    "aclrtCreateStream",
    "aclsolverCreate",
    "aclrtMallocHost",
]
RELEASE_CALLS = [
    "aclrtFreeHost",
    "aclsolverDestroy",
    "aclrtDestroyStream",
    "aclrtResetDevice",
    "aclFinalize",
]


@pytest.fixture(scope="module")
def cheevj_benchmark(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required to build cheevj_benchmark on Host")
    directory = tmp_path_factory.mktemp("cheevj_benchmark")
    (directory / "acl").mkdir()
    (directory / "acl/acl.h").write_text(ACL_STUB)
    (directory / "stub.cpp").write_text(SOLVER_STUB)
    binary = directory / "cheevj_benchmark"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(directory),
            "-I" + str(ROOT / "include"),
            str(ROOT / "tests" / "cheevj" / "cheevj_benchmark.cpp"),
            str(directory / "stub.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def write_input(cwd, order):
    """按程序读取的相对路径写入 order 阶复数输入（全零即可，算子已打桩）。"""
    data = cwd / "tests" / "cheevj" / "assets" / "data" / "input"
    data.mkdir(parents=True)
    # 每个复数元素占 8 字节（实部、虚部各一个 float32），全零即可
    (data / "A_gm.bin").write_bytes(bytes(8 * order * order))


def run(binary, cwd, arguments):
    """运行程序，返回退出码、合并输出与桩记录的运行时调用名列表。"""
    result = subprocess.run(
        [str(binary), *arguments],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    names = []
    for line in result.stderr.splitlines():
        if line.startswith("CALL "):
            names.append(line.partition(" ")[2])
    return result.returncode, result.stdout + result.stderr, names


def test_missing_input_releases_runtime(cheevj_benchmark, tmp_path):
    """读不到输入矩阵时以 1 退出，已申请的 ACL / 句柄 / Host 内存按申请的逆序全部释放。"""
    code, output, names = run(cheevj_benchmark, tmp_path, ARGS)
    assert code == 1, output
    assert names == SETUP_CALLS + RELEASE_CALLS, output


def test_solver_failure_releases_runtime(cheevj_benchmark, tmp_path):
    """算子调用失败时以非 0 退出，已申请的资源同样按申请的逆序全部释放。"""
    write_input(tmp_path, 3)
    code, output, names = run(cheevj_benchmark, tmp_path, ARGS_FAILING_ORDER)
    assert code != 0, output
    assert "acl_error=107008" in output
    assert names == SETUP_CALLS + ["aclsolverCheevj"] + RELEASE_CALLS, output


@pytest.mark.parametrize(("warmup", "repeat"), [(0, 1), (1, 2)])
def test_success_path_keeps_summary_and_releases_runtime(
    cheevj_benchmark, tmp_path, warmup, repeat
):
    """成功路径行为不变：输出 [SUMMARY]，算子调用 warmup + repeat 次，资源按申请的逆序各释放一次。"""
    write_input(tmp_path, 4)
    arguments = ARGS[:4] + [str(warmup), str(repeat)]
    code, output, names = run(cheevj_benchmark, tmp_path, arguments)
    assert code == 0, output
    assert "[SUMMARY]" in output
    solver_calls = ["aclsolverCheevj"] * (warmup + repeat)
    assert names == SETUP_CALLS + solver_calls + RELEASE_CALLS, output


# !1498 回归：空与多字符 jobz/uplo 必须在任何 ACL/句柄申请之前以 Usage + 退出码 2
# 拒绝，绝不静默强转成合法值按错误配置执行；单字符小写仍归一化为大写并正常跑完，
# 顺带锁住归一化行为不被顺手删掉。
def test_empty_or_multichar_options_are_rejected_before_runtime_setup(
    cheevj_benchmark, tmp_path
):
    """空与多字符 jobz/uplo 一律以 Usage + 退出码 2 拒绝，运行时调用列表为空。"""
    for bad_jobz, bad_uplo in (("", "L"), ("VECTOR", "L"), ("V", "Upper")):
        arguments = ["0", "4", bad_jobz, bad_uplo, "0", "1"]
        code, output, names = run(cheevj_benchmark, tmp_path, arguments)
        assert code == 2, output
        assert "Usage:" in output, output
        assert names == [], output
    write_input(tmp_path, 4)
    arguments = ["0", "4", "v", "u", "0", "1"]
    code, output, names = run(cheevj_benchmark, tmp_path, arguments)
    assert code == 0, output
    assert "[SUMMARY]" in output, output
