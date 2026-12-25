# Copyright (c) 2026 Xztxzt
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fault injection against complete getrs Host sources; no device execution."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ACL_STUB = r"""#pragma once
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <cstdint>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 1, ACL_ERROR_RT_FEATURE_NOT_SUPPORT = 2;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline std::string failure;
inline int failureIndex = 0, allocations = 0, copies = 0, frees = 0, duplicateFrees = 0, unsafeFrees = 0;
inline bool inFlight = false;
inline std::set<void*> live;
inline int aclrtMalloc(void** pointer, size_t size, int) {
    if (++allocations == failureIndex && failure == "allocation") return 91;
    *pointer = std::malloc(size);
    if (!*pointer) return 91;
    live.insert(*pointer);
    return ACL_SUCCESS;
}
inline int aclrtMallocHost(void** pointer, size_t size) { return aclrtMalloc(pointer, size, 0); }
inline int aclrtFree(void* pointer) {
    ++frees;
    if (inFlight) ++unsafeFrees;
    if (!live.erase(pointer)) { ++duplicateFrees; return 92; }
    std::free(pointer);
    return ACL_SUCCESS;
}
inline int aclrtFreeHost(void* pointer) { return aclrtFree(pointer); }
inline int aclrtMemcpy(void* dst, size_t, const void* src, size_t count, int) {
    if (++copies == failureIndex && failure == "copy") return 94;
    std::memcpy(dst, src, count);
    return ACL_SUCCESS;
}
inline int aclrtMemset(void* dst, size_t, int value, size_t count) {
    if (failure == "memset") return 95;
    std::memset(dst, value, count);
    return ACL_SUCCESS;
}
enum aclrtStreamStatus { ACL_STREAM_STATUS_COMPLETE, ACL_STREAM_STATUS_NOT_READY };
inline aclrtStream failedStream = nullptr;
inline int aclrtStreamQuery(aclrtStream stream, aclrtStreamStatus* status) {
    if (!stream || stream != failedStream) return 97;
    *status = ACL_STREAM_STATUS_COMPLETE;
    if (failure == "sync_query_error") return 97;
    if (failure == "sync_complete") inFlight = false;
    if (inFlight) *status = ACL_STREAM_STATUS_NOT_READY;
    return ACL_SUCCESS;
}
inline int aclrtSynchronizeStream(aclrtStream stream) {
    if (failure == "sync" || failure == "enqueue_sync" ||
        failure == "sync_complete" || failure == "sync_query_error") {
        failedStream = stream;
        return 93;
    }
    inFlight = false;
    return ACL_SUCCESS;
}
inline int aclrtSynchronizeDevice() {
    // A different device may be idle while the submitted stream is still busy.
    return failure == "sync_query_error" ? ACL_SUCCESS : 98;
}
inline int aclrtGetLastError(int) { return ACL_SUCCESS; }
inline int aclrtPeekAtLastError(int) {
    return failure == "enqueue" || failure == "enqueue_sync" ? 96 : ACL_SUCCESS;
}
#include "tests/common/acl_device_pointer_stub.h"
"""
DRIVER = r"""
inline bool g_unbound = false;
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream) {
    static int streamToken = 0;
    if (g_unbound) {
        *stream = nullptr;
        return ACLSOLVER_STATUS_SUCCESS;
    }
    *stream = &streamToken;
    return ACLSOLVER_STATUS_SUCCESS;
}
void OPERATOR_kernel_do(int, int, int, int, int, int, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                       uint8_t*, uint8_t*COMPLEX_ARGUMENT, uint32_t, void*) { inFlight = true; }
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    failure = argv[1]; failureIndex = std::atoi(argv[2]);
    VALUE_TYPE a{}, b{};
    int32_t pivot = 1, info = -99;
    int handleToken = 0;
    // guard 模式（#810/#811 消费点守卫）：argv[2]=0 空句柄，1 未绑定流的句柄，2 已绑定流（对照）
    if (std::strcmp(argv[1], "guard") == 0) {
        g_unbound = failureIndex == 1;
        aclsolverHandle_t guardHandle = &handleToken;
        if (failureIndex == 0) guardHandle = nullptr;
        const int guardStatus = API(guardHandle, 0, 1, 1, &a, 1, &pivot, &b, 1, &info);
        std::cout << "RESULT " << guardStatus << " " << allocations << " " << info << std::endl;
        for (auto pointer : live) std::free(pointer);
        return 0;
    }
    // devptr 模式：argv[2] 指定被标记为 Device 内存的参数（0=A，1=ipiv，2=B，3=info），其余仍在 Host
    if (std::strcmp(argv[1], "devptr") == 0) {
        void* arguments[] = {&a, &pivot, &b, &info};
        devicePointer = arguments[std::atoi(argv[2])];
        const int pointerStatus = API(&handleToken, 0, 1, 1, &a, 1, &pivot, &b, 1, &info);
        std::cout << "RESULT " << pointerStatus << " " << info << std::endl;
        return 0;
    }
    auto status = API(&handleToken, 0, 1, 1, &a, 1, &pivot, &b, 1, &info);
    std::cout << "RESULT " << status << " " << allocations << " " << frees << " " << duplicateFrees
              << " " << unsafeFrees << " " << live.size() << " " << info << std::endl;
    // Test teardown only: retained allocations are owned by this process, never a device.
    for (auto pointer : live) std::free(pointer);
}
"""


@pytest.fixture(scope="module", params=["sgetrs", "cgetrs"])
def host_binary(request, tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for host fault injection")
    operator = request.param
    directory = tmp_path_factory.mktemp(operator)
    stubs = directory / "stubs"
    for folder in [stubs / "acl", stubs / "tiling/platform"]:
        folder.mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(ACL_STUB)
    (stubs / "acl/acl_rt.h").write_text('#include "acl.h"\n')
    (stubs / "securec.h").write_text("#pragma once\n")
    (stubs / "tiling/platform/platform_ascendc.h").write_text(r"""#pragma once
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() { static PlatformAscendCManager instance; return &instance; }
    unsigned GetCoreNumAic() { return 2; }
};
}
""")
    source = directory / "check.cpp"
    body = DRIVER.replace("OPERATOR", operator).replace(
        "API", "aclsolver" + operator.capitalize()
    )
    body = body.replace(
        "VALUE_TYPE", "float" if operator == "sgetrs" else "aclFloatComplex"
    )
    body = body.replace(
        "COMPLEX_ARGUMENT", "" if operator == "sgetrs" else ", uint8_t*"
    )
    source.write_text(f'#include "src/{operator}/{operator}_host.cpp"\n' + body)
    binary = directory / "check"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I" + str(stubs),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return operator, binary


@pytest.mark.parametrize(
    "failure,index",
    [
        *[("allocation", i) for i in range(1, 9)],
        *[("copy", i) for i in range(1, 6)],
        ("memset", 1),
        ("enqueue", 1),
        ("sync", 1),
        ("enqueue_sync", 1),
        ("none", 0),
    ],
)
def test_cleanup_has_one_owner(host_binary, failure, index):
    operator, binary = host_binary
    total_allocations = 6 if operator == "sgetrs" else 8
    total_copies = 4 if operator == "sgetrs" else 5
    stage_limits = {"allocation": total_allocations, "copy": total_copies}
    if failure in stage_limits and index > stage_limits[failure]:
        pytest.skip("This allocation/copy stage exists only in Cgetrs")
    run = subprocess.run(
        [str(binary), failure, str(index)], capture_output=True, text=True, check=True
    )
    line = next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))
    status, allocations, frees, duplicate, unsafe, live, info = map(
        int, line.split()[1:]
    )
    expected_status = {
        "allocation": 91,
        "copy": 94,
        "memset": 95,
        "enqueue": 96,
        "sync": 93,
        "enqueue_sync": 96,
        "none": 0,
    }[failure]
    assert status == expected_status, run.stdout + run.stderr
    assert duplicate == 0, line
    assert unsafe == 0, line
    retained = total_allocations if failure in ("sync", "enqueue_sync") else 0
    assert live == retained, line
    successful_allocations = allocations - (failure == "allocation")
    assert frees == successful_allocations - retained, line
    assert info == (0 if failure == "none" else -99), line


@pytest.mark.parametrize("host_binary", ["sgetrs"], indirect=True)
@pytest.mark.parametrize(
    "failure,retained", [("sync_complete", 0), ("sync_query_error", 6)]
)
def test_sgetrs_rechecks_the_failed_stream(host_binary, failure, retained):
    _, binary = host_binary
    run = subprocess.run(
        [str(binary), failure, "1"], capture_output=True, text=True, check=True
    )
    line = next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))
    status, allocated, frees, duplicate, unsafe, live, info = map(int, line.split()[1:])
    assert status == 93 and info == -99, line
    assert allocated == 6 and live == retained, line
    assert frees == allocated - retained and duplicate == unsafe == 0, line


@pytest.mark.parametrize("host_binary", ["cgetrs"], indirect=True)
@pytest.mark.parametrize(
    "failure,retained", [("sync_complete", 0), ("sync_query_error", 8)]
)
def test_cgetrs_rechecks_the_failed_stream(host_binary, failure, retained):
    _, binary = host_binary
    run = subprocess.run(
        [str(binary), failure, "1"], capture_output=True, text=True, check=True
    )
    line = next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))
    status, allocated, frees, duplicate, unsafe, live, info = map(int, line.split()[1:])
    assert status == 93 and info == -99, line
    assert allocated == 8 and live == retained, line
    assert frees == allocated - retained and duplicate == unsafe == 0, line


# sgetrs_test / cgetrs_test 的 "neg" 负向守卫模式（issue #810/#811）：测试程序在 Host 编译，算子与 ACL
# 运行时按公开契约打桩（空 handle / 未绑定流 → ACL_ERROR_INVALID_PARAM，SetStream(nullptr) → INVALID_VALUE）
NEG_ACL_STUB = (
    ACL_STUB
    + r"""struct aclFloat16 { unsigned short val; };
inline float aclFloat16ToFloat(aclFloat16 value) { return static_cast<float>(value.val); }
inline const char* aclGetRecentErrMsg() { return nullptr; }
inline int aclInit(const char*) { return ACL_SUCCESS; }
inline int aclFinalize() { return ACL_SUCCESS; }
inline int aclrtSetDevice(int) { return ACL_SUCCESS; }
inline int aclrtResetDevice(int) { return ACL_SUCCESS; }
inline int aclrtCreateStream(aclrtStream* stream) { *stream = stream; return ACL_SUCCESS; }
inline int aclrtDestroyStream(aclrtStream) { return ACL_SUCCESS; }
"""
)
NEG_SOLVER_STUB = r"""#include "cann_ops_solver.h"
struct NegHandle { bool bound; };
aclError NegEntry(aclsolverHandle_t handle) {
    if (handle == nullptr || !static_cast<NegHandle*>(handle)->bound) return ACL_ERROR_INVALID_PARAM;
    return ACL_SUCCESS;
}
aclsolverStatus_t aclsolverCreate(aclsolverHandle_t* handle) { *handle = new NegHandle{false}; return ACLSOLVER_STATUS_SUCCESS; }
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle) { delete static_cast<NegHandle*>(handle); return ACLSOLVER_STATUS_SUCCESS; }
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t handle, aclrtStream stream) {
    if (stream == nullptr) return ACLSOLVER_STATUS_INVALID_VALUE;
    static_cast<NegHandle*>(handle)->bound = true;
    return ACLSOLVER_STATUS_SUCCESS;
}
extern "C" aclError aclsolverSgetrs(aclsolverHandle_t handle, const uint64_t, const int64_t, const int64_t,
                                    float*, const int64_t, int32_t*, float*, const int64_t, int32_t*) { return NegEntry(handle); }
extern "C" aclError aclsolverCgetrs(aclsolverHandle_t handle, const uint64_t, const int64_t, const int64_t,
                                    aclFloatComplex*, const int64_t, int32_t*, aclFloatComplex*, const int64_t,
                                    int32_t*) { return NegEntry(handle); }
"""


def _compile_getrs_program(tmp_path, operator):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required to build the getrs test programs on Host")
    (tmp_path / "acl").mkdir(exist_ok=True)
    (tmp_path / "acl/acl.h").write_text(NEG_ACL_STUB)
    (tmp_path / "acl/acl_rt.h").write_text('#include "acl.h"\n')
    (tmp_path / "stub.cpp").write_text(NEG_SOLVER_STUB)
    include = [
        "-std=c++17",
        "-I" + str(ROOT),
        "-I" + str(tmp_path),
        "-I" + str(ROOT / "include"),
    ]
    source = str(ROOT / "tests" / operator / f"{operator}_test.cpp")
    binary = tmp_path / f"{operator}_test"
    subprocess.run(
        [compiler, *include, source, str(tmp_path / "stub.cpp"), "-o", str(binary)],
        check=True,
    )
    return binary


@pytest.mark.parametrize("operator", ["sgetrs", "cgetrs"])
def test_neg_mode_runs_before_cli_validation(tmp_path, operator):
    """`<op>_test neg [device]` 必须进入负向守卫用例并以 0 退出；非整数参数仍以 1 退出。"""
    binary = _compile_getrs_program(tmp_path, operator)

    def run(*arguments):
        return subprocess.run(
            [str(binary), *arguments], capture_output=True, text=True, check=False
        )

    neg = run("neg", "0")
    assert neg.returncode == 0, neg.stdout + neg.stderr
    assert "[Success] stream guard negative cases rejected as expected." in neg.stdout
    for device in ("abc", "1x", "-1", "2147483648", "9" * 30):
        bad_device = run("neg", device)
        assert bad_device.returncode == 1, bad_device.stdout + bad_device.stderr
        assert "invalid device id for neg mode" in bad_device.stdout
    assert run("neg", "2147483647").returncode == 0
    invalid = run("abc")
    assert invalid.returncode == 1 and "invalid integer CLI argument" in invalid.stderr
    extra_neg = run("neg", "0", "extra")
    assert extra_neg.returncode == 1
    assert "too many CLI arguments for neg mode" in extra_neg.stdout
    extra_cli = run("0", "4", "2", "extra")
    assert extra_cli.returncode == 1
    assert "too many CLI arguments" in extra_cli.stderr


def _write_getrs_inputs(tmp_path, operator, n=4, nrhs=2):
    elem_bytes = 4 if operator == "sgetrs" else 8
    input_dir = tmp_path / "tests" / operator / "assets" / "data" / "input"
    output_dir = tmp_path / "tests" / operator / "assets" / "data" / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = {
        "A_gm.bin": n * n * elem_bytes,
        "B_gm.bin": n * nrhs * elem_bytes,
        "W_gm.bin": n * 4,
    }
    for name, size in sizes.items():
        (input_dir / name).write_bytes(bytes(size))
    return input_dir, sizes


@pytest.mark.parametrize("operator", ["sgetrs", "cgetrs"])
def test_getrs_cli_rejects_nonpositive_dims_and_negative_device(tmp_path, operator):
    """sgetrs_test / cgetrs_test 必须拒绝负数 deviceId 与非正 N/NRHS，不进入 ACL 初始化。"""
    binary = _compile_getrs_program(tmp_path, operator)
    _write_getrs_inputs(tmp_path, operator, 4, 2)

    valid = subprocess.run(
        [str(binary), "0", "4", "2"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert valid.returncode == 0, valid.stdout + valid.stderr

    for bad_args in (
        ("-1", "4", "2"),
        ("0", "0", "2"),
        ("0", "-4", "2"),
        ("0", "4", "0"),
        ("0", "4", "-2"),
    ):
        rejected = subprocess.run(
            [str(binary), *bad_args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert rejected.returncode == 1
        assert "ReadFile" not in rejected.stdout + rejected.stderr
        assert "Error:" in rejected.stderr


@pytest.mark.parametrize("operator", ["sgetrs", "cgetrs"])
@pytest.mark.parametrize("truncated_file", ["A_gm.bin", "B_gm.bin", "W_gm.bin"])
def test_getrs_load_inputs_rejects_truncated_binary_files(
    tmp_path, operator, truncated_file
):
    """LoadGetrsInputs 必须校验 ReadFile 实际读取字节数等于预期字节数，拒绝截断文件。"""
    binary = _compile_getrs_program(tmp_path, operator)
    input_dir, sizes = _write_getrs_inputs(tmp_path, operator, 4, 2)
    (input_dir / truncated_file).write_bytes(bytes(sizes[truncated_file] - 4))
    truncated = subprocess.run(
        [str(binary), "0", "4", "2"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert truncated.returncode != 0
    assert f"ReadFile {truncated_file} failed." in truncated.stdout + truncated.stderr


def test_load_getrs_inputs_guards_nonpositive_and_size_overflow(tmp_path):
    """LoadGetrsInputs 本身必须拦截 n<=0、nrhs<=0 及 size_t 字节乘法溢出，不触发 Host 分配。"""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required to test LoadGetrsInputs directly on Host")
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(NEG_ACL_STUB)
    (tmp_path / "acl/acl_rt.h").write_text('#include "acl.h"\n')
    driver = tmp_path / "load_guard.cpp"
    driver.write_text(
        r"""#include <climits>
#include <cstdio>
#include "tests/utils/test_utils.h"
int main() {
    float *a = nullptr, *b = nullptr;
    int32_t *ipiv = nullptr;
    aclFloatComplex *ca = nullptr, *cb = nullptr;
    int r0 = LoadGetrsInputs<float>(".", 0, 1, &a, &b, &ipiv);
    int r1 = LoadGetrsInputs<float>(".", -4, 1, &a, &b, &ipiv);
    int r2 = LoadGetrsInputs<float>(".", 4, 0, &a, &b, &ipiv);
    int r3 = LoadGetrsInputs<float>(".", 4, -2, &a, &b, &ipiv);
    int r4 = LoadGetrsInputs<aclFloatComplex>(".", INT_MAX, 1, &ca, &cb, &ipiv);
    std::printf("RESULT %d %d %d %d %d %d\n", r0, r1, r2, r3, r4, allocations);
    return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "load_guard"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(ROOT),
            "-I" + str(tmp_path),
            "-I" + str(ROOT / "include"),
            str(driver),
            "-o",
            str(binary),
        ],
        check=True,
    )
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    line = next(row for row in run.stdout.splitlines() if row.startswith("RESULT "))
    assert line == "RESULT 1 1 1 1 1 0", run.stdout + run.stderr


@pytest.mark.parametrize("argument", range(4))
def test_entry_rejects_device_buffers_without_dereference(host_binary, argument):
    """A / ipiv / B / info 是 Host 缓冲：指向 Device 内存时返回参数错误，不在 Host 侧解引用。"""
    _, binary = host_binary
    run = subprocess.run(
        [str(binary), "devptr", str(argument)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert run.stdout.split() == ["RESULT", "1", "-99"], run.stdout + run.stderr


@pytest.mark.parametrize("mode", ["0", "1"])
def test_entry_rejects_null_handle_and_unbound_stream(host_binary, mode):
    """空句柄 / 未绑定流的句柄必须在任何设备动作之前被拒（#810/#811 消费点守卫）。"""
    _, binary = host_binary
    run = subprocess.run(
        [str(binary), "guard", mode], capture_output=True, text=True, check=True
    )
    assert run.stdout.split() == ["RESULT", "1", "0", "-99"], run.stdout + run.stderr


def test_bound_handle_still_succeeds(host_binary):
    """对照：已绑定流的句柄照常执行（发生分配、info 回写为 0）。"""
    _, binary = host_binary
    run = subprocess.run(
        [str(binary), "guard", "2"], capture_output=True, text=True, check=True
    )
    status, allocations, info = map(int, run.stdout.split()[1:])
    assert (status, info) == (0, 0) and allocations > 0, run.stdout + run.stderr
