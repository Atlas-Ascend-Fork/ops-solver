# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for the Solver handle and stream API."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

AUXILIARY_SOURCE = ROOT / "src" / "utils" / "aclsolver_auxiliary.cpp"

SETSTREAM_PREAMBLE = r"""
#include <cstdio>
using aclrtStream = void*;
using aclsolverHandle_t = void*;
using aclsolverStatus_t = int;
constexpr int ACLSOLVER_STATUS_SUCCESS = 0, ACLSOLVER_STATUS_INVALID_VALUE = 3,
              ACLSOLVER_STATUS_HANDLE_IS_NULLPTR = 9;
struct _aclsolver_handle { aclrtStream stream; };
inline _aclsolver_handle* ToInternal(aclsolverHandle_t handle) {
    return reinterpret_cast<_aclsolver_handle*>(handle);
}
namespace Cholesky {
inline aclsolverStatus_t ReportError(aclsolverStatus_t status, const char*) { return status; }
}
"""

SETSTREAM_DRIVER = r"""
int main() {
    _aclsolver_handle handle{};
    int token = 0;
    int bound = aclsolverSetStream(&handle, &token);
    int nullStream = aclsolverSetStream(&handle, nullptr);
    int nullHandle = aclsolverSetStream(nullptr, &token);
    std::printf("RESULT %d %d %d %d\n", bound, nullStream, nullHandle, handle.stream == &token);
    return 0;
}
"""


def extract_set_stream():
    """Return the aclsolverSetStream text taken verbatim from the production source."""
    text = AUXILIARY_SOURCE.read_text(encoding="utf-8")
    start = text.index("aclsolverStatus_t aclsolverSetStream(")
    end = text.index("\n    }\n", start) + len("\n    }\n")
    return text[start:end]


def test_set_stream_rejects_null_stream(tmp_path):
    """SetStream(handle, nullptr) 返回 INVALID_VALUE 且不改写已有绑定；空句柄返回 HANDLE_IS_NULLPTR。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted aclsolverSetStream")
    source = tmp_path / "set_stream.cpp"
    source.write_text(
        SETSTREAM_PREAMBLE + extract_set_stream() + SETSTREAM_DRIVER, encoding="utf-8"
    )
    binary = tmp_path / "set_stream"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True
    )
    # RESULT <正常绑定> <空流> <空句柄> <空流调用后原绑定是否保持>
    assert completed.stdout.split() == ["RESULT", "0", "3", "9", "1"], (
        completed.stdout + completed.stderr
    )


# aclsolverCreate / aclsolverGetStream 的 Host 输出指针守卫：handle 与 stream 是 Host 输出，入口会读取并
# 回写它们；指向 Device 内存时须返回 INVALID_VALUE，不在 Host 侧解引用。同上只依赖标准库桩，被测函数与
# 归属判断 helper 均逐字取自生产源文件。
HOST_POINTER_PREAMBLE = (
    "#include <new>\n"
    + SETSTREAM_PREAMBLE
    + r"""
using aclrtContext = void*;
constexpr int ACLSOLVER_STATUS_NOT_INITIALIZED = 4, ACLSOLVER_STATUS_ALLOC_FAILED = 2;
constexpr int ACL_SUCCESS = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0;
struct aclMemLocation { int type; unsigned long long id; };
struct aclrtPtrAttributes { aclMemLocation location; };
inline aclrtContext currentContext = nullptr;
// 被标记为 Device 内存的地址；其余地址按「运行时查询不到」返回错误，与真实运行时对普通 Host 内存一致
inline void* devicePointer = nullptr;
inline int aclrtPointerGetAttributes(const void* pointer, aclrtPtrAttributes* attributes) {
    if (pointer != devicePointer) return 1;
    attributes->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    return ACL_SUCCESS;
}
inline int aclrtGetCurrentContext(aclrtContext* context) { *context = currentContext; return ACL_SUCCESS; }
"""
)

HOST_POINTER_DRIVER = r"""
int main() {
    int token = 0;
    currentContext = &token;
    aclsolverHandle_t handle = nullptr;
    devicePointer = &handle;
    int createDevice = aclsolverCreate(&handle);
    _aclsolver_handle owner{};
    aclrtStream stream = nullptr;
    devicePointer = &stream;
    int getDevice = aclsolverGetStream(&owner, &stream);
    devicePointer = nullptr;
    int bound = aclsolverSetStream(&owner, &token);
    aclrtStream got = nullptr;
    int getHost = aclsolverGetStream(&owner, &got);
    int createHost = aclsolverCreate(&handle);
    int createAgain = aclsolverCreate(&handle);
    delete reinterpret_cast<_aclsolver_handle*>(handle);
    std::printf("RESULT %d %d %d %d %d %d %d\n", createDevice, getDevice, bound, getHost, got == &token,
                createHost, createAgain);
    return 0;
}
"""


def extract_auxiliary(marker, terminator="\n    }\n"):
    """Return the function text that starts at marker, taken verbatim from the production source."""
    text = AUXILIARY_SOURCE.read_text(encoding="utf-8")
    start = text.index(marker)
    end = text.index(terminator, start) + len(terminator)
    return text[start:end]


def test_create_and_get_stream_reject_device_output_pointers(tmp_path):
    """handle / stream 输出指向 Device 内存时返回 INVALID_VALUE；指向 Host 内存时行为不变。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip(
            "Host g++ is required to run the extracted aclsolver auxiliary functions"
        )
    source = tmp_path / "host_pointer.cpp"
    source.write_text(
        HOST_POINTER_PREAMBLE
        + extract_auxiliary("inline bool PointsToDeviceMemory(", "\n}\n")
        + extract_auxiliary("aclsolverStatus_t aclsolverCreate(")
        + extract_auxiliary("aclsolverStatus_t aclsolverSetStream(")
        + extract_auxiliary("aclsolverStatus_t aclsolverGetStream(")
        + HOST_POINTER_DRIVER,
        encoding="utf-8",
    )
    binary = tmp_path / "host_pointer"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True
    )
    # RESULT <Create(handle 指向 Device)> <GetStream(stream 指向 Device)> <SetStream 正常绑定>
    #        <GetStream(stream 在 Host)> <取回的流是否为绑定的流> <Create(handle 在 Host)>
    #        <Create(handle 已初始化)>
    assert completed.stdout.split() == ["RESULT", "3", "3", "0", "0", "1", "0", "3"], (
        completed.stdout + completed.stderr
    )
