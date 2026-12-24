# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CheckFinite 发射状态消费与 flags 归零兜底的 Host 故障注入（issue #1182）；无设备执行。"""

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
using aclrtContext = void*;
using aclrtEvent = void*;
constexpr int ACL_SUCCESS = 0, ACL_MEM_MALLOC_NORMAL_ONLY = 2, ACL_MEM_MALLOC_HUGE_FIRST = 0,
              ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_RT_THREAD_LEVEL = 0;
inline std::string failure;
inline int allocations = 0, copies = 0, frees = 0, duplicateFrees = 0, unsafeFrees = 0, fills = 0, memsets = 0;
inline bool inFlight = false;
inline std::set<void*> live;
// malloc 桩灌 0xAB 垃圾：归零兜底缺失时任何未写区域的回拷值都不再是"新页零值"。
inline int aclrtMalloc(void** pointer, size_t size, int) {
    ++allocations;
    *pointer = std::malloc(size);
    if (!*pointer) return 91;
    std::memset(*pointer, 0xAB, size);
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
    if (++copies == 1 && failure == "copy") return 94;
    std::memcpy(dst, src, count);
    return ACL_SUCCESS;
}
inline int aclrtMemcpyAsync(void* dst, size_t a, const void* src, size_t c, int k, aclrtStream) {
    return aclrtMemcpy(dst, a, src, c, k);
}
inline int aclrtMemsetAsync(void* dst, size_t, int value, size_t count, aclrtStream) {
    ++memsets;
    if (failure == "memset") return 95;
    std::memset(dst, value, count);
    return ACL_SUCCESS;
}
inline int aclrtSynchronizeStream(aclrtStream) {
    if (failure == "sync") return 93;
    inFlight = false;
    return ACL_SUCCESS;
}
inline int aclrtGetLastError(int) { return ACL_SUCCESS; }
inline int aclrtPeekAtLastError(int) { return failure == "enqueue" ? 96 : ACL_SUCCESS; }
inline int aclrtGetCurrentContext(aclrtContext* context) { static int token; *context = &token; return ACL_SUCCESS; }
inline int aclrtMemGetAddressRange(void* p, void** base, size_t* size) { *base = p; *size = 1 << 20; return ACL_SUCCESS; }
// Scratch*/DrainValidation 内联体所需的 event 桩（本用例路径不会执行到，仅满足头文件语义检查）。
inline int aclrtStreamWaitEvent(aclrtStream, aclrtEvent) { return ACL_SUCCESS; }
inline int aclrtCreateEvent(aclrtEvent* event) { static int token; *event = &token; return ACL_SUCCESS; }
inline int aclrtRecordEvent(aclrtEvent, aclrtStream) { return ACL_SUCCESS; }
extern "C" void real_lu_fill_info_do(void* info, int, int value, aclrtStream) { ++fills; *static_cast<int*>(info) = value; }
extern "C" int real_lu_vector_cores() { return 2; }
// 发射失败模拟（"enqueue"）：模拟"残留错误 + 本次发射实际入队"——kernel 标记在飞并写
// garbage，用于验证失败路径必须先同步排空再释放（有界隔离优于 use-after-free）；
// 正常发射模拟：置 inFlight，"none" 按 kernel 语义逐块写 0，"finite" 写真实非零标记。
extern "C" void real_lu_finite_do(const void*, void* flags, int, int, int, int, bool, int, aclrtStream) {
    inFlight = true;
    if (failure == "enqueue") {
        *static_cast<int*>(flags) = -559038737;
        return;
    }
    *static_cast<int*>(flags) = failure == "finite" ? 7 : 0;
}
#include "tests/common/acl_device_pointer_stub.h"
"""
DRIVER = r"""
int main() {
    static float a[64];
    static int info[1];
    static int streamToken = 0;
    static _aclsolver_handle handle;
    handle.stream = &streamToken;
    for (int mode = 0; mode < 6; ++mode) {
        allocations = copies = frees = duplicateFrees = unsafeFrees = fills = memsets = 0;
        inFlight = false;
        info[0] = -99;
        failure = mode == 1 ? "finite" : mode == 2 ? "enqueue" : mode == 3 ? "memset" : mode == 4 ? "copy" :
                  mode == 5 ? "sync" : "none";
        devicePointer = info;
        // m=n=lda=8、batch=1、arrays=false：jobs=1，blocks=1。
        auto status = real_lu::CheckFinite(&handle, a, 8, 8, 8, 1, false, info, 3);
        std::printf("RESULT %d %d %d %d %d %d %d %d %d\n", mode, int(status), info[0], fills, frees,
                    static_cast<int>(live.size()), duplicateFrees, unsafeFrees, memsets);
    }
}
"""


@pytest.fixture(scope="module")
def check_finite_binary(tmp_path_factory):
    """Compile real_lu::CheckFinite onto the ACL stub and collect per-scenario RESULT rows."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for CheckFinite launch-status fault injection")
    stubs = tmp_path_factory.mktemp("check_finite")
    (stubs / "acl").mkdir()
    (stubs / "acl/acl.h").write_text(ACL_STUB)
    (stubs / "acl/acl_rt.h").write_text('#include "acl.h"\n')
    (stubs / "securec.h").write_text("#pragma once\n")
    source = stubs / "check.cpp"
    source.write_text('#include "src/utils/real_lu_common.h"\n' + DRIVER)
    binary = stubs / "check"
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
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines()]
    assert len(rows) == 6, run.stdout + run.stderr
    return {int(row[1]): [int(x) for x in row[2:]] for row in rows}


# 0 正常：SUCCESS 且不触碰 info（malloc 灌 0xAB 下回拷为 0，归零兜底 + kernel 写 0 缺一不可）；
# 1 真实非零标记：INVALID_VALUE 且 info=-3（存量语义不变）；
# 2 发射失败（#1182 核心）：不再回拷 garbage 判定输入，EXECUTION_FAILED 且 info 保持哨兵值；
# 3 memset 失败：flags 释放后按执行类错误码返回；4 拷贝失败：EXECUTION_FAILED，flags 由
# Metadata::Sync 释放；5 同步失败：EXECUTION_FAILED，staging 与 flags 隔离保留（frees=0、live=2）。
# 发射失败场景桩置 kernel 在飞：验证失败路径经 staging.Sync 排空后才释放（unsafeFrees 恒 0）；
# 末列 memsets=1 断言归零兜底在每个场景都被下发。
EXPECTED = {
    0: (0, -99, 0, 2, 0, 1),
    1: (3, -3, 1, 2, 0, 1),
    2: (5, -99, 0, 2, 0, 1),
    3: (5, -99, 0, 2, 0, 1),
    4: (5, -99, 0, 2, 0, 1),
    5: (5, -99, 0, 0, 2, 1),
}


@pytest.mark.parametrize("mode", range(6))
def test_check_finite_launch_and_flags(check_finite_binary, mode):
    """发射状态消费、flags 归零兜底与既有 INVALID_VALUE 语义按场景逐项守卫；无重复/不安全释放。"""
    status, info, fills, frees, live, duplicate, unsafe, memsets = check_finite_binary[
        mode
    ]
    assert (status, info, fills, frees, live, memsets) == EXPECTED[mode], (
        f"mode {mode}: {(status, info, fills, frees, live, memsets)}"
    )
    assert duplicate == 0 and unsafe == 0, (
        f"mode {mode}: duplicate={duplicate} unsafe={unsafe}"
    )
    assert memsets == 1, f"mode {mode}: 归零兜底未下发 (memsets={memsets})"
