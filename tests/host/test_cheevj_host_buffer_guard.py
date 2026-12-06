# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""aclsolverCheevj 的 A / W / info 是 Host 缓冲：指向 Device 内存时按参数错误拒绝，不在 Host 侧解引用。"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/cheevj/cheevj_host.cpp"
PIVOT_CHECK = ROOT / "src/utils/pivot_check.h"
STUBS = r"""
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sys/mman.h>
using Complex = std::complex<float>;
using aclError = int;
using aclrtStream = void*;
using aclsolverHandle_t = void*;
using aclsolverStatus_t = int;
using aclsolverEigMode_t = int;
using aclsolverFillMode_t = int;
constexpr int ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 1, ACL_ERROR_INTERNAL_ERROR = 2;
constexpr int ACLSOLVER_EIG_MODE_NOVECTOR = 0, ACLSOLVER_EIG_MODE_VECTOR = 1;
constexpr int ACLSOLVER_FILL_MODE_LOWER = 0, ACLSOLVER_FILL_MODE_UPPER = 1;
#define LOG_PRINT(...) std::printf(__VA_ARGS__)
#define SOLVER_ECHECK(condition, logExpr, handleExpr) \
    do { if (!(condition)) { return handleExpr; } } while (0)
struct aclMemLocation { int type; unsigned long long id; };
struct aclrtPtrAttributes { aclMemLocation location; };
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0;
// 被标记为 Device 内存的地址；其余地址按「运行时查不到」返回错误，与真实运行时对普通 Host 内存的行为一致
inline void* devicePointer = nullptr;
inline int aclrtPointerGetAttributes(const void* pointer, aclrtPtrAttributes* attributes) {
    if (pointer != devicePointer) return 1;
    attributes->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    return ACL_SUCCESS;
}
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream);
inline aclError CheevjDispatch(aclsolverHandle_t, int32_t, int32_t, int64_t, Complex*, int64_t, float*, int32_t*,
                               bool);
"""
DRIVER = r"""
// 桩：按头文件约定在 Host 侧读取 A、回写 W 与 info（真实分发把 A 暂存到 Device，再把特征值写回 W）
inline int dispatched = 0;
inline aclError CheevjDispatch(aclsolverHandle_t, int32_t, int32_t, int64_t n, Complex* a, int64_t, float* w,
                               int32_t* info, bool) {
    ++dispatched;
    const volatile float magnitude = std::abs(a[0]);
    for (int64_t i = 0; i < n; ++i) w[i] = magnitude;
    *info = 0;
    return ACL_SUCCESS;
}
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream) {
    static int streamToken = 0;
    *stream = &streamToken;
    return ACL_SUCCESS;
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const char* mode = argv[1];
    // 选中的参数传入不可访问页，并把该地址标记为 Device 内存：守卫缺失时 Host 侧解引用即崩溃
    void* page = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) return 2;
    const int64_t n = std::strcmp(mode, "n0-info") == 0 ? 0 : 4;
    Complex a[16] = {};
    float w[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
    int32_t info = -99;
    Complex* pointerA = a;
    float* pointerW = w;
    int32_t* pointerInfo = &info;
    if (std::strstr(mode, "A")) pointerA = static_cast<Complex*>(page);
    if (std::strstr(mode, "W")) pointerW = static_cast<float*>(page);
    if (std::strstr(mode, "info")) pointerInfo = static_cast<int32_t*>(page);
    if (pointerA != a || pointerW != w || pointerInfo != &info) devicePointer = page;
    const int status = aclsolverCheevj(&page, ACLSOLVER_EIG_MODE_NOVECTOR, ACLSOLVER_FILL_MODE_LOWER, n, pointerA, 4,
                                       pointerW, pointerInfo);
    std::cout << "RESULT " << status << " " << info << " " << dispatched << std::endl;
    return 0;
}
"""


def complete_function(text, prefix):
    start = text.index(prefix)
    opening = text.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


def production_functions():
    text = SOURCE.read_text(encoding="utf-8")
    functions = [
        complete_function(
            PIVOT_CHECK.read_text(encoding="utf-8"), "inline bool HasDeviceBuffer("
        ),
        complete_function(text, "bool IsVectorMode("),
        complete_function(text, "bool IsNoVectorMode("),
        complete_function(text, "bool IsLowerMode("),
        complete_function(text, "bool IsUpperMode("),
        complete_function(text, "aclError InvalidParam("),
        complete_function(text, "aclError ValidateCheevjArguments("),
        complete_function(text, "aclError aclsolverCheevj("),
    ]
    return "\n\n".join(functions)


@pytest.fixture(scope="module")
def host_binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for the cheevj host buffer guard")
    directory = tmp_path_factory.mktemp("cheevj_guard")
    cpp = directory / "cheevj_entry.cpp"
    cpp.write_text(STUBS + production_functions() + DRIVER, encoding="utf-8")
    binary = directory / "cheevj_entry"
    compiled = subprocess.run(
        [compiler, "-std=c++17", str(cpp), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    return binary


def run_entry(host_binary, mode):
    return subprocess.run(
        [str(host_binary), mode], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("mode", ["A", "W", "info"])
def test_entry_rejects_device_buffers_without_dereference(host_binary, mode):
    """A / W / info 指向 Device 内存：返回参数错误，info 不被回写，分发不被调用，进程不崩溃。"""
    run = run_entry(host_binary, mode)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split() == ["RESULT", "1", "-99", "0"], run.stdout + run.stderr


def test_zero_order_rejects_device_info_before_writing(host_binary):
    """n = 0 时入口也会回写 info：info 指向 Device 内存在回写之前被拒。"""
    run = run_entry(host_binary, "n0-info")
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split() == ["RESULT", "1", "-99", "0"], run.stdout + run.stderr


def test_host_buffers_still_dispatch(host_binary):
    """对照：三个参数都在 Host 时照常分发，info 回写为 0。"""
    run = run_entry(host_binary, "host")
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.split() == ["RESULT", "0", "0", "1"], run.stdout + run.stderr
