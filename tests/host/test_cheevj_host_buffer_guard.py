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


# ---- 实数 Cholesky 族 Host 入口（src/cholesky/arch35/cholesky_host.cpp）的入参守卫（#43）----
# Host 翻译单元用 -include 整体编译到精简 ACL 桩上；守卫场景触达不到的大矩阵 kernel 不打桩，链接时放行未决符号（守卫被回退后
# 误入即崩溃，用例同样判红）。每场景一行 RESULT <场景> <status> <info[0]> <Lwork> <回写次数> <kernel 次数>。
CHOLESKY_ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
using aclError = int; using aclrtStream = void*; using aclrtEvent = void*; using aclrtContext = void*;
enum aclrtEventRecordedStatus { ACL_EVENT_RECORDED_STATUS_NOT_READY, ACL_EVENT_RECORDED_STATUS_COMPLETE };
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_HBM_MEM = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
struct aclrtPtrAttributes { struct { int type; long long id; } location; }; OK(aclrtFreeHost, (void* p), std::free(p))
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1; static aclrtPtrAttributes g_attr{{0, 0}};
OK(aclrtGetDevice, (int* id), *id = 0) OK(aclrtPointerGetAttributes, (const void*, aclrtPtrAttributes* a), *a = g_attr)
static size_t g_span = 1 << 20; OK(aclrtMemGetAddressRange, (void* p, void** b, size_t* n), *b = p, *n = g_span)
OK(aclrtPeekAtLastError, (int)) OK(aclrtMallocHost, (void** p, size_t n), *p = std::malloc(n))
OK(aclrtSynchronizeStream, (aclrtStream)) OK(aclrtSynchronizeEvent, (aclrtEvent)) OK(aclrtDestroyEvent, (aclrtEvent))
OK(aclrtRecordEvent, (aclrtEvent, aclrtStream)) OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30)
OK(aclrtMemcpyAsync, (void*, size_t, const void*, size_t, int, aclrtStream)) OK(aclrtFree, (void* p), std::free(p))
OK(aclrtQueryEventStatus, (aclrtEvent, aclrtEventRecordedStatus* status), *status = ACL_EVENT_RECORDED_STATUS_COMPLETE)
inline const char* aclrtGetSocName() { return "Ascend950PR"; } OK(aclrtCreateEvent, (aclrtEvent* e), *e = &g_attr)
inline int aclrtMalloc(void** pointer, size_t size, int) { *pointer = std::malloc(size); return *pointer == nullptr; }
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
    static PlatformAscendCManager instance; return &instance; } unsigned GetCoreNumAic() { return 2; }
    unsigned GetCoreNumAiv() { return 48; } }; }
"""
CHOLESKY_DRIVER = r"""static float g_a[1 << 12], g_b[1 << 10], g_w[1 << 15];
static float *g_list[2] = {g_a, g_a + 1024}, *g_blist[2] = {g_b, g_b + 512};
static int g_info[4] = {-99, -99, -99, -99}, g_fills = 0, g_kernels = 0; static _aclsolver_handle g_handle;
namespace Cholesky {
void SetInfo(int* info, int value, int count, aclrtStream) { ++g_fills; while (count-- > 0) *info++ = value; }
void SetSolveInfo(int* info, float*[], float*[], int count, aclrtStream stream) { SetInfo(info, 0, count, stream); }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(SmallFactor, (const MatrixBatch&, int*, aclrtStream))
STUB(Invert, (const MatrixBatch&, float*, int, int*, aclrtStream))
STUB(Solve, (const MatrixBatch&, const MatrixBatch&, int, int*, aclrtStream, float*, int))
}  // namespace Cholesky
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream) {
    *stream = handle; return ACLSOLVER_STATUS_SUCCESS; }
int main() { for (int mode = 0; mode < 17; ++mode) {
        g_fills = g_kernels = 0; g_info[0] = g_info[1] = -99; aclsolverHandle_t handle = &g_handle;
        int n = 200, nrhs = 1, count = 2, lwork = 0; aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER;
        int queried = -7, lda = n; int* lw = &queried; int* info = g_info; float* w = g_w; float* b = g_b;
        if (mode == 0) uplo = aclsolverFillMode_t(2); if (mode == 1) lw = nullptr; if (mode == 3) n = 4097;
        if (mode == 4 || mode == 5) lwork = 1; if (mode == 5) w = nullptr; if (mode == 6) lwork = 86655;
        if (mode == 7 || mode == 8 || mode == 9 || mode >= 14) n = 4; if (mode == 14) nrhs = 2;  // 小形状 / nrhs≠1
        if (mode == 8) info = nullptr; if (mode == 10) nrhs = 129; if (mode == 12) b = nullptr;
        if (mode == 11) lda = 1; if (mode == 13) info = (int*)((char*)g_info + 2); aclsolverStatus_t status;
        if (mode == 2) status = aclsolverSpotri_bufferSize(handle, uplo, n, g_a, n, lw);
        else if (mode < 4) status = aclsolverSpotrf_bufferSize(handle, uplo, n, g_a, n, lw);
        else if (mode == 6) status = aclsolverSpotri(handle, uplo, n, g_a, n, w, lwork, info);
        else if (mode < 8) status = aclsolverSpotrf(handle, uplo, n, g_a, n, w, lwork, info);
        else if (mode < 10) status = aclsolverSpotrfBatched(handle, uplo, n, g_list, n, info, count);
        else if (mode < 14) status = aclsolverSpotrs(handle, uplo, n, nrhs, g_a, lda, b, n, info);
        else if (mode == 16) { g_span = 0; status = aclsolverSpotrs(handle, uplo, n, nrhs, g_a, lda, b, n, info); }
        else status = aclsolverSpotrsBatched(handle, uplo, n, nrhs, g_list, n, g_blist, n, info, count);
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), g_info[0], queried, g_fills, g_kernels);
    }
}
"""


@pytest.fixture(scope="module")
def cholesky_binary(tmp_path_factory):
    """Compile the Cholesky Host TU onto a minimal ACL stub and map each scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("g++ required for Cholesky guards")
    stubs = tmp_path_factory.mktemp("cholesky_host")
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(CHOLESKY_ACL_STUB)
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n')
    out = stubs / "entries"
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(out)]
    cmd += ["-Wl,--unresolved-symbols=ignore-all", "-I" + str(stubs)]
    cmd += ["-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(ROOT / "src/cholesky/arch35/cholesky_host.cpp"), "-"]
    subprocess.run(cmd, input=CHOLESKY_DRIVER, text=True, check=True)
    run = subprocess.run([out], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines()]
    assert len(rows) == 17, run.stdout + run.stderr
    return {int(row[1]): " ".join(row[2:]) for row in rows}


# 场景 → 期望的 RESULT 字段（哨兵 -99 / -7 = 未回写）。0：uplo 非法；1：查询 Lwork 为空不写回；2：Spotri 查询写回
# 127+3·Pitch(n)²；3：n 超上限不写回；4 / 5 / 6：Lwork 不足 / Workspace 缺失 / Spotri 拿 Spotrf 的 Lwork→-6/-5/-6；
# 7~9：小形状 Lwork=0 下发、batched infoArray 为空被拒 / 下发；10~13：Spotrs 的 nrhs 超上限 / lda 过小 / B 缺失 /
# info 未对齐；14 / 15：batched nrhs≠1 被拒 / 正常下发；16：Spotrs 的 info 设备区间 0 字节（容量不足），不回写不下发。
CHOLESKY_EXPECTED = (
    "3 -99 -7 0 0|3 -99 -7 0 0|0 -99 129919 0 0|3 -99 -7 0 0|3 -6 -7 1 0|3 -5 -7 1 0|3 -6 -7 1 0|0 -99 -7 0 1|"
    "3 -99 -7 0 0|0 -99 -7 0 1|3 -3 -7 1 0|3 -5 -7 1 0|3 -6 -7 1 0|3 -99 -7 0 0|3 -3 -7 1 0|0 0 -7 1 1|3 -99 -7 0 0"
)


@pytest.mark.parametrize("mode", range(17))
def test_cholesky_host_entry_guards(cholesky_binary, mode):
    expected = dict(enumerate(CHOLESKY_EXPECTED.split("|")))
    assert cholesky_binary.get(mode) == expected.get(mode)
