# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


# ---- 实数 Cholesky 族 Host 入口（src/cholesky/arch35/cholesky_host.cpp）的入参守卫（#43）----
# Host 翻译单元用 -include 整体编译到精简 ACL 桩上；守卫场景触达不到的大矩阵 kernel 不打桩，链接时放行未决符号（守卫被回退后
# 误入即崩溃，用例同样判红）。每场景一行 RESULT <场景> <status> <info[0]> <Lwork> <回写次数> <kernel 次数>。
CHOLESKY_ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
using aclError = int; using aclrtStream = void*; using aclrtEvent = void*; using aclrtContext = void*;
enum aclrtEventRecordedStatus { ACL_EVENT_RECORDED_STATUS_NOT_READY, ACL_EVENT_RECORDED_STATUS_COMPLETE };
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_HBM_MEM = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
struct aclrtPtrAttributes { struct { int type; long long id; } location; }; OK(aclrtFreeHost, (void* p), std::free(p))
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1; static aclrtPtrAttributes g_attr{{0, 0}};
// 指针归属/区间查询按 g_*_target 定向注入非法值（issue #1181 负向场景），其余指针沿用 g_*。
static const void *g_attr_target = nullptr; static aclrtPtrAttributes g_attr_alt{{1, 0}};
static void *g_span_target = nullptr; static size_t g_span_alt = 4;
inline int aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    *a = p == g_attr_target ? g_attr_alt : g_attr; return ACL_SUCCESS; }
static size_t g_span = 1 << 20;
OK(aclrtMemGetAddressRange, (void* p, void** b, size_t* n), *b = p, *n = p == g_span_target ? g_span_alt : g_span)
OK(aclrtGetDevice, (int* id), *id = 0)
OK(aclrtPeekAtLastError, (int)) OK(aclrtMallocHost, (void** p, size_t n), *p = std::malloc(n))
OK(aclrtSynchronizeStream, (aclrtStream)) OK(aclrtSynchronizeEvent, (aclrtEvent)) OK(aclrtDestroyEvent, (aclrtEvent))
OK(aclrtRecordEvent, (aclrtEvent, aclrtStream)) OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30)
OK(aclrtMemcpyAsync, (void* d, size_t, const void* s, size_t n, int, aclrtStream), std::memcpy(d, s, n))
OK(aclrtFree, (void* p), std::free(p))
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
int main() { for (int mode = 0; mode < 23; ++mode) {
        g_fills = g_kernels = 0; g_info[0] = g_info[1] = -99; aclsolverHandle_t handle = &g_handle;
        g_attr = {{0, 0}}; g_span = 1 << 20; g_attr_target = g_span_target = nullptr;
        g_list[0] = g_a; g_list[1] = g_a + 1024; g_blist[0] = g_b; g_blist[1] = g_b + 512;
        int n = 200, nrhs = 1, count = 2, lwork = 0; aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER;
        int queried = -7, lda = n; int* lw = &queried; int* info = g_info; float* w = g_w; float* b = g_b;
        if (mode == 0) uplo = aclsolverFillMode_t(2); if (mode == 1) lw = nullptr; if (mode == 3) n = 4097;
        if (mode == 4 || mode == 5) lwork = 1; if (mode == 5) w = nullptr; if (mode == 6) lwork = 86655;
        if (mode == 7 || mode == 8 || mode == 9 || mode >= 14) n = 4; if (mode == 14) nrhs = 2;  // 小形状 / nrhs≠1
        if (mode == 8) info = nullptr; if (mode == 10) nrhs = 129; if (mode == 12) b = nullptr;
        if (mode == 11) lda = 1; if (mode == 13) info = (int*)((char*)g_info + 2); aclsolverStatus_t status;
        if (mode == 17) g_list[1] = g_a + 2;  // 17: batched Aarray 槽位矩阵足迹重叠（issue #1181）
        if (mode == 18) g_attr_target = g_list;  // 18: Aarray 为 Host 指针，非 Device 归属
        if (mode == 19) { g_span_target = (void*)g_list; }  // 19: Aarray 容量不足 count*8 字节
        if (mode == 20) { g_list[1] = g_a + 2; g_blist[0] = g_a + 4; g_blist[1] = g_b; }  // 20: Barray 与 Aarray 矩阵重叠
        if (mode == 21) g_list[1] = nullptr;  // 21: 空槽维持现状放行（回归）
        if (mode == 22) { g_list[1] = g_a + 4; g_blist[0] = g_b; g_blist[1] = g_b + 4; }
        // 22: a 只读同向重叠放行 + B 按列数×行距紧排（b[k]=b[0]+k*n）不放行误判回归
        if (mode == 2) status = aclsolverSpotri_bufferSize(handle, uplo, n, g_a, n, lw);
        else if (mode < 4) status = aclsolverSpotrf_bufferSize(handle, uplo, n, g_a, n, lw);
        else if (mode == 6) status = aclsolverSpotri(handle, uplo, n, g_a, n, w, lwork, info);
        else if (mode < 8) status = aclsolverSpotrf(handle, uplo, n, g_a, n, w, lwork, info);
        else if (mode < 10 || mode == 17 || mode == 18 || mode == 19 || mode == 21)
            status = aclsolverSpotrfBatched(handle, uplo, n, g_list, n, info, count);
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
    assert len(rows) == 23, run.stdout + run.stderr
    return {int(row[1]): " ".join(row[2:]) for row in rows}


# 场景 → 期望的 RESULT 字段（哨兵 -99 / -7 = 未回写）。0：uplo 非法；1：查询 Lwork 为空不写回；2：Spotri 查询写回
# 127+3·Pitch(n)²；3：n 超上限不写回；4 / 5 / 6：Lwork 不足 / Workspace 缺失 / Spotri 拿 Spotrf 的 Lwork→-6/-5/-6；
# 7~9：小形状 Lwork=0 下发、batched infoArray 为空被拒 / 下发；10~13：Spotrs 的 nrhs 超上限 / lda 过小 / B 缺失 /
# info 未对齐；14 / 15：batched nrhs≠1 被拒 / 正常下发；16：Spotrs 的 info 设备区间 0 字节（容量不足），不回写不下发。
# 17~19（issue #1181）：batched Aarray 矩阵足迹重叠 / Host 指针归属 / 容量不足 → 全量回写 -3 不下发；
# 20：SpotrsBatched 的 Barray 与 Aarray 矩阵重叠 → 全量回写 -6 不下发；21：Aarray 空槽维持现状放行照常下发；
# 22：a 只读同向重叠放行 + B 按列数×行距紧排（b[k]=b[0]+k*n）不被足迹误判，照常下发。
CHOLESKY_EXPECTED = (
    "3 -99 -7 0 0|3 -99 -7 0 0|0 -99 129919 0 0|3 -99 -7 0 0|3 -6 -7 1 0|3 -5 -7 1 0|3 -6 -7 1 0|0 -99 -7 0 1|"
    "3 -99 -7 0 0|0 -99 -7 0 1|3 -3 -7 1 0|3 -5 -7 1 0|3 -6 -7 1 0|3 -99 -7 0 0|3 -3 -7 1 0|0 0 -7 1 1|3 -99 -7 0 0|"
    "3 -3 -7 1 0|3 -3 -7 1 0|3 -3 -7 1 0|3 -6 -7 1 0|0 -99 -7 0 1|0 0 -7 1 1"
)


@pytest.mark.parametrize("mode", range(23))
def test_cholesky_host_entry_guards(cholesky_binary, mode):
    expected = dict(enumerate(CHOLESKY_EXPECTED.split("|")))
    assert cholesky_binary.get(mode) == expected.get(mode)
