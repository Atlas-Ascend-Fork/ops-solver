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

ROOT = Path(__file__).resolve().parents[3]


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
struct aclrtPtrAttributes { struct { int type; long long id; } location; };
static int g_copy_calls = 0, g_copy_fail_at = 0, g_sync_calls = 0, g_sync_fail = 0;
static int g_free_host_calls = 0, g_unsafe_free_host = 0;
static bool g_dma_in_flight = false;
inline int aclrtFreeHost(void* p) {
    ++g_free_host_calls;
    if (g_dma_in_flight) ++g_unsafe_free_host;
    std::free(p);
    return ACL_SUCCESS;
}
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1; static aclrtPtrAttributes g_attr{{0, 0}};
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
OK(aclrtMemcpy, (void* d, size_t, const void* s, size_t n, int), std::memcpy(d, s, n))
// 指针归属/区间查询按 g_*_target 定向注入非法值（issue #1181 负向场景），其余指针沿用 g_*。
static const void *g_attr_target = nullptr; static aclrtPtrAttributes g_attr_alt{{1, 0}};
static void *g_span_target = nullptr; static size_t g_span_alt = 4;
inline int aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    *a = p == g_attr_target ? g_attr_alt : g_attr; return ACL_SUCCESS; }
static size_t g_span = 1 << 20;
OK(aclrtMemGetAddressRange, (void* p, void** b, size_t* n), *b = p, *n = p == g_span_target ? g_span_alt : g_span)
OK(aclrtGetDevice, (int* id), *id = 0)
OK(aclrtGetLastError, (int)) OK(aclrtPeekAtLastError, (int)) OK(aclrtMallocHost, (void** p, size_t n), *p = std::malloc(n))
inline int aclrtSynchronizeStream(aclrtStream) {
    ++g_sync_calls;
    if (g_sync_fail) return 1;
    g_dma_in_flight = false;
    return ACL_SUCCESS;
}
OK(aclrtSynchronizeEvent, (aclrtEvent)) OK(aclrtDestroyEvent, (aclrtEvent))
OK(aclrtRecordEvent, (aclrtEvent, aclrtStream)) OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30)
inline int aclrtMemcpyAsync(void* d, size_t, const void* s, size_t n, int, aclrtStream) {
    if (++g_copy_calls == g_copy_fail_at) return 1;
    std::memcpy(d, s, n);
    g_dma_in_flight = true;
    return ACL_SUCCESS;
}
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
int main() { for (int mode = 0; mode < 39; ++mode) {
        g_fills = g_kernels = 0; g_info[0] = g_info[1] = -99; aclsolverHandle_t handle = &g_handle;
        g_attr = {{0, 0}}; g_span = 1 << 20; g_attr_target = g_span_target = nullptr;
        g_list[0] = g_a; g_list[1] = g_a + 1024; g_blist[0] = g_b; g_blist[1] = g_b + 512;
        int n = 200, nrhs = 1, count = 2, lwork = 0; aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER;
        int queried = -7, lda = n, ldb = n; int* lw = &queried; int* info = g_info; float* w = g_w; float* b = g_b;
        if (mode == 0) uplo = aclsolverFillMode_t(2); if (mode == 1) lw = nullptr; if (mode == 3) n = 4097;
        if (mode == 4 || mode == 5) lwork = 1; if (mode == 5) w = nullptr; if (mode == 6) lwork = 86655;
        if (mode == 7 || mode == 8 || mode == 9 || (mode >= 14 && mode <= 22)) n = 4; if (mode == 14) nrhs = 2;  // 小形状 / nrhs≠1
        if (mode == 8) info = nullptr; if (mode == 10) nrhs = 129; if (mode == 12) b = nullptr;
        if (mode == 11) lda = 1; if (mode == 13) info = (int*)((char*)g_info + 2); aclsolverStatus_t status;
        if (mode == 28 || mode == 29 || mode == 30 || mode == 32) lda = 16385;  // lda 超 uint16 行间隙上界（issue #1657）
        if (mode == 31) ldb = 16385;
        if (mode == 17) g_list[1] = g_a + 2;  // 17: batched Aarray 槽位矩阵足迹重叠（issue #1181）
        if (mode == 18) g_attr_target = g_list;  // 18: Aarray 为 Host 指针，非 Device 归属
        if (mode == 19) { g_span_target = (void*)g_list; }  // 19: Aarray 容量不足 count*8 字节
        if (mode == 20) { g_list[1] = g_a + 2; g_blist[0] = g_a + 4; g_blist[1] = g_b; }  // 20: Barray 与 Aarray 矩阵重叠
        if (mode == 21) g_list[1] = nullptr;  // 21: 空槽维持现状放行（回归）
        if (mode == 22) { g_list[1] = g_a + 4; g_blist[0] = g_b; g_blist[1] = g_b + 4; }
        if (mode < 4 || mode == 23 || mode == 24) g_attr_target = lw;
        if (mode >= 33) n = 4;
        if (mode == 33 || mode == 37) g_attr_target = g_a;
        if (mode == 34) g_span_target = g_a;
        if (mode == 35 || mode == 36) lwork = 895;
        if (mode == 35) g_attr_target = w;
        if (mode == 36) g_span_target = w;
        if (mode == 38) g_span_target = b;
        // 22: a 只读同向重叠放行 + B 按列数×行距紧排（b[k]=b[0]+k*n）不放行误判回归
        if (mode == 2) status = aclsolverSpotri_bufferSize(handle, uplo, n, g_a, n, lw);
        else if (mode < 4) status = aclsolverSpotrf_bufferSize(handle, uplo, n, g_a, n, lw);
        else if (mode == 23) status = aclsolverSpotrf_bufferSize(handle, uplo, n, nullptr, n, lw);
        else if (mode == 24) status = aclsolverSpotri_bufferSize(handle, uplo, n, nullptr, n, lw);
        else if (mode == 25) status = aclsolverSpotrf(handle, uplo, n, nullptr, n, w, lwork, info);
        else if (mode == 26) status = aclsolverSpotrf_bufferSize(handle, uplo, n, g_a, n, lw);
        else if (mode == 27) status = aclsolverSpotri_bufferSize(handle, uplo, n, g_a, n, lw);
        else if (mode == 6) status = aclsolverSpotri(handle, uplo, n, g_a, n, w, lwork, info);
        else if (mode < 8) status = aclsolverSpotrf(handle, uplo, n, g_a, n, w, lwork, info);
        else if (mode < 10 || mode == 17 || mode == 18 || mode == 19 || mode == 21)
            status = aclsolverSpotrfBatched(handle, uplo, n, g_list, n, info, count);
        else if (mode < 14) status = aclsolverSpotrs(handle, uplo, n, nrhs, g_a, lda, b, n, info);
        else if (mode == 16) { g_span = 0; status = aclsolverSpotrs(handle, uplo, n, nrhs, g_a, lda, b, n, info); }
        else if (mode == 28) status = aclsolverSpotrf(handle, uplo, n, g_a, lda, w, lwork, info);
        else if (mode == 29) status = aclsolverSpotrfBatched(handle, uplo, n, g_list, lda, info, count);
        else if (mode == 30) status = aclsolverSpotrs(handle, uplo, n, nrhs, g_a, lda, b, n, info);
        else if (mode == 31) status = aclsolverSpotrsBatched(handle, uplo, n, nrhs, g_list, n, g_blist, ldb, info, count);
        else if (mode == 32) status = aclsolverSpotrf_bufferSize(handle, uplo, n, g_a, lda, lw);
        else if (mode == 33 || mode == 34) status = aclsolverSpotrf(handle, uplo, n, g_a, n, w, lwork, info);
        else if (mode == 35 || mode == 36) status = aclsolverSpotri(handle, uplo, n, g_a, n, w, lwork, info);
        else if (mode == 37 || mode == 38) status = aclsolverSpotrs(handle, uplo, n, nrhs, g_a, n, b, n, info);
        else status = aclsolverSpotrsBatched(handle, uplo, n, nrhs, g_list, n, g_blist, n, info, count);
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), g_info[0], queried, g_fills, g_kernels);
    }
    // CheckBatchedArrays D2H DMA UAF 守卫场景：
    // 0: SpotrsBatched v=0 拷贝成功、v=1 拷贝失败、sync 成功 -> 必须先 sync 再释放 host（无 UAF）
    // 1: SpotrsBatched v=0 拷贝成功、v=1 拷贝失败、sync 失败 -> 必须调用 sync 且保留 host（不得 aclrtFreeHost）
    // 2: SpotrfBatched 拷贝成功、sync 失败 -> 必须保留 host（不得 aclrtFreeHost）
    // 3: SpotrsBatched 拷贝成功、sync 失败 -> 必须保留 host（不得 aclrtFreeHost）
    // 4: SpotrsBatched v=0 首次拷贝即失败 -> 未入队 DMA，无需 sync，可安全释放 host
    for (int dma = 0; dma < 5; ++dma) {
        g_fills = g_kernels = 0;
        g_info[0] = g_info[1] = -99;
        g_attr = {{0, 0}};
        g_span = 1 << 20;
        g_attr_target = g_span_target = nullptr;
        g_list[0] = g_a;
        g_list[1] = g_a + 1024;
        g_blist[0] = g_b;
        g_blist[1] = g_b + 512;
        g_copy_calls = g_sync_calls = g_free_host_calls = g_unsafe_free_host = 0;
        g_dma_in_flight = false;
        g_copy_fail_at = (dma == 0 || dma == 1) ? 2 : (dma == 4 ? 1 : 0);
        g_sync_fail = (dma == 1 || dma == 2 || dma == 3) ? 1 : 0;
        aclsolverHandle_t handle = &g_handle;
        aclsolverStatus_t status;
        if (dma == 2) {
            status = aclsolverSpotrfBatched(handle, ACLSOLVER_FILL_MODE_UPPER, 4, g_list, 4, g_info, 2);
        } else {
            status = aclsolverSpotrsBatched(handle, ACLSOLVER_FILL_MODE_UPPER, 4, 1, g_list, 4, g_blist, 4, g_info, 2);
        }
        std::printf("DMA %d %d %d %d %d %d %d\n", dma, int(status), g_fills, g_kernels, g_sync_calls,
                    g_free_host_calls, g_unsafe_free_host);
    }
}
"""


@pytest.fixture(scope="module")
def cholesky_output(tmp_path_factory):
    """Compile the Cholesky Host TU onto a minimal ACL stub and collect RESULT and DMA rows."""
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
    result_rows = [
        line.split() for line in run.stdout.splitlines() if line.startswith("RESULT ")
    ]
    dma_rows = [
        line.split() for line in run.stdout.splitlines() if line.startswith("DMA ")
    ]
    assert len(result_rows) == 39, run.stdout + run.stderr
    assert len(dma_rows) == 5, run.stdout + run.stderr
    return {
        "RESULT": {int(row[1]): " ".join(row[2:]) for row in result_rows},
        "DMA": {int(row[1]): " ".join(row[2:]) for row in dma_rows},
    }


@pytest.fixture(scope="module")
def cholesky_binary(cholesky_output):
    """Return the RESULT scenario map for existing entry guard tests."""
    return cholesky_output["RESULT"]


# 场景 → 期望的 RESULT 字段（哨兵 -99 / -7 = 未回写）。0：uplo 非法；1：查询 Lwork 为空不写回；2：Spotri 查询写回
# 127+3·Pitch(n)²；3：n 超上限不写回；4 / 5 / 6：Lwork 不足 / Workspace 缺失 / Spotri 拿 Spotrf 的 Lwork→-6/-5/-6；
# 7~9：小形状 Lwork=0 下发、batched infoArray 为空被拒 / 下发；10~13：Spotrs 的 nrhs 超上限 / lda 过小 / B 缺失 /
# info 未对齐；14 / 15：batched nrhs≠1 被拒 / 正常下发；16：Spotrs 的 info 设备区间 0 字节（容量不足），不回写不下发。
# 17~19（issue #1181）：batched Aarray 矩阵足迹重叠 / Host 指针归属 / 容量不足 → 全量回写 -3 不下发；
# 20：SpotrsBatched 的 Barray 与 Aarray 矩阵重叠 → 全量回写 -6 不下发；21：Aarray 空槽维持现状放行照常下发；
# 22：a 只读同向重叠放行 + B 按列数×行距紧排（b[k]=b[0]+k*n）不被足迹误判，照常下发。
# 23~25（issue #1248）：bufferSize 查询 A=nullptr（n>0）返回 SUCCESS 且查询值与非空调用一致（Spotrf 86655 /
# Spotri 129919，与模式 2 对照）；执行入口 Spotrf A=nullptr 维持拒绝（info=-3，不下发）。
# 26~27：设备 Lwork 返回 INVALID_VALUE，查询哨兵值保持不变。
# 28~32（issue #1657）：ld 超 uint16 行间隙上界 16384 的负向拒绝 —— Spotrf 执行 / SpotrfBatched 执行（错误码 4，info=-4）
# / Spotrs 执行（错误码 5）/ SpotrsBatched 执行（ldb 超界，错误码 7）全量回写且不下发；bufferSize 查询同拒、Lwork 不回写。
# 33~38：单矩阵 Spotrf/Spotri/Spotrs 数据缓冲 DeviceSpan 校验 —— Spotrf 的 A 为 Host/容量不足（info=-3）、
# Spotri 的 Workspace 为 Host/容量不足（info=-5）、Spotrs 的 A 为 Host（info=-4）/ B 容量不足（info=-6），均拒绝且不下发。
CHOLESKY_EXPECTED = (
    "3 -99 -7 0 0|3 -99 -7 0 0|0 -99 129919 0 0|3 -99 -7 0 0|3 -6 -7 1 0|3 -5 -7 1 0|3 -6 -7 1 0|0 -99 -7 0 1|"
    "3 -99 -7 0 0|0 -99 -7 0 1|3 -3 -7 1 0|3 -5 -7 1 0|3 -6 -7 1 0|3 -99 -7 0 0|3 -3 -7 1 0|0 0 -7 1 1|3 -99 -7 0 0|"
    "3 -3 -7 1 0|3 -3 -7 1 0|3 -3 -7 1 0|3 -6 -7 1 0|0 -99 -7 0 1|0 0 -7 1 1|"
    "0 -99 86655 0 0|0 -99 129919 0 0|3 -3 -7 1 0|3 -99 -7 0 0|3 -99 -7 0 0|"
    "3 -4 -7 1 0|3 -4 -7 1 0|3 -5 -7 1 0|3 -7 -7 1 0|3 -99 -7 0 0|"
    "3 -3 -7 1 0|3 -3 -7 1 0|3 -5 -7 1 0|3 -5 -7 1 0|3 -4 -7 1 0|3 -6 -7 1 0"
)

# CheckBatchedArrays D2H DMA 故障注入期望：<status> <fills> <kernels> <sync_calls> <free_host_calls> <unsafe_free_host>
DMA_EXPECTED = {
    0: "5 0 0 1 1 0",  # SpotrsBatched partial copy + sync ok -> sync before free, 0 UAF
    1: "5 0 0 1 0 0",  # SpotrsBatched partial copy + sync fail -> sync attempted, host retained
    2: "5 0 0 1 0 0",  # SpotrfBatched copy ok + sync fail -> host retained
    3: "5 0 0 1 0 0",  # SpotrsBatched copy ok + sync fail -> host retained
    4: "5 0 0 0 1 0",  # SpotrsBatched first copy fail -> no DMA enqueued, host freed without sync
}


@pytest.mark.parametrize("mode", range(39))
def test_cholesky_host_entry_guards(cholesky_binary, mode):
    expected = dict(enumerate(CHOLESKY_EXPECTED.split("|")))
    assert cholesky_binary.get(mode) == expected.get(mode)


@pytest.mark.parametrize("dma_case", sorted(DMA_EXPECTED))
def test_check_batched_arrays_prevents_dma_uaf(cholesky_output, dma_case):
    assert cholesky_output["DMA"].get(dma_case) == DMA_EXPECTED[dma_case]
