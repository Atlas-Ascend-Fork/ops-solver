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


# ---- 实数 QR 族 Host 入口（src/{sgeqrf,sorgqr,sormqr}/arch35/*_host.cpp）的形状 / 工作区守卫----
# 三个 Host 翻译单元与精简 ACL 桩、表驱动驱动一起编译链接，kernel 为计数桩；每场景一行 RESULT <op> <mode> <status> <info[0]>
# <Lwork> <kernel 次数>（哨兵 -99 / -7 = 未回写），ge / gq / mq 对应三个算子；mode 0~2 依次为首判据失败、Lwork 为空、超上限。
QR_ACL_STUB = r"""#pragma once
#include <cstdlib>
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
using aclError = int; using aclrtStream = void*; inline const char* aclrtGetSocName() { return "Ascend950PR"; }
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_HOST_TO_DEVICE = 0; OK(aclrtGetDevice, (int* id), *id = 0)
struct aclrtPtrAttributes { struct { int type; long long id; } location; };
bool IsTestDeviceBuffer(const void* pointer);
OK(aclrtMemcpy, (void* d, size_t, const void* s, size_t, int), __builtin_memcpy(d,s,4)) OK(aclrtGetLastError, (int)) OK(aclrtPeekAtLastError, (int))
OK(aclrtMemGetAddressRange, (void* p, void** b, size_t* n), *b = p, *n = 1 << 20) OK(aclrtFree, (void* p), std::free(p))
OK(aclrtMemcpyAsync, (void*, size_t, const void*, size_t, int, aclrtStream)) OK(aclrtFreeHost, (void* p), std::free(p))
OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30) OK(aclrtSynchronizeStream, (aclrtStream))
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 1;
OK(aclrtPointerGetAttributes, (const void* p, aclrtPtrAttributes* a),
   *a = {{IsTestDeviceBuffer(p) ? ACL_MEM_LOCATION_TYPE_DEVICE : ACL_MEM_LOCATION_TYPE_HOST, 0}})
OK(aclrtMallocHost, (void** p, size_t n), *p = std::malloc(n))
OK(aclrtMalloc, (void** p, size_t n, int), *p = std::malloc(n))
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
static PlatformAscendCManager i; return &i; } int GetCoreNumAic() { return 2; } int GetCoreNumAiv() { return 48; } }; }
"""
QR_DRIVER = r"""#include "cann_ops_solver.h"
#include <cstdio>
static float g_a[1 << 14], g_tau[64], g_c[1 << 12], g_w[1 << 20];
static int g_info[2] = {-99, -99}, g_kernels = 0, g_h;
static int g_host_info = -99;  // ge 11 / gq 9：devInfo 为 Host 指针
bool IsTestDeviceBuffer(const void* p) {
    return p == g_a || p == g_tau || p == g_c || p == g_w || p == g_info;
}
using I = int32_t; using L = int64_t; using U = uint32_t; using G = uint8_t*;  // G 与 utils/gm_addr.h 的 GM_ADDR 一致
void sgeqrf_kernel_do(U, void*, G, G, G, I, I, I, I, I, I, L, L, L, L, G) { ++g_kernels; }
void sorgqr_kernel_do(U, void*, G, G, G, I, I, I, I, I, I, L, L, L, L, L, L, G) { ++g_kernels; }
static U mq_blocks = 0;
void sormqr_kernel_do(U blocks, void*, G, G, G, G, G, I, I, I, I, I, I, I, U, U, L, L, L, L, L, L, L) {
    ++g_kernels;
    mq_blocks = blocks;
}
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = h; return {}; }
#define PRINT(op) std::printf("RESULT " #op " %d %d %d %d %d\n", mode, int(st), g_info[0], got, g_kernels)
int main() {
    for (int mode = 0; mode < 12; ++mode) {
        g_kernels = 0; g_info[0] = -99; aclsolverHandle_t h = &g_h; aclsolverStatus_t st; float* tau = g_tau;
        int m = 8, n = 4, lda = 8, lwork = 1 << 20, got = -7; int* lw = &got; int* info = g_info;
        if (mode == 0) lda = 3; if (mode == 1) lw = nullptr; if (mode == 2 || mode == 6) m = lda = 8193;
        if (mode == 4) n = 0; if (mode == 5) info = nullptr; if (mode == 7) lwork = 1; if (mode == 10) h = nullptr;
        if (mode == 8) tau = nullptr;
        if (mode == 11) { info = &g_host_info; n = 0; }  // 空问题 + Host devInfo
        if (mode < 5) st = aclsolverSgeqrf_bufferSize(h, m, n, g_a, lda, lw);
        else st = aclsolverSgeqrf(h, m, n, g_a, lda, tau, g_w, lwork, info); PRINT(ge);
    }
    for (int mode = 0; mode < 10; ++mode) {
        g_kernels = 0; g_info[0] = -99; aclsolverStatus_t st;
        int m = 8, n = 4, k = 2, lda = 8, lwork = 1 << 20, got = -7; int* lw = &got; int* info = g_info;
        if (mode == 0) m = 4, n = 5; if (mode == 1) lw = nullptr; if (mode == 2) m = lda = 4097;
        if (mode == 4) k = 5; if (mode == 5) lda = 3; if (mode == 6) lwork = 1; if (mode == 8) n = k = 0;
        if (mode == 9) { info = &g_host_info; n = k = 0; }  // 空问题 + Host devInfo
        if (mode < 4) st = aclsolverSorgqr_bufferSize(&g_h, m, n, k, g_a, lda, g_tau, lw);
        else st = aclsolverSorgqr(&g_h, m, n, k, g_a, lda, g_tau, g_w, lwork, info); PRINT(gq);
    }
    for (int mode = 0; mode < 12; ++mode) {
        g_kernels = 0; g_info[0] = -99; aclsolverStatus_t st;
        int m = 8, n = 4, k = 2, lda = 8, ldc = 8, lwork = 1 << 20, got = -7; int* lw = &got; int* info = g_info;
        aclsolverSideMode_t side = ACLSOLVER_SIDE_LEFT; aclsolverOperation_t trans = ACLSOLVER_OP_N;
        if (mode == 0) side = aclsolverSideMode_t(7); if (mode == 1) lw = nullptr; if (mode == 2 || mode == 9) k = 0;
        if (mode == 4) trans = aclsolverOperation_t(7); if (mode == 5) k = 9; if (mode == 6) lda = 3;
        if (mode == 7) ldc = 3; if (mode == 8) lwork = 1;
        if (mode == 10) k = 1;
        if (mode == 11) { k = 1; side = ACLSOLVER_SIDE_RIGHT; m = ldc = 64; }
        if (mode < 3) st = aclsolverSormqr_bufferSize(&g_h, side, trans, m, n, k, g_a, lda, g_tau, g_c, ldc, lw);
        else st = aclsolverSormqr(&g_h, side, trans, m, n, k, g_a, lda, g_tau, g_c, ldc, g_w, lwork, info); PRINT(mq);
        if ((mode == 3 && mq_blocks != 2) || (mode == 10 && mq_blocks != 4) || (mode == 11 && mq_blocks != 48))
            return 1;
    }
}
"""
QR_GXX = ["-Iinclude", "-Wl,--unresolved-symbols=ignore-all"]
QR_CASES = (
    "ge 0 3 -99 -7 0|ge 1 3 -99 -7 0|ge 2 7 -99 -7 0|ge 3 0 -99 4608 0|ge 4 0 -99 0 0|ge 5 3 -99 -7 0|"
    "ge 6 7 -1 -7 0|ge 7 3 -7 -7 0|ge 8 3 -5 -7 0|ge 9 0 -99 -7 1|"
    "ge 10 9 -99 -7 0|ge 11 3 -99 -7 0|"
    "gq 0 3 -99 -7 0|gq 1 3 -99 -7 0|gq 2 7 -99 -7 0|gq 3 0 -99 17024 0|gq 4 3 -3 -7 0|gq 5 3 -5 -7 0|"
    "gq 6 3 -8 -7 0|gq 7 0 -99 -7 1|gq 8 0 0 -7 0|gq 9 3 -99 -7 0|"
    "mq 0 3 -99 -7 0|mq 1 3 -99 -7 0|mq 2 0 -99 0 0|mq 3 0 -99 -7 1|mq 4 3 -2 -7 0|mq 5 3 -5 -7 0|"
    "mq 6 3 -7 -7 0|mq 7 3 -10 -7 0|mq 8 3 -12 -7 0|mq 9 0 0 -7 0|mq 10 0 -99 -7 1|mq 11 0 -99 -7 1"
)


@pytest.fixture(scope="module")
def qr_entries(tmp_path_factory):
    """Compile the three real QR Host TUs onto a minimal ACL stub and map "<op> <mode>" to RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("g++ required for real QR guards")
    tmp = tmp_path_factory.mktemp("qr_host")
    (tmp / "acl").mkdir()
    (tmp / "tiling/platform").mkdir(parents=True)
    (tmp / "acl/acl.h").write_text(QR_ACL_STUB)
    for rel in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (tmp / rel).write_text('#include "acl/acl.h"')
    drv, binary = str(tmp / "qr_driver.cpp"), str(tmp / "qr_entries")
    Path(drv).write_text(QR_DRIVER)
    hosts = [f"src/{n}/arch35/{n}_host.cpp" for n in ("sgeqrf", "sorgqr", "sormqr")]
    cmd = [compiler, "-std=c++17", *QR_GXX, "-I" + str(tmp), drv, *hosts, "-o", binary]
    subprocess.run(cmd, cwd=ROOT, check=True)
    run = subprocess.run([binary], capture_output=True, text=True, check=True)
    return {" ".join(line.split()[1:]) for line in run.stdout.splitlines()}


@pytest.mark.parametrize("case", QR_CASES.split("|"))
def test_real_qr_host_entry_guards(qr_entries, case):
    """守卫按 -<参数序号> 回写 devInfo 并拒绝、查询入口不写回 Lwork、kernel 不下发；合法形状照常下发。"""
    assert case in qr_entries, case


STREAM_GUARD_DRIVER = r"""#include "cann_ops_solver.h"
#include <cstdio>

static float g_a[1 << 14];
static float g_tau[64];
static float g_c[1 << 12];
static float g_w[1 << 20];
static int g_info[2] = {-99, -99};
static int g_kernels = 0;
static int g_h = 0;
static aclsolverStatus_t g_stream_rc = ACLSOLVER_STATUS_SUCCESS;
static aclrtStream g_stream_val = &g_h;

bool IsTestDeviceBuffer(const void* p) {
    return p == g_a || p == g_tau || p == g_c || p == g_w || p == g_info;
}

using I = int32_t;
using L = int64_t;
using U = uint32_t;
using G = uint8_t*;

void sgeqrf_kernel_do(U, void*, G, G, G, I, I, I, I, I, I, L, L, L, L, G) {
    ++g_kernels;
}
void sorgqr_kernel_do(U, void*, G, G, G, I, I, I, I, I, I, L, L, L, L, L, L, G) {
    ++g_kernels;
}
void sormqr_kernel_do(
    U, void*, G, G, G, G, G, I, I, I, I, I, I, I, U, U, L, L, L, L, L, L, L) {
    ++g_kernels;
}

extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* s) {
    *s = g_stream_val;
    return g_stream_rc;
}

int main() {
    auto check_case = [](int idx, aclsolverStatus_t rc, aclrtStream val, bool empty,
                         aclsolverStatus_t want) {
        g_stream_rc = rc;
        g_stream_val = val;
        g_kernels = 0;
        g_info[0] = -99;
        aclsolverStatus_t st = ACLSOLVER_STATUS_SUCCESS;
        if (idx == 0) {
            st = aclsolverSgeqrf(&g_h, 8, empty ? 0 : 4, g_a, 8, g_tau, g_w, 1 << 20, g_info);
        } else if (idx == 1) {
            st = aclsolverSorgqr(
                &g_h, 8, empty ? 0 : 4, empty ? 0 : 2, g_a, 8, g_tau, g_w, 1 << 20, g_info);
        } else {
            st = aclsolverSormqr(
                &g_h, ACLSOLVER_SIDE_LEFT, ACLSOLVER_OP_N, 8, 4, empty ? 0 : 2,
                g_a, 8, g_tau, g_c, 8, g_w, 1 << 20, g_info);
        }
        if (st != want || g_info[0] != -99 || g_kernels != 0) {
            std::printf("FAIL op=%d empty=%d st=%d want=%d info=%d kernels=%d\n",
                        idx, int(empty), int(st), int(want), g_info[0], g_kernels);
            return 1;
        }
        return 0;
    };
    int fails = 0;
    for (int i = 0; i < 3; ++i) {
        fails += check_case(
            i, ACLSOLVER_STATUS_SUCCESS, nullptr, true, ACLSOLVER_STATUS_INVALID_VALUE);
        fails += check_case(
            i, ACLSOLVER_STATUS_INTERNAL_ERROR, &g_h, true, ACLSOLVER_STATUS_INTERNAL_ERROR);
        fails += check_case(
            i, ACLSOLVER_STATUS_INTERNAL_ERROR, &g_h, false, ACLSOLVER_STATUS_INTERNAL_ERROR);
    }
    return fails ? 1 : 0;
}
"""


def test_real_qr_stream_guards_before_empty_exit_and_status_check(tmp_path):
    """Stream checks must precede empty-shape exits even if *stream != nullptr."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for real QR guards")
    (tmp_path / "acl").mkdir()
    (tmp_path / "tiling/platform").mkdir(parents=True)
    (tmp_path / "acl/acl.h").write_text(QR_ACL_STUB, encoding="utf-8")
    for rel in ("acl/acl_rt.h", "tiling/platform/platform_ascendc.h"):
        (tmp_path / rel).write_text('#include "acl/acl.h"', encoding="utf-8")
    drv = tmp_path / "stream_driver.cpp"
    binary = tmp_path / "stream_guards"
    drv.write_text(STREAM_GUARD_DRIVER, encoding="utf-8")
    hosts = [
        f"src/{name}/arch35/{name}_host.cpp" for name in ("sgeqrf", "sorgqr", "sormqr")
    ]
    cmd = [
        compiler,
        "-std=c++17",
        *QR_GXX,
        f"-I{tmp_path}",
        str(drv),
        *hosts,
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
