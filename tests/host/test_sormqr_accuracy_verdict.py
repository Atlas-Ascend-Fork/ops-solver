# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""sormqr_test 的 SQRT03 判据对非有限输出的裁决：整个测试 TU 在 Host 编译，直接调用判据函数。"""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
# CPU 传输桩：sormqr_test.cpp 及其工具头用到的 ACL 声明。判据用例不执行任何运行时调用，
# 未用到的会话类接口只给声明，链接时由 --gc-sections 回收
ACL_STUB = r"""#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_ERROR_INVALID_PARAM = 100000;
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
inline int aclrtMemset(void* d, size_t capacity, int v, size_t n) {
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
int aclInit(const char*);
int aclFinalize();
int aclrtSetDevice(int);
int aclrtResetDevice(int);
int aclrtCreateStream(aclrtStream*);
int aclrtDestroyStream(aclrtStream);
int aclrtMemsetAsync(void*, size_t, int, size_t, aclrtStream);
int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream);
"""
# sormqr_test.cpp 的判据函数在匿名命名空间里，整文件包含后直接调用；main 改名以免重名
VERDICT_TEST = r"""#include <limits>
#include <acl/acl.h>
#define main original_sormqr_main
#include "sormqr_test.cpp"
#undef main

namespace
{
int cases = 0;
int failures = 0;

void Check(bool got, bool expected, const char *label)
{
    ++cases;
    if (got != expected)
    {
        ++failures;
        std::printf("FAILED %s\n", label);
    }
}
}  // namespace

int main()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // side = LEFT，op(Q) 为 8 阶；A / tau 与 RunShape 一样取自 CPU geqrf
    const MCase c{ACLSOLVER_SIDE_LEFT, ACLSOLVER_OP_N, 8, 4, 3, 8, 8};
    std::vector<float> A, tau, C0;
    MakeInput(true, c.m, c.n, c.k, c.lda, c.ldc, 1, A, tau, C0);
    std::vector<float> reference = C0;
    OrmqrCpu(true, false, c.m, c.n, c.k, A, c.lda, tau, reference, c.ldc);
    std::vector<float> Q;
    OrmqrPackQInput(c, A, &Q);
    QrCore::Org2r(c.Nq(), c.Nq(), c.k, Q.data(), c.Nq(), tau.data());
    double ratio = 0.0;
    const bool passed = OrmqrJudge(c, A, tau, C0, reference, Q, 0, 0, false, &ratio);
    Check(passed, true, "CPU reference passes");
    for (float bad : {nan, inf, -inf})
    {
        // 单个非有限值：与它同列的其余误差再大也被整列丢弃
        std::vector<float> broken = reference;
        broken[0] = bad;
        const bool single = OrmqrJudge(c, A, tau, C0, broken, Q, 0, 0, false, &ratio);
        Check(single, false, "single non-finite op1 fails");
        std::vector<float> whole(static_cast<size_t>(c.m) * c.n, bad);
        const bool every = OrmqrJudge(c, A, tau, C0, whole, Q, 0, 0, false, &ratio);
        Check(every, false, "all non-finite op1 fails");
        std::vector<float> brokenQ = Q;
        brokenQ[0] = bad;
        Check(OrmqrJudge(c, A, tau, C0, reference, brokenQ, 0, 0, false, &ratio), false,
              "non-finite explicit Q fails");
    }
    std::printf("cases=%d failures=%d\n", cases, failures);
    return failures != 0;
}
"""


def test_nonfinite_outputs_fail_the_sqrt03_verdict(tmp_path):
    """op1（被测 Sormqr 的输出）或显式 Q 含 NaN / Inf 时 OrmqrJudge 须判失败，CPU 参考输出仍判通过。"""
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++17 compiler required")
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(ACL_STUB)
    (tmp_path / "verdict_test.cpp").write_text(VERDICT_TEST)
    binary = tmp_path / "verdict"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-fno-fast-math",
            "-ffunction-sections",
            "-fdata-sections",
            "-I" + str(tmp_path),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "test" / "sormqr"),
            str(tmp_path / "verdict_test.cpp"),
            "-Wl,--gc-sections",
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "cases=10 failures=0" in run.stdout, run.stdout + run.stderr


# ---- 实数 QR 族 Host 入口（src/{sgeqrf,sorgqr,sormqr}/arch35/*_host.cpp）的形状 / 工作区守卫----
# 三个 Host 翻译单元与精简 ACL 桩、表驱动驱动一起编译链接，kernel 为计数桩；每场景一行 RESULT <op> <mode> <status> <info[0]>
# <Lwork> <kernel 次数>（哨兵 -99 / -7 = 未回写），ge / gq / mq 对应三个算子；mode 0~2 依次为首判据失败、Lwork 为空、超上限。
QR_ACL_STUB = r"""#pragma once
#include <cstdlib>
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
using aclError = int; using aclrtStream = void*; inline const char* aclrtGetSocName() { return "Ascend950PR"; }
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEM_LOCATION_TYPE_HOST = 1;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_HOST_TO_DEVICE = 0; OK(aclrtGetDevice, (int* id), *id = 0)
struct aclrtPtrAttributes { struct { int type; long long id; } location; };
static aclrtPtrAttributes g_attr{{ACL_MEM_LOCATION_TYPE_DEVICE, 0}}, g_hostAttr{{ACL_MEM_LOCATION_TYPE_HOST, 0}};
// 归属桩：驱动登记进 g_deviceBuffers 的才是 Device 缓冲，其余指针（如 _bufferSize 的 Lwork）报 Host
// （#986 起查询入口按归属拒绝 Device 侧 Lwork，不能再把所有指针一律报成 Device）
inline const void* g_deviceBuffers[8] = {};
OK(aclrtMemcpy, (void* d, size_t, const void* s, size_t, int), __builtin_memcpy(d,s,4)) OK(aclrtPeekAtLastError, (int))
OK(aclrtMemGetAddressRange, (void* p, void** b, size_t* n), *b = p, *n = 1 << 20) OK(aclrtFree, (void* p), std::free(p))
OK(aclrtMemcpyAsync, (void*, size_t, const void*, size_t, int, aclrtStream)) OK(aclrtFreeHost, (void* p), std::free(p))
OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30) OK(aclrtSynchronizeStream, (aclrtStream))
OK(aclrtPointerGetAttributes, (const void* p, aclrtPtrAttributes* a), *a = g_hostAttr; for (auto q : g_deviceBuffers) if (q != nullptr && q == p) *a = g_attr)
OK(aclrtMallocHost, (void** p, size_t n), *p = std::malloc(n))
OK(aclrtMalloc, (void** p, size_t n, int), *p = std::malloc(n))
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
static PlatformAscendCManager i; return &i; } int GetCoreNumAic() { return 2; } int GetCoreNumAiv() { return 48; } }; }
"""
QR_DRIVER = r"""#include "cann_ops_solver.h"
#include <cstdio>
static float g_a[1 << 14], g_tau[64], g_c[1 << 12], g_w[1 << 20];
static int g_info[2] = {-99, -99}, g_kernels = 0, g_h;
using I = int32_t; using L = int64_t; using U = uint32_t; using G = uint8_t*;  // G 与 utils/gm_addr.h 的 GM_ADDR 一致
void sgeqrf_kernel_do(U, void*, G, G, G, I, I, I, I, I, I, L, L, L, L, G) { ++g_kernels; }
void sorgqr_kernel_do(U, void*, G, G, G, I, I, I, I, I, I, L, L, L, L, L, L, G) { ++g_kernels; }
void sormqr_kernel_do(U, void*, G, G, G, G, G, I, I, I, I, I, I, I, U, U, L, L, L, L, L, L, L) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = h; return {}; }
#define PRINT(op) std::printf("RESULT " #op " %d %d %d %d %d\n", mode, int(st), g_info[0], got, g_kernels)
int main() {
    const void* dev[] = {g_a, g_tau, g_c, g_w, g_info}; for (int i = 0; i < 5; ++i) g_deviceBuffers[i] = dev[i];
    for (int mode = 0; mode < 11; ++mode) {
        g_kernels = 0; g_info[0] = -99; aclsolverHandle_t h = &g_h; aclsolverStatus_t st; float* tau = g_tau;
        int m = 8, n = 4, lda = 8, lwork = 1 << 20, got = -7; int* lw = &got; int* info = g_info;
        if (mode == 0) lda = 3; if (mode == 1) lw = nullptr; if (mode == 2 || mode == 6) m = lda = 8193;
        if (mode == 4) n = 0; if (mode == 5) info = nullptr; if (mode == 7) lwork = 1; if (mode == 10) h = nullptr;
        if (mode == 8) tau = nullptr; if (mode < 5) st = aclsolverSgeqrf_bufferSize(h, m, n, g_a, lda, lw);
        else st = aclsolverSgeqrf(h, m, n, g_a, lda, tau, g_w, lwork, info); PRINT(ge);
    }
    for (int mode = 0; mode < 9; ++mode) {
        g_kernels = 0; g_info[0] = -99; aclsolverStatus_t st;
        int m = 8, n = 4, k = 2, lda = 8, lwork = 1 << 20, got = -7; int* lw = &got; int* info = g_info;
        if (mode == 0) m = 4, n = 5; if (mode == 1) lw = nullptr; if (mode == 2) m = lda = 4097;
        if (mode == 4) k = 5; if (mode == 5) lda = 3; if (mode == 6) lwork = 1; if (mode == 8) n = k = 0;
        if (mode < 4) st = aclsolverSorgqr_bufferSize(&g_h, m, n, k, g_a, lda, g_tau, lw);
        else st = aclsolverSorgqr(&g_h, m, n, k, g_a, lda, g_tau, g_w, lwork, info); PRINT(gq);
    }
    for (int mode = 0; mode < 10; ++mode) {
        g_kernels = 0; g_info[0] = -99; aclsolverStatus_t st;
        int m = 8, n = 4, k = 2, lda = 8, ldc = 8, lwork = 1 << 20, got = -7; int* lw = &got; int* info = g_info;
        aclsolverSideMode_t side = ACLSOLVER_SIDE_LEFT; aclsolverOperation_t trans = ACLSOLVER_OP_N;
        if (mode == 0) side = aclsolverSideMode_t(7); if (mode == 1) lw = nullptr; if (mode == 2 || mode == 9) k = 0;
        if (mode == 4) trans = aclsolverOperation_t(7); if (mode == 5) k = 9; if (mode == 6) lda = 3;
        if (mode == 7) ldc = 3; if (mode == 8) lwork = 1;
        if (mode < 3) st = aclsolverSormqr_bufferSize(&g_h, side, trans, m, n, k, g_a, lda, g_tau, g_c, ldc, lw);
        else st = aclsolverSormqr(&g_h, side, trans, m, n, k, g_a, lda, g_tau, g_c, ldc, g_w, lwork, info); PRINT(mq);
    }
}
"""
QR_GXX = ["-Iinclude", "-Wl,--unresolved-symbols=ignore-all"]
QR_CASES = (
    "ge 0 3 -99 -7 0|ge 1 3 -99 -7 0|ge 2 7 -99 -7 0|ge 3 0 -99 4608 0|ge 4 0 -99 0 0|ge 5 3 -99 -7 0|"
    "ge 6 7 -1 -7 0|ge 7 3 -7 -7 0|ge 8 3 -5 -7 0|ge 9 0 -99 -7 1|ge 10 9 -99 -7 0|"
    "gq 0 3 -99 -7 0|gq 1 3 -99 -7 0|gq 2 7 -99 -7 0|gq 3 0 -99 17024 0|gq 4 3 -3 -7 0|gq 5 3 -5 -7 0|"
    "gq 6 3 -8 -7 0|gq 7 0 -99 -7 1|gq 8 0 0 -7 0|"
    "mq 0 3 -99 -7 0|mq 1 3 -99 -7 0|mq 2 0 -99 0 0|mq 3 0 -99 -7 1|mq 4 3 -2 -7 0|mq 5 3 -5 -7 0|"
    "mq 6 3 -7 -7 0|mq 7 3 -10 -7 0|mq 8 3 -12 -7 0|mq 9 0 0 -7 0"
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
