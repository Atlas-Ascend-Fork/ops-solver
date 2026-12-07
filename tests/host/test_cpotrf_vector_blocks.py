# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""cpotrf 的 VectorBlocks 平台/核数守卫：非法平台或任务数不得返回非正的 block 数（#940）。"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# ---------------------------------------------------------------------------
# cpotrf 的 VectorBlocks 守卫（issue #940）：逐字抽取函数在 Host 编译执行。
# ---------------------------------------------------------------------------
DEVICE_HEADER = ROOT / "src" / "cpotrf" / "arch35" / "cholesky_device.h"

BLOCKS_PREAMBLE = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* instance;
    static PlatformAscendCManager* GetInstance() { return instance; }
    unsigned GetCoreNumAiv() { return cores; }
    unsigned cores = 0;
};
PlatformAscendCManager* PlatformAscendCManager::instance = nullptr;
}
int VectorBlocks(int64_t tasks);
// argv[1]=平台单例是否存在（0/1），argv[2]=AIV core 数，argv[3]=task 数；RESULT <block 数>
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    static platform_ascendc::PlatformAscendCManager platform;
    platform.cores = static_cast<unsigned>(std::atoi(argv[2]));
    platform_ascendc::PlatformAscendCManager::instance = std::atoi(argv[1]) ? &platform : nullptr;
    std::printf("RESULT %d\n", VectorBlocks(std::atoll(argv[3])));
    return 0;
}
"""

# (单例是否存在, AIV core 数, task 数, 期望 block 数)：非法的 core/task 数至少 1 个 block
BLOCK_CASES = (
    (0, 0, 64, 1),  # 平台单例未初始化：不得解引用空指针
    (1, 0, 64, 1),  # core 数非正：不得生成无效 blockDim
    (1, 8, 0, 1),  # task 数为 0
    (1, 8, -5, 1),  # task 数为负
    (1, 8, 3, 3),
    (1, 8, 64, 8),
)


@pytest.fixture(scope="module")
def vector_blocks_binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted VectorBlocks")
    header = DEVICE_HEADER.read_text(encoding="utf-8")
    start = header.index("int VectorBlocks(int64_t tasks)")
    end = header.index("\n}\n", start) + len("\n}\n")
    function = header[start:end]
    directory = tmp_path_factory.mktemp("cholesky_vector_blocks")
    source, binary = directory / "vector_blocks.cpp", directory / "vector_blocks"
    source.write_text(BLOCKS_PREAMBLE + function, encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    return binary


@pytest.mark.parametrize("singleton,cores,tasks,expected", BLOCK_CASES)
def test_vector_blocks_never_returns_non_positive(
    vector_blocks_binary, singleton, cores, tasks, expected
):
    # 守卫被回退时：空单例用例段错误，core 数为 0 的用例返回 64 个 block
    command = [str(vector_blocks_binary), str(singleton), str(cores), str(tasks)]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, "VectorBlocks crashed on an invalid platform"
    assert completed.stdout.split() == ["RESULT", str(expected)]


# ---- 实数批量求逆入口（aclsolverSgetriBatched / aclsolverSmatinvBatched）的入参守卫（#329 / #954）----
# 两个 Host 翻译单元整体编译到 ACL 桩上（指针一律按 Device 应答、区间 4 GiB、上下文为空：通过入参校验的 n>0 路径以
# NOT_INITIALIZED 结束）。每场景一行：RESULT <场景> <status> <info[0]> <info[1]> <回写次数> <回写值> <计算 kernel 次数>。
REAL_BATCHED_STUB = r"""#pragma once
#include <cstring>
using aclError = int; using aclrtStream = void*; using aclrtContext = void*; using aclrtEvent = void*;
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEM_MALLOC_NORMAL_ONLY = 1, ACL_MEM_LOCATION_TYPE_DEVICE = 0;
struct aclrtPtrAttributes { struct { int type; int id; } location; };
static aclrtPtrAttributes g_device = {{ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
static int aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* attr) { *attr = g_device; return ACL_SUCCESS; }
static int aclrtMemGetAddressRange(void* p, void** b, size_t* n) { *b = p; *n = 1UL << 32; return ACL_SUCCESS; }
static int aclrtMemcpyAsync(void* d, size_t, const void* s, size_t n, int, aclrtStream) { memcpy(d, s, n); return 0; }
static int aclrtGetCurrentContext(aclrtContext* context) { *context = nullptr; return ACL_SUCCESS; }
#define OK(name, params) static int name params { return ACL_SUCCESS; }
OK(aclrtPeekAtLastError, (int)) OK(aclrtSynchronizeStream, (aclrtStream))
OK(aclrtFree, (void*)) OK(aclrtFreeHost, (void*)) OK(aclrtRecordEvent, (aclrtEvent, aclrtStream))
OK(aclrtStreamWaitEvent, (aclrtStream, aclrtEvent))
#define FAIL(name, params) static int name params { return 1; }
FAIL(aclrtMalloc, (void**, size_t, int)) FAIL(aclrtMallocHost, (void**, size_t)) FAIL(aclrtCreateEvent, (aclrtEvent*))
"""
REAL_BATCHED_DRIVER = r"""#include "src/smatinv_batched/smatinv_batched_host.cpp"
#include "src/sgetri_batched/sgetri_batched_host.cpp"
static float g_block[1 << 10];
static int g_pivots[128], g_info[4];  // 独立于 g_block：info 的读写不越出数组
static int g_fills = 0, g_value = 0, g_kernels = 0, g_token = 0;
extern "C" void real_lu_fill_info_do(void* info, int count, int value, aclrtStream) {
    ++g_fills; g_value = value;
    for (int i = 0; i < count && i < 4; ++i) static_cast<int*>(info)[i] = value;  // count 达 10^7，只写前 4 个
}
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(real_lu_inverse_do, (const void*, const void*, const void*, void*, int, int, int, int, bool, bool, aclrtStream))
STUB(real_lu_small_do, (const void*, void*, const void*, void*, int, int, bool, bool, aclrtStream))
STUB(real_lu_finite_do, (const void*, void*, int, int, int, int, bool, int, aclrtStream))
extern "C" int real_lu_blocked_inverse_do(const void*, const void*, const void*, void*,
                                          void*, int, int, int, int, bool, bool, aclrtStream) { ++g_kernels; return 0; }
extern "C" int real_lu_vector_cores() { return 2; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* s) {
    *s = static_cast<_aclsolver_handle*>(handle)->stream;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main(int argc, char** argv) {
    const bool matinv = std::strcmp(argv[1], "smatinv_batched") == 0;
    static const int cases[10][4] = {{0, 1, 1, 2}, {4, 3, 4, 2}, {4097, 4097, 4097, 2}, {4, 4, 3, 2},
                                     {33, 16417, 33, 2}, {33, 33, 16417, 2}, {4, 4, 4, real_lu::MAX_BATCH + 1},
                                     {4, 4, 4, -1}, {4, 4, 4, 0}, {-1, 1, 1, 2}};
    for (int mode = 0; mode < 10; ++mode) {
        g_fills = g_kernels = g_value = 0;
        _aclsolver_handle handle;
        handle.stream = &g_token;
        const float *a[2] = {g_block, g_block + 256}; float *c[2] = {g_block + 512, g_block + 768};
        int *pivots = g_pivots, *info = g_info;
        int n = cases[mode][0], lda = cases[mode][1], ldc = cases[mode][2], batch = cases[mode][3];
        if (mode == 2 && matinv) n = 33;  // smatinv_batched 的 n 上限是 32（sgetri_batched 为 4096）
        info[0] = info[1] = -99;
        aclsolverStatus_t rc;
        if (matinv) rc = aclsolverSmatinvBatched(&handle, n, a, lda, c, ldc, info, batch);
        else rc = aclsolverSgetriBatched(&handle, n, a, lda, pivots, c, ldc, info, batch);
        std::printf("RESULT %d %d %d %d %d %d %d\n", mode, int(rc), info[0], info[1], g_fills, g_value, g_kernels);
    }
}
"""


@pytest.fixture(scope="module", params=["sgetri_batched", "smatinv_batched"])
def real_batched_inverse(request, tmp_path_factory):
    """Compile both real batched inverse Host translation units against the ACL stub and collect the RESULT rows."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("real_batched_inverse")
    (stubs / "acl").mkdir()
    (stubs / "acl/acl.h").write_text(REAL_BATCHED_STUB, encoding="utf-8")
    (stubs / "acl/acl_rt.h").write_text('#include "acl.h"\n', encoding="utf-8")
    out = str(stubs / "entries")
    cmd = [compiler, "-std=c++17", "-w", "-x", "c++", "-I" + str(stubs), "-o", out]
    cmd += ["-I" + str(ROOT / "include"), "-I" + str(ROOT), "-"]
    subprocess.run(cmd, input=REAL_BATCHED_DRIVER, text=True, check=True)
    command = [out, request.param]
    run = subprocess.run(command, capture_output=True, text=True, check=True)
    # 每行 "RESULT <场景> <字段…>"：去掉前缀后按场景序号建表
    results = dict(line[7:].split(None, 1) for line in run.stdout.splitlines())
    return results, dict(enumerate(REAL_BATCHED_EXPECTED.get(request.param).split("|")))


# 场景（n lda ldc batch 见 cases 表）→ 期望的 RESULT 字段：形状类错误按整批回写 -归参序号（smatinv_batched 只允许
# n<=32，场景 2 / 4 / 5 按归参 1 拒绝）；场景 6 回写 -8 / -7，场景 7 只写 info[0]，场景 8 不写 info，9（n<0）为归参 1。
REAL_BATCHED_EXPECTED = {
    "sgetri_batched": "0 0 0 1 0 0|3 -3 -3 1 -3 0|3 -1 -1 1 -1 0|3 -6 -6 1 -6 0|3 -3 -3 1 -3 0|3 -6 -6 1 -6 0|"
    "3 -8 -8 1 -8 0|3 -8 -99 1 -8 0|0 -99 -99 0 0 0|3 -1 -1 1 -1 0",
    "smatinv_batched": "0 0 0 1 0 0|3 -3 -3 1 -3 0|3 -1 -1 1 -1 0|3 -5 -5 1 -5 0|3 -1 -1 1 -1 0|3 -1 -1 1 -1 0|"
    "3 -7 -7 1 -7 0|3 -7 -99 1 -7 0|0 -99 -99 0 0 0|3 -1 -1 1 -1 0",
}


@pytest.mark.parametrize("mode", range(10))
def test_real_batched_inverse_argument_guards(real_batched_inverse, mode):
    # 守卫被回退时：越界形状不再按整批回写 -1 / -3 / -6，超上限的 batch 越过健全性检查进入校验路径（流守卫另测）。
    results, expected = real_batched_inverse
    assert results.get(str(mode)) == expected.get(mode)


# ---- 复数 Cholesky 分解 / 求逆族 Host 入口（src/{cpotrf,cpotri}/arch35/*.cpp）的入参守卫 ----
# 两个 Host 翻译单元用 -include 整体编译到精简 ACL 桩上：FactorArg / InPlaceError / QueryWorkspace / DeviceSpan /
# ResolveEntryStream / LaunchStatus 均为真实实现，只有设备侧 TU 的 Finish（空 info 拒绝、否则预写 info[0] = -argument）
# 与 Factor / Inverse 换成计数桩。每场景一行 RESULT <场景> <status> <info[0]> <Lwork> <预写次数> <kernel 次数>。
CPLX_ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
using V = void*; using CV = const void*; using aclError = int; using aclrtStream = V;
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 1, ACL_MEMCPY_HOST_TO_DEVICE = 0;
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
struct aclrtPtrAttributes { struct { int type; long long id; } location; }; OK(aclrtFreeHost, (void* p), std::free(p))
int g_info[4]; static int g_infoHost = 0, g_streamFail = 0; static size_t g_span = 1 << 20;
inline int aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* a) {
    *a = aclrtPtrAttributes{{g_infoHost && p == g_info ? ACL_MEM_LOCATION_TYPE_HOST : ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
    return ACL_SUCCESS; }
OK(aclrtMemGetAddressRange, (V p, V* b, size_t* n), *b = p, *n = g_span) OK(aclrtGetDevice, (int* id), *id = 0)
OK(aclrtPeekAtLastError, (int)) inline const char* aclrtGetSocName() { return "Ascend950PR"; }
OK(aclrtMemcpy, (V, size_t, CV, size_t, int)) OK(aclrtMallocHost, (V* p, size_t n), *p = std::malloc(n))
OK(aclrtMemcpyAsync, (V, size_t, CV, size_t, int, aclrtStream)) OK(aclrtSynchronizeStream, (aclrtStream))
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
    static PlatformAscendCManager instance; return &instance; } unsigned GetCoreNumAiv() { return 48; } }; }
"""
CPLX_DRIVER = r"""using C = aclsolverFloatComplex; static C g_a[1 << 14], g_w[1 << 17];
static int g_writes = 0, g_kernels = 0; struct _aclsolver_handle {}; static _aclsolver_handle g_handle;
namespace Cholesky {
aclsolverStatus_t ReportError(aclsolverStatus_t status, const char*) { return status; }
aclsolverStatus_t Finish(aclsolverHandle_t, int* info, int argument) {
    if (!info) return ACLSOLVER_STATUS_INVALID_VALUE;
    *info = -argument; ++g_writes;
    return argument ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS; }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(Factor, (aclrtStream, bool, int, C*, C**, int, int*, int, C*))
STUB(Inverse, (aclrtStream, bool, int, C*, int, C*, int*))
bool UseBufferedSolve(int, int, int) { return false; }
}  // namespace Cholesky
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = g_streamFail == 1 ? nullptr : h;
    return g_streamFail == 2 ? ACLSOLVER_STATUS_INTERNAL_ERROR : ACLSOLVER_STATUS_SUCCESS; }
int main() { for (int mode = 0; mode < 19; ++mode) {
    g_writes = g_kernels = g_infoHost = g_streamFail = 0; g_info[0] = -99; aclsolverHandle_t handle = &g_handle;
    aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER; int n = 200, queried = -7; int* lw = &queried;
    C* a = g_a; C* w = g_w; int* info = g_info; if (mode == 4) n = 4; if (mode == 6) n = 4097; if (mode == 13) n = 0;
    int lda = n > 0 ? n : 1; int lwork = mode == 18 ? Cholesky::InverseWorkspace(n) : Cholesky::FactorWorkspace(n);
    if (mode == 10) lwork = lwork > 0 ? lwork - 1 : 0; if (mode == 13) lwork = 0; if (mode == 2) handle = nullptr;
    if (mode == 0 || mode == 5) uplo = aclsolverFillMode_t(2); if (mode == 1) lw = nullptr; if (mode == 8) lda = 1;
    if (mode == 7) a = nullptr; if (mode == 9) w = nullptr; if (mode == 11) info = nullptr;
    if (mode == 14) g_infoHost = 1; if (mode == 15) g_streamFail = 1; if (mode == 16) g_streamFail = 2;
    aclsolverStatus_t status = ACLSOLVER_STATUS_INTERNAL_ERROR;
    if (mode < 4) status = aclsolverCpotrf_bufferSize(handle, uplo, n, a, lda, lw);
    else if (mode == 4) status = aclsolverCpotri_bufferSize(handle, uplo, n, a, lda, lw);
    else if (mode < 17) status = aclsolverCpotrf(handle, uplo, n, a, lda, w, lwork, info);
    else status = aclsolverCpotri(handle, uplo, n, a, lda, w, lwork, info);
    std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), g_info[0], queried, g_writes, g_kernels);
} }
"""


@pytest.fixture(scope="module")
def complex_cholesky_binary(tmp_path_factory):
    """Compile the complex Cholesky Host TUs onto a minimal ACL stub and map each scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("g++ required")
    stubs = tmp_path_factory.mktemp("complex_cholesky")
    for folder in ["acl", "tiling/platform"]:
        (stubs / folder).mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(CPLX_ACL_STUB)
    (stubs / "tiling/platform/platform_ascendc.h").write_text('#include "acl/acl.h"\n')
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(stubs / "entries")]
    cmd += ["-Wl,--unresolved-symbols=ignore-all", "-I" + str(stubs)]
    cmd += ["-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    for unit in ["cpotrf/arch35/cpotrf", "cpotri/arch35/cpotri"]:
        cmd += ["-include", str(ROOT / "src" / (unit + ".cpp"))]
    subprocess.run(cmd + ["-"], input=CPLX_DRIVER, text=True, check=True)
    run = subprocess.run(
        [str(stubs / "entries")], capture_output=True, text=True, check=True
    )
    rows = [line.split() for line in run.stdout.splitlines()]
    assert len(rows) == 19, run.stdout + run.stderr
    return {int(row[1]): " ".join(row[2:]) for row in rows}


# 场景 → 期望的 RESULT 字段（哨兵 -99 / -7 = 未回写）。0~4：查询入口的 uplo 非法 / Lwork 为空 / handle 为空 / 两个工作区
# 查询值；5~16：Cpotrf 的 uplo / n / A / lda / Workspace 缺失 / Lwork 不足 / info 缺失 / 正向对照 / n=0 只预写 0 /
# info 为 Host 指针 / 未绑定流 / 流查询失败原码透传；17 / 18：Cpotri 拿 Cpotrf 的 Lwork 被拒 / 正向对照。
CPLX_EXPECTED = (
    "3 -99 -7 0 0|3 -99 -7 0 0|1 -99 -7 0 0|0 -99 27040 0 0|0 -99 49 0 0|3 -1 -7 1 0|3 -2 -7 1 0|3 -3 -7 1 0|"
    "3 -4 -7 1 0|3 -5 -7 1 0|3 -6 -7 1 0|3 -99 -7 0 0|0 0 -7 1 1|0 0 -7 1 0|3 -99 -7 0 0|3 0 -7 1 0|6 0 -7 1 0|"
    "3 -6 -7 1 0|0 0 -7 1 1"
)


@pytest.mark.parametrize("mode", range(19))
def test_complex_cholesky_host_entry_guards(complex_cholesky_binary, mode):
    expected = dict(enumerate(CPLX_EXPECTED.split("|")))
    assert complex_cholesky_binary.get(mode) == expected.get(mode)
