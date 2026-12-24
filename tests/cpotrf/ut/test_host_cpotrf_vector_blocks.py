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

ROOT = Path(__file__).resolve().parents[3]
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
static int aclrtMemsetAsync(void* d, size_t, int value, size_t n, aclrtStream) { memset(d, value, n); return 0; }
static int aclrtGetCurrentContext(aclrtContext* context) { *context = nullptr; return ACL_SUCCESS; }
#define OK(name, params) static int name params { return ACL_SUCCESS; }
OK(aclrtGetLastError, (int)) OK(aclrtPeekAtLastError, (int)) OK(aclrtSynchronizeStream, (aclrtStream))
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


# 场景（n lda ldc batch 见 cases 表）-> 期望的 RESULT 字段：
# 形状类错误按整批回写 -归参序号（smatinv_batched 只允许 n<=32，
# 场景 2 / 4 / 5 按归参 1 拒绝）；
# 场景 6 / 7（batchSize 超 MAX_BATCH 或 < 0）只写 info[0]，
# 场景 8 不写 info，场景 9（n<0）为归参 1。
REAL_BATCHED_EXPECTED = {
    "sgetri_batched": (
        "0 0 0 1 0 0|3 -3 -3 1 -3 0|3 -1 -1 1 -1 0|"
        "3 -6 -6 1 -6 0|3 -3 -3 1 -3 0|3 -6 -6 1 -6 0|"
        "3 -8 -99 1 -8 0|3 -8 -99 1 -8 0|"
        "0 -99 -99 0 0 0|3 -1 -1 1 -1 0"
    ),
    "smatinv_batched": (
        "0 0 0 1 0 0|3 -3 -3 1 -3 0|3 -1 -1 1 -1 0|"
        "3 -5 -5 1 -5 0|3 -1 -1 1 -1 0|3 -1 -1 1 -1 0|"
        "3 -7 -99 1 -7 0|3 -7 -99 1 -7 0|"
        "0 -99 -99 0 0 0|3 -1 -1 1 -1 0"
    ),
}


@pytest.mark.parametrize("mode", range(10))
def test_real_batched_inverse_argument_guards(real_batched_inverse, mode):
    # 守卫被回退时：越界形状不再按整批回写 -1 / -3 / -6，超上限的 batch 越过健全性检查进入校验路径（流守卫另测）。
    results, expected = real_batched_inverse
    assert results.get(str(mode)) == expected.get(mode)
