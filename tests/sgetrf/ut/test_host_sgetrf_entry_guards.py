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

# ---------------------------------------------------------------------------
# aclsolverSgetrf 两个入口（bufferSize 与 exec）的形状 / Device / 工作区守卫
# （src/sgetrf/sgetrf_host.cpp）。被测源码自 aclsolverSgetrf_bufferSize 起的入口文本
# 原样拼到精简桩上编译（覆盖两个入口的成对契约，检视意见：此前仅拼接匿名命名空间段
# 导致 bufferSize 侧无断言）；real_lu 校验器与 kernel 换成计数桩，exec 场景每行
# RESULT <场景> <status> <info> <回写> <校验> <kernel 路径>，bufferSize 场景每行
# BS <场景> <status> <lwork>。
SGETRF_SOURCE = ROOT / "src" / "sgetrf" / "sgetrf_host.cpp"
SGETRF_STUB = r"""#include <algorithm>
#include <cstdio>
using aclsolverHandle_t = void *; using aclrtStream = void *;
enum aclsolverStatus_t { ACLSOLVER_STATUS_SUCCESS = 0, ACLSOLVER_STATUS_INVALID_VALUE = 3,
                          ACLSOLVER_STATUS_EXECUTION_FAILED = 5, ACLSOLVER_STATUS_HANDLE_IS_NULLPTR = 9 };
static float g_a[1 << 12], g_ws[1 << 12], g_host_a[4], g_host_ws[4];
static int g_piv[64], g_info[1], g_host_piv[4], g_host_info[1], g_h = 0;
static int g_fills = 0, g_checks = 0, g_kernels = 0, g_fail = 0;
static const void *g_device[] = {g_a, g_ws, g_piv, g_info};  // 表内指针视为 Device，g_host_* 一律视为 Host
void real_lu_fill_info_do(void* info, int count, int value, aclrtStream) { ++g_fills; *(int*)info = value; }
// kernel 计数桩：g_kernels 记路径（1 普通 / 2 瘦板 / 4 blocked），g_fail 模拟 blocked kernel 返回非 0
void real_lu_factor_do(void*, int, int, int, void*, void*, aclrtStream) { g_kernels = 1; }
void real_lu_thin_factor_do(void*, void*, int, int, int, void*, void*, aclrtStream) { g_kernels = 2; }
int real_lu_blocked_factor_do(void*, void*, void*, void*, int, int, int, aclrtStream) { g_kernels = 4; return g_fail; }
namespace real_lu
{
inline aclrtStream Stream(aclsolverHandle_t handle) { return handle; }
inline bool Device(const void *pointer) { return std::find(g_device, g_device + 4, pointer) != g_device + 4; }
inline bool ThinFactor(int m, int n) { return m <= 32 && n > 128 && n > m; }  // ThinFactor / BlockedFactor 照抄
inline bool BlockedFactorLegacy(int m, int n) { long long p = (m + 7) / 8 * 8; return m >= 64 && n >= 64 && p * n > 32768; }
inline bool BlockedFactor(int m, int n) { return BlockedFactorLegacy(m, n); }  // 非 950 构建无 tall 分支（real_lu_runtime.h）
inline int FactorWorkspace(int m, int n)  // 与 real_lu_runtime.h 同款（含 blocked 分支公式，issue #1469）
{
    long long size = static_cast<long long>((m + 7) / 8 * 8) * n;
    if (BlockedFactor(m, n))
    {
        long long pitch = (static_cast<long long>(m) + 127) / 128 * 128 + 128;
        long long columns = (static_cast<long long>(n) + 127) / 128 * 128 + 128;
        size = 2 * pitch * columns + (static_cast<long long>(std::min(m, n)) + 7) / 8 * 8;
    }
    return size > 2147483647 ? -1 : static_cast<int>(size);
}
#define OK(name, args, ...) inline aclsolverStatus_t name args{__VA_ARGS__; return ACLSOLVER_STATUS_SUCCESS; }
OK(Launched, (), )
OK(CheckSingle, (aclsolverHandle_t, int, int, float *, int, int *, float *, int, int *, bool), ++g_checks)
OK(CheckFinite, (aclsolverHandle_t, const void *, int, int, int, int, bool, int *, int), ++g_checks)
inline aclsolverStatus_t GuardStream(aclsolverHandle_t handle, aclrtStream &stream)
{
    if (handle == nullptr) return ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;  // 未绑定流分支依赖 aclsolverGetStream，不在范围
    stream = handle; return ACLSOLVER_STATUS_SUCCESS;
}
inline aclsolverStatus_t Invalid(aclsolverHandle_t handle, int *info, int count, int argument)
{
    if (Device(info)) real_lu_fill_info_do(info, count, -argument, handle);
    return ACLSOLVER_STATUS_INVALID_VALUE;
}
OK(EmptyInfo, (aclsolverHandle_t handle, int *info, int count), real_lu_fill_info_do(info, count, 0, handle))
}  // namespace real_lu
#include "sgetrf_entry.inc"
int main()
{
    // bufferSize 与 exec 是成对契约（检视意见）：m > 8192 仅在 BlockedFactorLegacy 命中时放行，
    // 两个入口的放行/拒绝口径必须一致且都有断言。
    for (int mode = 0; mode < 4; ++mode)
    {
        int m = 8, n = 8, lda = 8;
        switch (mode)
        {
            case 0: m = lda = 8193; n = 64; break;   // 分块路径：放行且 Lwork=4325440（与生产 FactorWorkspace 一致）
            case 1: m = lda = 8193; n = 32; break;   // 瘦形状：拒绝，不写 Lwork
            case 2: m = -1; break;                   // 负 m：拒绝
            case 3: m = lda = 8192; n = 262144; break;  // workspace 溢出：拒绝
        }
        int lwork = -7;
        auto status = aclsolverSgetrf_bufferSize(&g_h, m, n, nullptr, lda, &lwork);
        // 场景号取 100+ 与 exec 场景错开：fixture 按空格分词去掉行首标记后做集合断言
        std::printf("BS %d %d %d\n", 100 + mode, int(status), lwork);
    }
    for (int mode = 0; mode < 20; ++mode)
    {
        g_fills = g_checks = g_kernels = g_fail = 0;
        aclsolverHandle_t handle = &g_h; int m = 8, n = 8, lda = 8; auto *a = g_a, *work = g_ws;
        auto *piv = g_piv, *info = g_info;
        switch (mode)
        {
            case 0: m = -1; break; case 1: m = lda = 8193; break; case 2: n = -1; break;
            case 3: m = lda = 8192; n = 262144; break; case 4: a = g_host_a; break; case 5: lda = 7; break;
            case 6: m = 16; n = 256; lda = 16 + 16384; break; case 7: work = g_host_ws; break; case 8: piv = g_host_piv; break;
            case 9: info = g_host_info; break; case 11: n = 0; break; case 10: m = 0; break;
            case 13: m = 16; n = 256; lda = 16; break; case 14: m = n = lda = 256; break; case 15: handle = nullptr; break;
            case 16: m = n = lda = 256; g_fail = 1; break; case 17: m = 16; n = 256; lda = 16 + 16383; break;
            // issue #685：m > 8192 仅放行分块路径——n >= 64 命中 BlockedFactorLegacy 进入分块核，
            // n < 64 的瘦形状仍在参数 1 处拒绝（不落入 8192 缓冲的向量核）。
            case 18: m = lda = 8193; n = 64; break; case 19: m = lda = 8193; n = 32; break;
        }
        g_info[0] = g_host_info[0] = -99; auto status = aclsolverSgetrf(handle, m, n, a, lda, work, piv, info);  // 哨兵
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), *info, g_fills, g_checks, g_kernels);
    }
}
"""
SGETRF_CASES = (
    "100 0 4325440|101 3 -7|102 3 -7|103 3 -7|"
    "0 3 -1 1 0 0|1 3 -1 1 0 0|2 3 -2 1 0 0|3 3 -2 1 0 0|4 3 -3 1 0 0|5 3 -4 1 0 0|6 3 -4 1 0 0|"
    "7 3 -5 1 0 0|8 3 -6 1 0 0|9 3 -99 0 0 0|10 0 0 1 0 0|11 0 0 1 0 0|12 0 -99 0 2 1|13 0 -99 0 2 2|"
    "14 0 -99 0 2 4|15 9 -99 0 0 0|16 5 -99 0 2 4|17 0 -99 0 2 2|18 0 -99 0 2 4|19 3 -1 1 0 0"
)


@pytest.fixture(scope="module")
def sgetrf_entry(tmp_path_factory):
    """Splice the real sgetrf entry text onto the stub, compile, run, and map each scenario to its RESULT fields."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted sgetrf entry")
    text = SGETRF_SOURCE.read_text(encoding="utf-8")
    # 自 bufferSize 起抽取（bufferSize 在匿名命名空间之前）：两个入口的契约同文件同测
    # （检视意见：此前仅拼接匿名命名空间段导致 bufferSize 侧无断言）；前置的
    # real_lu_vector_cores/real_lu_cube_cores 依赖平台头，不在拼接范围。
    start = text.index("aclsolverStatus_t aclsolverSgetrf_bufferSize(")
    tmp = tmp_path_factory.mktemp("sgetrf_entry")
    (tmp / "sgetrf_entry.inc").write_text(text[start:], encoding="utf-8")
    (tmp / "sgetrf_driver.cpp").write_text(SGETRF_STUB, encoding="utf-8")
    exe = str(tmp / "sgetrf_entry")
    cmd = [compiler, "-std=c++17", "-I.", "sgetrf_driver.cpp", "-o", "sgetrf_entry"]
    subprocess.run(cmd, cwd=tmp, check=True)
    run = subprocess.run([exe], capture_output=True, text=True, check=True)
    return {" ".join(line.split()[1:]) for line in run.stdout.splitlines()}


@pytest.mark.parametrize("case", SGETRF_CASES.split("|"))
def test_sgetrf_entry_guards(sgetrf_entry, case):
    """非法入参被 FactorArgument 拒绝并按参数序号回写 devInfo；空问题只回写 0；下发失败不报成功。"""
    assert case in sgetrf_entry, case
