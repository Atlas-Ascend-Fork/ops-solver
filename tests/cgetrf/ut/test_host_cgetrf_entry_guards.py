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


# ---- 复数单矩阵 LU 分解入口（aclsolverCgetrf / aclsolverCgetrf_bufferSize）的入参守卫（#265 / 检视 #665）----
# !916 只守护了缓冲区重叠；这里复用同一份 ACL 桩（tests/utils/lu_acl_stub.h）编译 cgetrf 翻译单元。
# 每场景一行：RESULT <场景> <status> <devInfo[0]> <查询写回的 Lwork> <FillInfo 次数> <计算 kernel 次数>（哨兵 -99 / -7 表示 Host 未回写）。
CGETRF_DRIVER = r"""static aclFloatComplex g_device[1 << 17];
static int g_fills = 0, g_kernels = 0, g_unbound = 0;
void ComplexSolverFillInfo(int* info, int, int value, uint32_t, void*) { ++g_fills; *info = value; }
void ComplexSolverGetrf(ComplexSolverShape, void*, void*, int*, int*, uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = h;  // 句柄即流令牌；g_unbound 充当「已创建但未绑定流」的句柄
    if (h == &g_unbound) *s = nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    for (int mode = 0; mode < 19; ++mode) {
        g_fills = g_kernels = 0;
        aclsolverHandle_t handle = &g_fills;
        // (800,16)：A [0,102400)，pivots [786432,786496)，Workspace [110592,381024) 字节，互不重叠
        auto* a = g_device;
        auto* work = a + 13824;
        auto* pivots = reinterpret_cast<int*>(a + 98304);
        int* devInfo = pivots + 16;
        int m = 4, n = 4;
        int queried = -7, *lworkOut = &queried;
        if (mode == 2) n = 8193;  // n 超上限
        if (mode >= 5) { m = 800; n = 16; }  // 分布式面板路径 work=33792
        if (mode == 1 || mode == 12) m = 4097;  // m 超上限
        if (mode == 4 || mode == 5) work = nullptr;  // 小形状 work=0 可空；分布式面板路径 Workspace 为空
        if (mode == 6) pivots = nullptr;  // devIpiv 可空
        if (mode == 7) { m = 0; a = nullptr; work = nullptr; pivots = nullptr; }  // m=0
        if (mode == 8) { n = 0; a = nullptr; work = nullptr; pivots = nullptr; }  // n=0
        int lda = std::max(1, m);
        if (mode == 3) lda = 3;  // lda < m
        if (mode == 9) devInfo = reinterpret_cast<int*>(reinterpret_cast<uintptr_t>(g_device + 49152) + 2);  // 未对齐
        if (mode == 11) lworkOut = nullptr;  // 查询入口 Lwork 为空
        if (mode == 13) handle = &g_unbound;  // 未绑定流
        if (mode == 14) m = -1; if (mode == 15) n = -1;  // 负形状
        if (mode == 16) lda = 17000;  // 查询入口：大 lda 无上限
        if (mode == 17) { m = 1; n = 1; lda = 32768; }  // 执行入口：大 lda 正常下发
        if (mode == 18) { m = 1; n = 1; lda = 40000; }  // 执行入口：更大 lda 仍放行
        devInfo[0] = -99;
        g_attr.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        aclsolverStatus_t status;
        if (mode < 10 || mode == 14 || mode == 15 || mode == 17 || mode == 18) {
            status = aclsolverCgetrf(handle, m, n, a, lda, work, pivots, devInfo);
        } else {
            g_attr.location.type = 1;
            status = aclsolverCgetrf_bufferSize(handle, m, n, a, lda, lworkOut);
        }
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), devInfo[0], queried, g_fills, g_kernels);
    }
}
"""


@pytest.fixture(scope="module")
def cgetrf_guards(tmp_path_factory):
    """Compile the cgetrf Host translation unit against LU_STUB and map every scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("cgetrf_guards")
    (stubs / "acl").mkdir()
    (stubs / "tiling/platform").mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/utils/lu_acl_stub.h", stubs / "acl/acl.h")
    (stubs / "tiling/platform/platform_ascendc.h").write_text(
        '#include "acl/acl.h"\n', encoding="utf-8"
    )
    out = stubs / "cgetrf"
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(out)]
    cmd += ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(ROOT / "src" / "cgetrf" / "cgetrf_host.cpp"), "-"]
    subprocess.run(cmd, input=CGETRF_DRIVER, text=True, check=True)
    run = subprocess.run([str(out)], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines()]
    results = {int(row[1]): " ".join(row[2:]) for row in rows}
    assert len(results) == 19, run.stdout + run.stderr
    return results, dict(enumerate(CGETRF_EXPECTED.split("|")))


# 场景 → 期望的 RESULT 字段。0：正向对照；1~3：m 超上限 / n 超上限 / lda<m 回写 -1 / -2 / -4；4：小形状 work=0，
# Workspace 可空；5：分布式面板路径 Workspace 为空回写 -5；6：devIpiv 可空；7 / 8：m=0 / n=0 只回写 0、不校验空指针、
# 不下发 kernel；9：devInfo 未对齐，不下发；10~13：查询入口——写回 Lwork=33792，Lwork 为空 / 形状非法不写回，未绑定流可用；
# 14 / 15：m<0 / n<0 回写 -1 / -2；16：查询入口接受大 lda；17 / 18：执行入口接受大 lda（分布式面板
# DataCopyPad 的行间隙由 kernel 内 ld（m 派生，m <= 4096）决定，与 lda 无关）。
CGETRF_EXPECTED = (
    "0 0 -7 1 1|3 -1 -7 1 0|3 -2 -7 1 0|3 -4 -7 1 0|0 0 -7 1 1|3 -5 -7 1 0|0 0 -7 1 1|0 0 -7 1 0|"
    "0 0 -7 1 0|3 -99 -7 0 0|0 -99 33792 0 0|3 -99 -7 0 0|3 -99 -7 0 0|0 -99 33792 0 0|3 -1 -7 1 0|3 -2 -7 1 0|"
    "0 -99 33792 0 0|0 0 -7 1 1|0 0 -7 1 1"
)


@pytest.mark.parametrize("mode", range(19))
def test_cgetrf_entry_guards(cgetrf_guards, mode):
    # 守卫被回退时：越界形状不再回写 -1 / -2 / -4，空 Workspace / 未对齐的 devInfo 被放行下发，
    # m=0 / n=0 的调用带着空指针进入校验或下发 kernel，查询入口对空 Lwork 解引用。
    results, expected = cgetrf_guards
    assert results.get(mode) == expected.get(mode)
