# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host argument guards for Cgetri and its workspace query."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

# n=4、lda=4（A / pivots / Workspace / devInfo 互不重叠，Lwork=16），每场景一行：RESULT <场景> <status> <devInfo[0]>
# <查询写回的 Lwork> <FillInfo 次数> <计算 kernel 次数>；devInfo 哨兵 -99、查询哨兵 -7 表示 Host 未回写。
CGETRI_DRIVER = r"""static aclFloatComplex g_block[1 << 12];
static int g_fills = 0, g_kernels = 0, g_unbound = 0, g_hostInfo = -99;
void ComplexSolverFillInfo(int* info, int, int value, uint32_t, void*) { ++g_fills; *info = value; }
void ComplexSolverGetri(ComplexSolverShape, const void*, const int*, const void*, int*, bool, uint32_t, void*) { ++g_kernels; }
void ComplexSolverCopyInverse(int, int, const void*, void*, const int*, uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = h;  // 句柄即流令牌；g_unbound 充当「已创建但未绑定流」的句柄
    if (h == &g_unbound) *s = nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    for (int mode = 0; mode < 14; ++mode) {
        g_fills = g_kernels = 0;
        g_launch_error = 0;
        g_attr.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        aclsolverHandle_t handle = &g_fills;
        auto* a = g_block;  // A [0,128)，pivots [128,144)，Workspace [256,384)
        auto* pivots = reinterpret_cast<int*>(g_block + 128);
        auto* work = g_block + 256;
        int* devInfo = reinterpret_cast<int*>(g_block + 512);
        int queried = -7;
        int* lworkOut = &queried;
        int n = 4;
        if (mode == 1 || mode == 9) handle = nullptr;  // 空句柄
        if (mode == 2 || mode == 10) handle = &g_unbound;  // 未绑定流
        if (mode == 3 || mode == 12) n = 4097;  // n 超上限
        if (mode == 11) lworkOut = nullptr;  // 查询入口的 Lwork 为空
        int lda = 4;
        if (mode == 4) lda = 3;  // lda < n
        int lwork = 16;
        if (mode == 5) lwork = 15;  // Lwork < n*n
        if (mode == 6) { g_attr.location.type = 1; devInfo = &g_hostInfo; }  // devInfo 为 Host 指针
        if (mode == 7) pivots = nullptr;  // devIpiv 可空
        if (mode == 8) { n = 0; lda = 1; lwork = 0; a = nullptr; work = nullptr; pivots = nullptr; }  // n=0
        if (mode == 13) g_launch_error = 96;  // 逆变换核入队失败（issue #1681）
        devInfo[0] = -99;
        aclsolverStatus_t status;
        if (mode < 9 || mode == 13) status = aclsolverCgetri(handle, n, a, lda, pivots, work, lwork, devInfo);
        else { g_attr.location.type = 1; status = aclsolverCgetri_bufferSize(handle, n, a, lda, lworkOut); }
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), devInfo[0], queried, g_fills, g_kernels);
    }
}
"""


@pytest.fixture(scope="module")
def cgetri_guards(tmp_path_factory):
    """Compile the cgetri Host translation unit against the ACL stub and map every scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("cgetri_guards")
    for name in ["acl", "tiling/platform"]:
        (stubs / name).mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/utils/lu_acl_stub.h", stubs / "acl/acl.h")
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n', encoding="utf-8")
    out = stubs / "cgetri"
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(out)]
    cmd += ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(ROOT / "src" / "cgetri" / "cgetri_host.cpp"), "-"]
    subprocess.run(cmd, input=CGETRI_DRIVER, text=True, check=True)
    run = subprocess.run([str(out)], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines()]
    results = {int(row[1]): " ".join(row[2:]) for row in rows}
    assert len(results) == 14, run.stdout + run.stderr
    return results, dict(enumerate(CGETRI_EXPECTED.split("|")))


# 场景 → 期望的 RESULT 字段。0：正向对照（devInfo 由计算 kernel 回写，桩不模拟）；1：空句柄；2：未绑定流；3：n 超上限
# 回写 -1；4：lda<n 回写 -3；5：Lwork<n*n 回写 -6；6：devInfo 为 Host 指针，不下发；7：devIpiv 可空，照常下发；8：n=0
# 回写 0；9~12：查询入口——空句柄同样拒绝，未绑定流的 handle 可用并写回 Lwork=n*n，Lwork 为空 / 形状非法返回
# INVALID_VALUE 且不写回；13：逆变换核入队失败（issue #1681）——EXECUTION_FAILED 且不再下发回拷核（kernels=1 仅 Getri）。
CGETRI_EXPECTED = (
    "0 -99 -7 0 2|9 -99 -7 0 0|3 -99 -7 0 0|3 -1 -7 1 0|3 -3 -7 1 0|3 -6 -7 1 0|3 -99 -7 0 0|0 -99 -7 0 2|"
    "0 0 -7 1 0|9 -99 -7 0 0|0 -99 16 0 0|3 -99 -7 0 0|3 -99 -7 0 0|5 -99 -7 0 1"
)


@pytest.mark.parametrize("mode", range(14))
def test_cgetri_entry_guards(cgetri_guards, mode):
    # 守卫被回退时：越界形状 / 不足的工作区不再回写 -1 / -3 / -6，Host 指针的 devInfo 与未绑定流的 handle 被放行。
    results, expected = cgetri_guards
    assert results.get(mode) == expected.get(mode)
