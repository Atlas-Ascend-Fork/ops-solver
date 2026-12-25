# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host entry guards shared by complex LU and batched inverse operators."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

# 每个场景输出一行：RESULT <场景> <status> <info> <FillInfo 次数> <计算 kernel 次数>。
LU_DRIVER = r"""static aclFloatComplex g_device[1 << 17];
static int g_fills = 0, g_kernels = 0;
void ComplexSolverFillInfo(int* info, int, int value, uint32_t, void*) { ++g_fills; *info = value; }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(ComplexSolverGetrf, (ComplexSolverShape, void*, void*, int*, int*, uint32_t, void*))
STUB(ComplexSolverGetri, (ComplexSolverShape, const void*, const int*, const void*, int*, bool, uint32_t, void*))
STUB(ComplexSolverCopyInverse, (int, int, const void*, void*, const int*, uint32_t, void*))
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream) {
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    for (int mode = 0; mode < 4; ++mode) {
        g_fills = g_kernels = 0;
        int handle = 0;
        auto *a = g_device, *work = a + 13824;  // cgetrf(800, 16)：A 占 [0, 102400)，Workspace 占 270336 字节
        auto *pivots = reinterpret_cast<int*>(a + 98304), *devInfo = pivots + 16;
        if (mode == 0) work = a + 32;  // 场景 0：Workspace 落入 A 区间
        if (mode == 1) devInfo = reinterpret_cast<int*>(a + 32);  // 场景 1：devInfo 落入 A 区间
        if (mode == 2) pivots = reinterpret_cast<int*>(a + 32);  // 场景 2：devIpiv / pivots 落入 A 区间
        *devInfo = -99;  // info 哨兵：Host 未回写时应保持不变
#ifdef SCENARIO_cgetrf
        auto status = aclsolverCgetrf(&handle, 800, 16, a, 800, work, pivots, devInfo);
#else
        auto status = aclsolverCgetri(&handle, 8, a, 8, pivots, work, 64, devInfo);
#endif
        std::printf("RESULT %d %d %d %d %d\n", mode, int(status), *devInfo, g_fills, g_kernels);
    }
}
"""


def run_lu_driver(tmp_path_factory, entry, driver):
    """Compile src/<entry>/<entry>_host.cpp against the ACL stub with the given driver, then run the binary."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("complex_lu_" + entry)
    for name in ["acl", "tiling/platform"]:
        (stubs / name).mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/utils/lu_acl_stub.h", stubs / "acl/acl.h")
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n')
    out = stubs / entry  # 被测源码固定为 src/<entry>/<entry>_host.cpp
    cmd = [compiler, "-std=c++17", "-x", "c++", "-DSCENARIO_" + entry, "-o", str(out)]
    cmd += ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(ROOT / "src" / entry / f"{entry}_host.cpp"), "-"]
    subprocess.run(cmd, input=driver, text=True, check=True)
    return subprocess.run([str(out)], capture_output=True, text=True, check=True)


@pytest.fixture(scope="module", params=["cgetrf", "cgetri"])
def complex_lu_overlap(request, tmp_path_factory):
    """Compile one complex LU Host source against the stub, then map every scenario to its RESULT fields."""
    run = run_lu_driver(tmp_path_factory, request.param, LU_DRIVER)
    rows = [line.split() for line in run.stdout.splitlines() if line[:6] == "RESULT"]
    results = {int(row[1]): [int(value) for value in row[2:]] for row in rows}
    assert len(results) == 4, run.stdout + run.stderr
    return results, dict(enumerate(LU_EXPECTED.get(request.param)))


# 场景 → (status, info, FillInfo 次数, 计算 kernel 次数)。0：A 与 Workspace 重叠；1：A 与 devInfo 重叠，info 保持哨兵；
# 2：A 与 devIpiv / pivots 重叠，info 为其归参序号（cgetrf 6 / cgetri 4；#370 的原始缺陷即视图表漏掉 pivots）；
# 3：四缓冲区互不重叠的正向对照（cgetri 的 info 由计算 kernel 回写，桩不模拟，Host 侧不触碰故保持哨兵）。
LU_EXPECTED = {
    "cgetrf": [[3, -5, 1, 0], [3, -99, 0, 0], [3, -6, 1, 0], [0, 0, 1, 1]],
    "cgetri": [[3, -5, 1, 0], [3, -99, 0, 0], [3, -4, 1, 0], [0, -99, 0, 2]],
}


@pytest.mark.parametrize("mode", range(4))
def test_complex_lu_overlap_guard(complex_lu_overlap, mode):
    # 场景 0/1/2：A 与 Workspace / devInfo / pivots 重叠，守卫返回 INVALID_VALUE 且不下发计算 kernel；与 devInfo 重叠时
    # 区间不可信、不回写 info，其余按归参序号回写。场景 3 为正向对照，守卫误伤时正常调用会被拒或不下发 kernel。
    results, expected = complex_lu_overlap
    assert results.get(mode) == expected.get(mode)


# ---- 复数批量求逆入口的入参守卫与跨缓冲重叠校验（aclsolverCgetriBatched / aclsolverCmatinvBatched，#371 / #329）----
# !916 只守护了单矩阵入口；这里经 run_lu_driver 用同一份桩编译两个 batched 翻译单元，每个场景输出一行 RESULT。
BATCHED_DRIVER = r"""static aclFloatComplex g_block[1 << 15];
static int g_fills = 0, g_kernels = 0, g_hostInfo[2] = {-99, -99};
void ComplexSolverFillInfo(int* info, int count, int value, uint32_t, void*) {
    for (++g_fills; count > 0; --count) *info++ = value;
}
void ComplexSolverGetri(ComplexSolverShape, const void*, const int*, const void*, int*, bool, uint32_t, void*) { ++g_kernels; }
void ComplexSolverMatinv(ComplexSolverShape, const void*, const void*, int*, uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = h; return ACLSOLVER_STATUS_SUCCESS; }
int main() {
    for (int mode = 0; mode < 14; ++mode) {
        g_fills = g_kernels = 0;
        g_attr.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        auto* base = reinterpret_cast<char*>(g_block);  // A[0] [0,128) A[1] [128,256)，C[0] [1024,1152) C[1] [1152,1280)
        const aclFloatComplex* a[2] = {reinterpret_cast<aclFloatComplex*>(base), reinterpret_cast<aclFloatComplex*>(base + 128)};
        aclFloatComplex* c[2] = {reinterpret_cast<aclFloatComplex*>(base + 1024), reinterpret_cast<aclFloatComplex*>(base + 1152)};
        auto* pivots = reinterpret_cast<int*>(base + 4096);  // PivotArray [4096,4128)
        int* info = reinterpret_cast<int*>(base + 8192);
        int handle = 0, n = 4, lda = 4, batch = 2;  // handle 非空即已绑定流；n=4、batch=2（单个矩阵 128 字节）
        if (mode == 1) pivots = reinterpret_cast<int*>(base + 144);  // 场景 1：PivotArray 落入 A[1]
        if (mode == 2) info = reinterpret_cast<int*>(base + 1032);  // 场景 2：info 落入 C[0]
        if (mode == 4) lda = 3;  // 场景 4：lda < n
        if (mode == 7 || mode == 8) { a[0] = a[1] = nullptr; c[0] = c[1] = nullptr; }
        if (mode == 7) batch = 0;  // 场景 7：batch=0
        if (mode == 8) { n = 0; pivots = nullptr; }  // 场景 8：n=0
        if (mode == 9) batch = -1;  // 场景 9：batch<0
        if (mode == 10) c[0] = reinterpret_cast<aclFloatComplex*>(base);  // 场景 10：C[0] 落入 A[0]
#ifdef SCENARIO_cgetri_batched
        if (mode == 3) info = reinterpret_cast<int*>(base + 4112);  // 场景 3：info 落入 PivotArray
        if (mode == 5) batch = ComplexSolver::MAX_BATCH + 1;  // 场景 5：batch 超上限
#else
        if (mode == 3) info = reinterpret_cast<int*>(base + 8);  // 场景 3：info 落入 A[0]
        if (mode == 5) batch = ComplexSolver::MAX_BATCH_MATINV + 1;
#endif
        if (mode == 6) { g_attr.location.type = 1; info = g_hostInfo; }  // 场景 6：info 为 Host 指针
        const aclFloatComplex** aArg = a;
        aclFloatComplex** cArg = c;
        if (mode == 11) {  // 场景 11：设备指针表 A 落入 C[0]
            aArg = reinterpret_cast<const aclFloatComplex**>(base + 1024);
            aArg[0] = a[0]; aArg[1] = a[1];
        }
        if (mode == 12) {  // 场景 12：设备指针表 C 落入 C[1]
            cArg = reinterpret_cast<aclFloatComplex**>(base + 1152);
            cArg[0] = c[0]; cArg[1] = c[1];
        }
        int saved0 = -99, saved1 = -99;
        if (mode == 13) {  // 场景 13：设备指针表 A 与 info 重叠（info 不可信，不得回写）
            aArg = reinterpret_cast<const aclFloatComplex**>(base + 8192);
            aArg[0] = a[0]; aArg[1] = a[1];
            info = reinterpret_cast<int*>(base + 8192);
            saved0 = info[0]; saved1 = info[1];
        } else {
            info[0] = info[1] = -99;  // 哨兵在重定向之后写入：Host 未回写时应保持不变
        }
#ifdef SCENARIO_cgetri_batched
        auto status = aclsolverCgetriBatched(&handle, n, aArg, lda, pivots, cArg, 4, info, batch);
#else
        auto status = aclsolverCmatinvBatched(&handle, n, aArg, lda, cArg, 4, info, batch);
#endif
        const int r0 = (mode == 13) ? (info[0] == saved0 ? -99 : -1) : info[0];
        const int r1 = (mode == 13) ? (info[1] == saved1 ? -99 : -1) : info[1];
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), r0, r1, g_fills, g_kernels);
    }
}
"""


@pytest.fixture(scope="module", params=["cgetri_batched", "cmatinv_batched"])
def complex_batched_inverse(request, tmp_path_factory):
    """Run the batched inverse Host driver and collect each scenario's RESULT fields."""
    run = run_lu_driver(tmp_path_factory, request.param, BATCHED_DRIVER)
    rows = [line.split() for line in run.stdout.splitlines() if line[:6] == "RESULT"]
    results = {int(row[1]): " ".join(row[2:]) for row in rows}
    assert len(results) == 14, run.stdout + run.stderr
    return results, dict(enumerate(BATCHED_EXPECTED.get(request.param).split("|")))


# 场景 → 期望的 RESULT 字段（status info[0] info[1] FillInfo 次数 计算 kernel 次数）。0：正向对照（info 由 kernel
# 回写，桩不模拟；cmatinv_batched 的场景 1 同）；重叠时区间含 info（2 / 3）不回写，否则按归参序号整批回写（1：-4；
# 10：输出矩阵落入输入矩阵：-5 / -4）；4：lda<n 回写 -3；5：batch 超上限（1000000 / 10000000）、9：batch<0，只回写
# info[0]（-8 / -7）；6：info 为 Host 指针，不下发；7：batch=0 直接成功、不触碰任何指针；8：n=0，info 全量回写 0。
# 11~13：设备指针表 A/C 跨缓冲重叠校验（11：A 表落入 C[0] 回写 -2；12：C 表落入 C[1] 回写 -5 / -4；13：A 表与 info 重叠不回写）。
BATCHED_EXPECTED = {
    "cgetri_batched": "0 -99 -99 0 1|3 -4 -4 1 0|3 -99 -99 0 0|3 -99 -99 0 0|3 -3 -3 1 0|3 -8 -99 1 0|"
    "3 -99 -99 0 0|0 -99 -99 0 0|0 0 0 1 0|3 -8 -99 1 0|3 -5 -5 1 0|3 -2 -2 1 0|3 -5 -5 1 0|3 -99 -99 0 0",
    "cmatinv_batched": "0 -99 -99 0 1|0 -99 -99 0 1|3 -99 -99 0 0|3 -99 -99 0 0|3 -3 -3 1 0|3 -7 -99 1 0|"
    "3 -99 -99 0 0|0 -99 -99 0 0|0 0 0 1 0|3 -7 -99 1 0|3 -4 -4 1 0|3 -2 -2 1 0|3 -4 -4 1 0|3 -99 -99 0 0",
}


@pytest.mark.parametrize("mode", range(14))
def test_complex_batched_inverse_guards(complex_batched_inverse, mode):
    # 重叠视图按归参序号回写 info，归参为 info 自身时不回写；形状 / 上限 / Device 校验失败时不下发计算 kernel。
    results, expected = complex_batched_inverse
    assert results.get(mode) == expected.get(mode)
