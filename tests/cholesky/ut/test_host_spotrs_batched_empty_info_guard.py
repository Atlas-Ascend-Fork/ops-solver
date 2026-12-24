# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：aclsolverSpotrfBatched/aclsolverSpotrsBatched 的 info 设备范围守卫。

覆盖两条回写前置校验口径：空问题路径写 info[0] 前校验设备范围与 count > 0（既有）；
非法参数错误路径按 BatchedErrorCount(count) 校验回写条数——count<0 只写 info[0] 亦按
单槽校验，Host info 被拒且不下发设备写（issue #1333），count==0 无回写不校验。

另覆盖 harness 侧批量 info 容量契约（#1150 回归守卫）：runner.py/contracts.py/
native_benchmark.cpp 按 batchSize 分配、求解仅回传首槽且尾槽保持哨兵；三个
harness 只在设备上运行，本节用例以打桩 torch/ACL 在 Host 钉住该契约。
"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src" / "cholesky" / "arch35" / "cholesky_host.cpp"
HARNESS_DIR = Path(__file__).resolve().parents[1]
BENCHMARK_SOURCE = HARNESS_DIR / "native_benchmark.cpp"

CHOLESKY_ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
using aclError = int;
using aclrtStream = void*;
using aclrtEvent = void*;
using aclrtContext = void*;
enum aclrtEventRecordedStatus { ACL_EVENT_RECORDED_STATUS_NOT_READY, ACL_EVENT_RECORDED_STATUS_COMPLETE };
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_HBM_MEM = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
struct aclrtPtrAttributes {
    struct {
        int type;
        long long id;
    } location;
};
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
OK(aclrtMemcpy, (void* d, size_t, const void* s, size_t n, int), std::memcpy(d, s, n))
static aclrtPtrAttributes g_attr{{0, 0}};
static int g_attr_status = ACL_SUCCESS;
OK(aclrtFreeHost, (void* p), std::free(p))
OK(aclrtGetDevice, (int* id), *id = 0)
inline int aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* a) {
    *a = g_attr;
    return g_attr_status;
}
static size_t g_span = 1 << 20;
OK(aclrtMemGetAddressRange, (void* p, void** b, size_t* n), *b = p, *n = g_span)
OK(aclrtGetLastError, (int)) OK(aclrtPeekAtLastError, (int))
OK(aclrtMallocHost, (void** p, size_t n), *p = std::malloc(n))
OK(aclrtSynchronizeStream, (aclrtStream))
OK(aclrtSynchronizeEvent, (aclrtEvent))
OK(aclrtDestroyEvent, (aclrtEvent))
OK(aclrtRecordEvent, (aclrtEvent, aclrtStream))
OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30)
OK(aclrtMemcpyAsync, (void*, size_t, const void*, size_t, int, aclrtStream))
OK(aclrtFree, (void* p), std::free(p))
OK(aclrtQueryEventStatus, (aclrtEvent, aclrtEventRecordedStatus* status),
   *status = ACL_EVENT_RECORDED_STATUS_COMPLETE)
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
OK(aclrtCreateEvent, (aclrtEvent* e), *e = &g_attr)
inline int aclrtMalloc(void** pointer, size_t size, int) {
    *pointer = std::malloc(size);
    return *pointer == nullptr;
}
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        static PlatformAscendCManager instance;
        return &instance;
    }
    unsigned GetCoreNumAic() { return 2; }
    unsigned GetCoreNumAiv() { return 48; }
};
}
"""

DRIVER = r"""static float g_a[16], g_b[16];
static float *g_list[2] = {g_a, g_a + 8}, *g_blist[2] = {g_b, g_b + 8};
static int g_info[4] = {-99, -99, -99, -99};
static int g_fills = 0, g_kernels = 0;
static _aclsolver_handle g_handle;
namespace Cholesky {
void SetInfo(int* info, int value, int count, aclrtStream) {
    ++g_fills;
    while (count-- > 0) *info++ = value;
}
void SetSolveInfo(int* info, float*[], float*[], int count, aclrtStream stream) { SetInfo(info, 0, count, stream); }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(SmallFactor, (const MatrixBatch&, int*, aclrtStream))
STUB(Invert, (const MatrixBatch&, float*, int, int*, aclrtStream))
STUB(Solve, (const MatrixBatch&, const MatrixBatch&, int, int*, aclrtStream, float*, int))
}  // namespace Cholesky
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream) {
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    for (int mode = 0; mode < 10; ++mode) {
        g_fills = g_kernels = 0;
        g_info[0] = -99;
        g_attr = {{ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
        g_attr_status = ACL_SUCCESS;
        g_span = 1 << 20;
        int n = 0, nrhs = 1, count = 2;
        aclsolverStatus_t status;
        switch (mode) {
        case 0:  // count>0 空问题 + Host info：空路径守卫拒绝
            g_attr = {{1, 0}};
            status = aclsolverSpotrsBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, nrhs, g_list, 1,
                                            g_blist, 1, g_info, count);
            break;
        case 1:  // count>0 空问题 + 容量不足 info：空路径守卫拒绝
            g_span = 2;
            status = aclsolverSpotrsBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, nrhs, g_list, 1,
                                            g_blist, 1, g_info, count);
            break;
        case 2:  // count==0 空问题：无回写不校验，Host info 维持放行
            count = 0;
            g_attr = {{1, 0}};
            g_span = 0;
            status = aclsolverSpotrsBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, nrhs, g_list, 1,
                                            g_blist, 1, g_info, count);
            break;
        case 3:  // count>0 空问题 + 合法设备 info：写 info[0]=0
            status = aclsolverSpotrsBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, nrhs, g_list, 1,
                                            g_blist, 1, g_info, count);
            break;
        // issue #1333：count<0 错误路径按 BatchedErrorCount 单槽校验，与 Error() 的
        // 实际回写条数严格一致。
        case 4:  // SpotrfBatched count<0 + Host info：span 拒绝，不下发设备写
            n = 4;
            count = -1;
            g_attr = {{1, 0}};
            status = aclsolverSpotrfBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, g_list, n, g_info, count);
            break;
        case 5:  // SpotrfBatched count<0 + 合法设备 info：行为与现状一致，写 info[0]=-6
            n = 4;
            count = -1;
            status = aclsolverSpotrfBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, g_list, n, g_info, count);
            break;
        case 6:  // SpotrsBatched count<0 + Host info：span 拒绝，不下发设备写
            n = 4;
            count = -1;
            g_attr = {{1, 0}};
            status = aclsolverSpotrsBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, nrhs, g_list, n,
                                            g_blist, n, g_info, count);
            break;
        case 7:  // SpotrsBatched count<0 + 合法设备 info：行为与现状一致，写 info[0]=-9
            n = 4;
            count = -1;
            status = aclsolverSpotrsBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, nrhs, g_list, n,
                                            g_blist, n, g_info, count);
            break;
        case 8:  // SpotrfBatched count==0：无回写不校验，Host info 维持放行（现状不变）
            n = 4;
            count = 0;
            g_attr = {{1, 0}};
            status = aclsolverSpotrfBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, g_list, n, g_info, count);
            break;
        default:  // SpotrsBatched count==0：无回写不校验，Host info 维持放行（现状不变）
            n = 4;
            count = 0;
            g_attr = {{1, 0}};
            status = aclsolverSpotrsBatched(&g_handle, ACLSOLVER_FILL_MODE_UPPER, n, nrhs, g_list, n,
                                            g_blist, n, g_info, count);
            break;
        }
        std::printf("RESULT %d %d %d %d %d\n", mode, int(status), g_info[0], g_fills, g_kernels);
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def batched_info_guard_binary(tmp_path_factory):
    """Compile cholesky_host.cpp onto minimal ACL stubs and collect info-guard RESULT rows."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for SpotrsBatched empty info guard")
    stubs = tmp_path_factory.mktemp("spotrs_batched_empty_info")
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(CHOLESKY_ACL_STUB)
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n')
    out = stubs / "entries"
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(out)]
    cmd += ["-Wl,--unresolved-symbols=ignore-all", "-I" + str(stubs)]
    cmd += ["-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(SOURCE), "-"]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    run = subprocess.run([out], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines()]
    assert len(rows) == 10, run.stdout + run.stderr
    return {int(row[1]): " ".join(row[2:]) for row in rows}


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (0, "3 -99 0 0"),
        (1, "3 -99 0 0"),
        (2, "0 -99 0 0"),
        (3, "0 0 1 0"),
    ],
)
def test_spotrs_batched_empty_info_guard(batched_info_guard_binary, mode, expected):
    """空问题路径：Host/越界 info 被拒，count==0 不写 info，合法设备 info 写 0。"""
    assert batched_info_guard_binary.get(mode) == expected


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (4, "3 -99 0 0"),
        (5, "3 -6 1 0"),
        (6, "3 -99 0 0"),
        (7, "3 -9 1 0"),
        (8, "0 -99 0 0"),
        (9, "0 -99 0 0"),
    ],
)
def test_batched_negative_count_info_guard(batched_info_guard_binary, mode, expected):
    """issue #1333：count<0 + Host info 拒绝且不下发设备写；设备 info 写 info[0] 与现状一致；count==0 无回写不校验。"""
    assert batched_info_guard_binary.get(mode) == expected


# ---- harness 侧批量 info 容量契约（#1150 回归守卫，纯 Host 执行）----


class HarnessTensor:
    def __init__(self, data):
        self.data = np.asarray(data)

    def __getitem__(self, item):
        return HarnessTensor(self.data[item])

    def clone(self):
        return HarnessTensor(self.data.copy())

    def cpu(self):
        return self

    def data_ptr(self):
        return id(self.data)

    def numpy(self):
        return self.data

    def to(self, *args, **kwargs):
        return self


class HarnessTorch:
    def __init__(self):
        self.full_shapes = []
        self.tensor_by_ptr = {}
        self.int32 = "int32"
        self.int64 = "int64"
        self.npu = MagicMock()

    @staticmethod
    def from_numpy(array):
        return HarnessTensor(array)

    @staticmethod
    def tensor(*args, **kwargs):
        return MagicMock()

    def full(self, shape, fill_value, **kwargs):
        self.full_shapes.append(tuple(shape))
        tensor = HarnessTensor(np.full(tuple(shape), fill_value, np.int64))
        self.tensor_by_ptr[tensor.data_ptr()] = tensor
        return tensor


def load_harness_module(monkeypatch, torch_stub, name, filename):
    """以打桩 torch 加载 harness 源文件（与 runner-init 守卫同一装载方式）。"""
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.syspath_prepend(str(HARNESS_DIR))
    spec = importlib.util.spec_from_file_location(name, HARNESS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runner_harness(monkeypatch):
    torch_stub = HarnessTorch()
    module = load_harness_module(
        monkeypatch, torch_stub, "cholesky_runner_capacity", "runner.py"
    )
    acl = MagicMock()
    lib = MagicMock()
    for name in module.SOLVER_ARGTYPES:
        getattr(lib, name).return_value = 0
    for name in ("aclrtCreateStream", "aclrtSynchronizeStream", "aclrtDestroyStream"):
        getattr(acl, name).return_value = 0
    monkeypatch.setattr(module.C, "CDLL", MagicMock(side_effect=[acl, lib]))
    monkeypatch.setattr(module.C, "byref", module.C.pointer)
    solver = module.Solver("test-library")
    return module, solver, torch_stub


def test_runner_batched_solve_allocates_full_info_for_batch(runner_harness):
    """spotrsbatched：info 按 batchSize 分配，成功求解仅回传首槽。"""
    _, solver, torch_stub = runner_harness
    count, n, nrhs = 7, 5, 3
    a32 = np.tile(np.eye(n, dtype=np.float32) * 3.0, (count, 1, 1))
    b32 = np.ones((count, n, nrhs), dtype=np.float32)
    torch_stub.full_shapes.clear()
    _, info = solver.run("spotrsbatched", a32, b32, upper=False, padding=3)
    assert torch_stub.full_shapes == [(count,)]
    assert info.shape == (1,)


def test_runner_batched_factor_returns_every_info_slot(runner_harness):
    """spotrfbatched：info 按 batchSize 分配，分解逐槽回传各矩阵状态。"""
    _, solver, torch_stub = runner_harness
    count, n = 7, 5
    a32 = np.tile(np.eye(n, dtype=np.float32) * 3.0, (count, 1, 1))
    torch_stub.full_shapes.clear()
    _, info = solver.run("spotrfbatched", a32, upper=False, padding=3)
    assert torch_stub.full_shapes == [(count,)]
    assert info.shape == (count,)


def test_runner_scalar_ops_keep_single_info_slot(runner_harness):
    """非批量接口保持单槽；参数错误回写也只覆盖首槽。"""
    _, solver, torch_stub = runner_harness
    n, nrhs = 5, 3
    a32 = np.eye(n, dtype=np.float32) * 3.0
    b32 = np.ones((n, nrhs), dtype=np.float32)
    torch_stub.full_shapes.clear()
    _, info = solver.run("spotrs", a32, b32, upper=False, padding=3)
    assert torch_stub.full_shapes == [(1,)]
    assert info.shape == (1,)


def test_runner_batched_solve_enforces_first_info_slot(runner_harness):
    """批量求解成功仅回传首槽；求解路径写尾槽（契约破坏）时经公共入口报错。"""
    _, solver, torch_stub = runner_harness
    count, n, nrhs = 3, 5, 1
    a32 = np.tile(np.eye(n, dtype=np.float32) * 3.0, (count, 1, 1))
    b32 = np.ones((count, n, nrhs), dtype=np.float32)

    def solve(tail):
        def call(*args):
            torch_stub.tensor_by_ptr[args[-2]].data[1:] = tail
            return 0

        return call

    solver.lib.aclsolverSpotrsBatched.side_effect = solve(-777)
    _, info = solver.run("spotrsbatched", a32, b32, upper=False, padding=3)
    assert info.shape == (1,)
    solver.lib.aclsolverSpotrsBatched.side_effect = solve(5)
    with pytest.raises(AssertionError, match="non-first info slots were written"):
        solver.run("spotrsbatched", a32, b32, upper=False, padding=3)


@pytest.fixture
def contracts_harness(monkeypatch):
    torch_stub = HarnessTorch()
    module = load_harness_module(
        monkeypatch, torch_stub, "cholesky_contracts_capacity", "contracts.py"
    )
    return module, torch_stub


def make_expect_solver(torch_stub, written):
    def make(info_index):
        def call(*args):
            tensor = torch_stub.tensor_by_ptr[args[info_index]]
            tensor.data[0] = written
            return 0 if written == 0 else written

        return call

    lib = MagicMock()
    lib.aclsolverSpotrfBatched.side_effect = make(-2)
    lib.aclsolverSpotrsBatched.side_effect = make(-2)
    lib.aclsolverSpotrs.side_effect = make(-1)
    solver = MagicMock()
    solver.handle = "handle-token"
    solver.lib = lib
    return solver


@pytest.mark.parametrize(
    ("fn", "arguments", "success", "negative", "slots"),
    [
        ("aclsolverSpotrfBatched", [0, 17, 11, 17, None, 7], True, None, 7),
        ("aclsolverSpotrfBatched", [0, 17, 11, 17, None, 17], True, None, 17),
        ("aclsolverSpotrsBatched", [0, 17, 1, 11, 17, 22, 17, None, 7], True, None, 7),
        (
            "aclsolverSpotrsBatched",
            [0, 17, 1, None, 17, None, 17, None, -1],
            False,
            -9,
            1,
        ),
        ("aclsolverSpotrs", [0, 17, 1, 11, 17, 22, 17, None], True, None, 1),
    ],
)
def test_expect_sizes_info_slots_by_call_shape(
    contracts_harness, fn, arguments, success, negative, slots
):
    """expect 对批量接口按 batchSize 分配（count<0 维持单槽口径），非批量单槽。"""
    module, torch_stub = contracts_harness
    torch_stub.full_shapes.clear()
    torch_stub.tensor_by_ptr.clear()
    solver = make_expect_solver(torch_stub, 0 if success else negative)
    module.expect(solver, fn, arguments, negative=negative, success=success)
    assert torch_stub.full_shapes == [(slots,)]


def test_native_benchmark_keeps_batched_info_contract():
    """native_benchmark.cpp：批量 info 按 batch 分配、哨兵预填、求解仅查首槽。"""
    text = BENCHMARK_SOURCE.read_text(encoding="utf-8")
    normalized = " ".join(text.split())
    assert "info(size_t(batched ? batch : 1) * sizeof(int));" in normalized
    assert "FillInt(info, -777);" in normalized
    assert '"non-first benchmark info slots were written"' in normalized
