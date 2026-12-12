# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Real NPU calls with test-only runtime failure injection and cache reuse checks."""

import argparse
import ctypes as C
import json
import logging
import sys
from pathlib import Path
import numpy as np
import pytest

# 本文件由 CTest cholesky_runtime_failures（见 tests/cholesky/CMakeLists.txt）在 NPU
# 设备环境运行；顶层 import torch
# 在无 NPU 环境（标准开发容器/CI 纯 Host 阶段）会令 pytest 对整个 tests/ 的
# 收集中断（Interrupted: 1 error during collection，其余测试全不执行）。
# torch 的 device 后端自动加载机制（TORCH_DEVICE_BACKEND_AUTOLOAD）在缺
# libhccl 的环境抛 RuntimeError 而非 ImportError，故显式放宽捕获（issue #469）。
# runner 自身 import torch，故其符号（Solver/require）在使用处局部导入，
# 避免模块级 import 顺序与 torch 守卫的循环约束（G.FMT.05）。
try:
    torch = pytest.importorskip(
        "torch", reason="runtime fault tests require a torch_npu device environment"
    )
except RuntimeError:
    pytest.skip(
        "torch device backend autoload failed; "
        "runtime fault tests require a torch_npu device environment",
        allow_module_level=True,
    )


def buffers(n):
    # 因子取 2I：Spotrs 按 L·Lᵀ·x = b 求解，解为 0.25（= 1/4），与右端的 1 不同，
    # 求解未执行（右端原样）与求解正确可区分
    return (
        2 * torch.eye(n, dtype=torch.float32, device="npu"),
        torch.ones(n * 2, dtype=torch.float32, device="npu"),
    )


def solve(solver, n, a, b, info):
    return solver.lib.aclsolverSpotrs(
        solver.handle, 0, n, 2, a.data_ptr(), n, b.data_ptr(), n, info.data_ptr()
    )


def check_growth(library, hooks, kind):
    from runner import Solver, require

    solver = Solver(library)
    try:
        small_a, small_b = buffers(129)
        large_a, large_b = buffers(257)
        info = torch.empty(1, dtype=torch.int32, device="npu")
        torch.npu.synchronize()

        solver.check(solve(solver, 129, small_a, small_b, info))
        solver.sync()
        hooks.choleskyTestArm(kind)
        require(
            solve(solver, 257, large_a, large_b, info) == 2,
            "growth failure did not report ALLOC_FAILED",
        )
        solver.sync()
        require(
            hooks.choleskyTestMallocCount() == 1,
            "unexpected allocation count on failed growth",
        )
        # Spotrs 原地覆盖 RHS：首次求解后 small_b 已是 0.25，复用前复位为全 1，
        # 否则第二次求解的输入不再是 b=1（解变为 0.0625），判定方向反转。
        # fill_ 在 torch 当前流上执行，而求解内核下发到 handle 绑定的另一条流：
        # 复位后必须同步，否则内核可能先于复位读到旧右端，或被迟到的复位覆盖
        small_b.fill_(1.0)
        torch.npu.synchronize()
        solver.check(solve(solver, 129, small_a, small_b, info))
        solver.sync()
        require(
            hooks.choleskyTestMallocCount() == 1,
            "failed growth destroyed reusable old cache",
        )
        require(
            np.allclose(small_b.cpu().numpy(), 0.25),
            "cache reuse corrupted the solve",
        )
    finally:
        hooks.choleskyTestArm(0)
        solver.close()


def check_launch(library, hooks, pooled):
    from runner import Solver, require

    solver = Solver(library)
    try:
        n = 129 if pooled else 8
        a, b = buffers(n)
        info = torch.empty(1, dtype=torch.int32, device="npu")
        torch.npu.synchronize()
        hooks.choleskyTestArm(3)
        if pooled:
            status = solve(solver, n, a, b, info)
        else:
            status = solver.lib.aclsolverSpotrf(
                solver.handle, 0, n, a.data_ptr(), n, None, 0, info.data_ptr()
            )
        require(status == 5, "thread-level launch error was reported as SUCCESS")
        solver.sync()
    finally:
        hooks.choleskyTestArm(0)
        solver.close()


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hooks = C.CDLL(None)
    hooks.choleskyTestArm.argtypes = [C.c_int]
    hooks.choleskyTestMallocCount.restype = C.c_uint64
    rows = []
    cases = [
        ("cache/malloc-failure", lambda: check_growth(args.library, hooks, 1)),
        ("cache/event-failure", lambda: check_growth(args.library, hooks, 2)),
        ("launch/pooled", lambda: check_launch(args.library, hooks, True)),
        ("launch/no-pool", lambda: check_launch(args.library, hooks, False)),
    ]
    for name, body in cases:
        try:
            body()
            rows.append({"test": name, "pass": True})
        except Exception as exc:
            rows.append({"test": name, "pass": False, "error": str(exc)})
    args.output.write_text(json.dumps(rows, indent=2))
    logging.info(json.dumps(rows))
    raise SystemExit(0 if all(row["pass"] for row in rows) else 1)


if __name__ == "__main__":
    main()
