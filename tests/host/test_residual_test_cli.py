# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""residual_test 的 --limit/--iterations/空用例集在进入设备前拒绝（#784）。"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg.lapack import cgetrf

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "test" / "complex_solver" / "residual_test.py"
TWO_CASES = [{"case_id": "a"}, {"case_id": "b"}]
# lu_residual 是不触碰设备的纯函数：在当前进程内加载模块后直接调用（CLI 用例仍走子进程驱动）
RESIDUAL_SPEC = importlib.util.spec_from_file_location(
    "residual_test_pivot_guard", SOURCE
)
RESIDUAL = importlib.util.module_from_spec(RESIDUAL_SPEC)
RESIDUAL_SPEC.loader.exec_module(RESIDUAL)
# 子进程驱动：加载 residual_test，把 Runtime/run_case 换成不触碰设备的实现后调用 main()
DRIVER = """import importlib.util
import sys


class DummyRuntime:
    def __init__(self, library):
        pass

    def close(self):
        pass


def fake_run_case(runtime, op, case, index, iterations):
    return {"passed": True}


spec = importlib.util.spec_from_file_location("residual_test_under_test", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.Runtime = DummyRuntime
module.run_case = fake_run_case
sys.argv = sys.argv[1:]
raise SystemExit(module.main())
"""


def run_driver(tmp_path, cases, extra):
    """写出 case-file 与驱动脚本并以子进程运行，返回进程结果与输出文件路径。"""
    case_file = tmp_path / "cases.json"
    case_file.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    output = tmp_path / "result.jsonl"
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    command = [
        sys.executable,
        str(driver),
        str(SOURCE),
        "--library",
        "libops_solver.so",
        "--op",
        "cgetrf",
        "--case-file",
        str(case_file),
        "--output",
        str(output),
        *extra,
    ]
    run = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False, timeout=180
    )
    return run, output


@pytest.mark.parametrize(
    "extra",
    [["--limit", "0"], ["--limit", "-5"], ["--iterations", "-1"]],
)
def test_invalid_cli_values_are_rejected_before_device(tmp_path, extra):
    """--limit 0 / -5 与 --iterations -1 以 argparse 错误（退出码 2）结束。"""
    run, output = run_driver(tmp_path, TWO_CASES, extra)
    assert run.returncode == 2, run.stdout + run.stderr
    assert not output.exists() or output.read_text(encoding="utf-8") == ""


def test_empty_case_file_is_rejected(tmp_path):
    """case-file 的 cases 为空不得以 0 退出。"""
    run, _ = run_driver(tmp_path, [], [])
    assert run.returncode == 2, run.stdout + run.stderr


def test_positive_limit_runs_exactly_that_many_cases(tmp_path):
    """--limit 1 恰运行 1 条用例并落盘 1 行。"""
    run, output = run_driver(tmp_path, TWO_CASES, ["--limit", "1"])
    assert run.returncode == 0, run.stdout + run.stderr
    assert len(output.read_text(encoding="utf-8").splitlines()) == 1


# ---------------------------------------------------------------------------
# lu_residual 的主元校验（#551）：设备回读的主元减 1 后直接进入该函数。1 基的 0 变成下标 -1，
# 恰与「交换到末行」等价——不校验行界时，被改坏的 devInfo 主元仍可能让残差判过。
# ---------------------------------------------------------------------------
PIVOT_SHAPES = [(8, 8), (12, 5), (5, 12)]  # 方阵、高、扁


def _lu_with_pivots(rng, rows, cols):
    """复数矩阵及其 LAPACK LU 因子与 0 基主元（与设备回读后减 1 的口径一致）。"""
    matrix = (
        rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))
    ).astype(np.complex64)
    factors, pivots, info = cgetrf(matrix)
    assert info == 0
    return matrix, factors, pivots


def _first_pivot_on_last_row():
    """首列最大元在末行的 6 阶矩阵：LAPACK 的首个主元必为末行（0 基 5）。"""
    matrix, _, _ = _lu_with_pivots(np.random.default_rng(1), 6, 6)
    matrix[:, 0] = 0
    matrix[-1, 0] = 10
    factors, pivots, info = cgetrf(matrix)
    assert info == 0 and pivots[0] == 5
    return matrix, factors, pivots


@pytest.mark.parametrize("shape", PIVOT_SHAPES)
def test_lu_residual_accepts_valid_pivots(shape):
    """方阵/高/扁三种形状的合法主元得到有限的小残差（正向对照）。"""
    matrix, factors, pivots = _lu_with_pivots(np.random.default_rng(0), *shape)
    residual = RESIDUAL.lu_residual(matrix, factors, pivots)
    assert np.isfinite(residual) and residual < 1.0


@pytest.mark.parametrize("shape", PIVOT_SHAPES)
@pytest.mark.parametrize("delta", [-1, 1])
def test_lu_residual_rejects_wrong_pivot_length(shape, delta):
    """主元个数不等于 min(m, n) 时抛 ValueError，不多不少才放行。"""
    matrix, factors, pivots = _lu_with_pivots(np.random.default_rng(0), *shape)
    forged = pivots[:-1] if delta < 0 else np.append(pivots, 0)
    with pytest.raises(ValueError, match="invalid pivot length"):
        RESIDUAL.lu_residual(matrix, factors, forged)


@pytest.mark.parametrize("bad", [-1, 6])
def test_lu_residual_rejects_out_of_range_pivot(bad):
    """设备回读的 1 基 0（下标 -1）与越过末行的主元都必须被拒绝（#551 的恒真场景）。"""
    matrix, factors, pivots = _first_pivot_on_last_row()
    forged = pivots.copy()
    forged[0] = bad
    with pytest.raises(ValueError, match="invalid pivot at row 0"):
        RESIDUAL.lu_residual(matrix, factors, forged)
