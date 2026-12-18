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
from contextlib import nullcontext
from ctypes import POINTER, c_void_p, cast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg.lapack import cgetrf

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests" / "complex_solver" / "residual_test.py"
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


def run_driver(tmp_path, cases, extra, driver_source=DRIVER):
    """写出 case-file 与驱动脚本并以子进程运行，返回进程结果与输出文件路径。"""
    case_file = tmp_path / "cases.json"
    case_file.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    output = tmp_path / "result.jsonl"
    driver = tmp_path / "driver.py"
    driver.write_text(driver_source, encoding="utf-8")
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


@pytest.mark.parametrize("cases", [{"case_id": "a"}, "abc", [None], [{}, 1]])
def test_malformed_cases_preserve_report(tmp_path, cases):
    output = tmp_path / "result.jsonl"
    output.write_text("previous report", encoding="utf-8")
    run, _ = run_driver(tmp_path, cases, [])
    assert run.returncode == 2
    assert "cases array of objects" in run.stderr
    assert output.read_text(encoding="utf-8") == "previous report"


@pytest.mark.parametrize(
    "extra",
    [["--limit", "0"], ["--limit", "-5"], ["--iterations", "-1"]],
)
def test_invalid_cli_values_are_rejected_before_device(tmp_path, extra):
    """--limit 0 / -5 与 --iterations -1 以 argparse 错误（退出码 2）结束。"""
    run, output = run_driver(tmp_path, TWO_CASES, extra)
    assert run.returncode == 2, run.stdout + run.stderr
    assert not output.exists() or output.read_text(encoding="utf-8") == ""


def test_case_file_and_generated_suite_are_mutually_exclusive(tmp_path):
    run, output = run_driver(
        tmp_path, TWO_CASES, ["--boundary-regression", "--limit", "1"]
    )
    assert run.returncode == 2, run.stdout + run.stderr
    assert not output.exists()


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


# ---------------------------------------------------------------------------
# 判败与异常路径的退出码，以及 inverse_residual 的归一化。上面的用例只让 run_case 返回通过；
# main 以 failed 决定退出码、evaluate_case 把用例异常记成不通过、inverse_residual 的分母含
# 逆矩阵的 1-范数，这三处此前没有用例。回退后的现象：有判败用例的回归仍以 0 退出；抛异常的用例
# 被落盘成通过；求逆残差对逆矩阵 1-范数小于 1 的矩阵变小、放行限值随之放宽。
# ---------------------------------------------------------------------------
RELEASE_STUB = (
    "    def close(self):\n        pass\n\n    def release(self):\n        pass\n"
)
PASSING_BODY = '    return {"passed": True}\n'
# 驱动的 run_case 函数体与落盘记录里应有的 error：判败的返回值原样落盘，异常由 evaluate_case 包装
FAILING_CASES = [
    ('return {"passed": False, "error": "residual too large"}', "residual too large"),
    ('raise RuntimeError("Device info [-999]")', "Device info [-999]"),
]


@pytest.mark.parametrize("body, error", FAILING_CASES)
def test_failed_case_fails_the_cli(tmp_path, body, error):
    """run_case 判败或抛异常时 CLI 以 1 退出，并落盘带错误信息的不通过记录。"""
    # 用例抛异常的路径会先调用 runtime.release：给 DummyRuntime 补上空实现，再把 run_case 换成判败 / 抛异常
    failing_driver = DRIVER.replace(
        "    def close(self):\n        pass\n", RELEASE_STUB
    ).replace(PASSING_BODY, "    " + body + "\n")
    completed, output = run_driver(
        tmp_path, [{"case_id": "a"}], [], driver_source=failing_driver
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    records = []
    for line in output.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records.append((record.get("passed"), record.get("error")))
    assert records == [(False, error)]


def test_inverse_residual_is_normalized_by_the_inverse_norm():
    """inverse_residual 的分母含逆矩阵的 1-范数，去掉后闭式样例的残差由约 1024 变为 512。"""
    identity = np.eye(4, dtype=np.complex128)
    # A = 2I、A 的逆 = (1 + 2^-12)/2 · I：I - 逆 · A = -2^-12 · I，误差 1-范数 = 2^-12
    inverse = identity / 2 * (1 + 2.0**-12)
    # 分母 = 4 · 2 · (1 + 2^-12)/2 · 2^-24，比值 1024/(1 + 2^-12)；漏掉逆矩阵范数时为 512
    residual = RESIDUAL.inverse_residual(identity * 2, inverse)
    assert residual == pytest.approx(1024, rel=1e-3)


class GetrfMetadataRuntime:
    """Substitute host buffers and LAPACK for device allocation and execution."""

    handle = None

    def __init__(self, omission):
        self.solver = SimpleNamespace(
            **{"aclsolverCgetrf_bufferSize": self.query, "aclsolverCgetrf": self.factor}
        )
        self.omission = omission
        self.calls = 0

    @staticmethod
    def allocate(array):
        return array.copy()

    @staticmethod
    def upload(pointer, array):
        pointer[...] = array

    @staticmethod
    def download(pointer, array):
        return pointer.reshape(array.shape).copy()

    @staticmethod
    def release():
        pass

    @staticmethod
    def query(*_args):
        return 0

    def factor(self, _handle, m, _n, matrix, _lda, _workspace, pivot, info):
        self.calls += 1
        factors, pivots, status = cgetrf(matrix[0, :, :m].T)
        matrix[0, :, :m] = factors.T
        if self.omission != (self.calls, "pivot"):
            pivot[0] = pivots + 1
        if self.omission != (self.calls, "info"):
            info[0] = status
        return 0


@pytest.mark.parametrize(
    "omission, message",
    [
        (None, None),
        ((1, "info"), "Device info"),
        ((2, "info"), "info determinism failed"),
        ((1, "pivot"), "invalid pivot"),
        ((2, "pivot"), "pivot determinism failed"),
    ],
)
def test_residual_case_requires_fresh_getrf_metadata(omission, message):
    runtime = GetrfMetadataRuntime(omission)
    context = (
        pytest.raises((AssertionError, ValueError), match=message)
        if message
        else nullcontext()
    )
    with context:
        result = RESIDUAL.run_case(runtime, "cgetrf", {"n": 3, "lda": 4}, 0, 0)
        assert result["passed"]


@pytest.mark.parametrize("op", ("cgetribatched", "cmatinvbatched"))
@pytest.mark.parametrize("omit_last_slot", (False, True))
def test_batched_repeat_requires_fresh_inverse_outputs(monkeypatch, op, omit_last_slot):
    runtime = GetrfMetadataRuntime(None)

    def prepare_invocation(_runtime, _op, data):
        calls = 0
        factors, pivots = RESIDUAL.reference_lu(data.original, data.pivot)
        inverse, info = RESIDUAL.cgetri(factors, pivots)
        assert info == 0

        def invoke():
            nonlocal calls
            calls += 1
            slots = data.batch - int(omit_last_slot and calls == 2)
            data.dc[:slots, :, : data.n] = inverse.T
            data.info[:] = 0

        return invoke

    monkeypatch.setattr(RESIDUAL, "batch_invocation", prepare_invocation)
    context = (
        pytest.raises(AssertionError, match="determinism failed")
        if omit_last_slot
        else nullcontext()
    )
    with context:
        result = RESIDUAL.run_case(runtime, op, {"n": 3, "batch": 2, "ldc": 4}, 0, 0)
        assert result["passed"]


def test_output_cannot_overwrite_case_file(tmp_path):
    case_file = tmp_path / "cases.json"
    run, _ = run_driver(tmp_path, TWO_CASES, ["--output", str(case_file)])
    assert run.returncode == 2, run.stdout + run.stderr
    assert "--output must not overwrite --case-file" in run.stderr
    assert json.loads(case_file.read_text(encoding="utf-8")) == {"cases": TWO_CASES}


@pytest.mark.parametrize(
    "failed_at, expected_freed",
    [(1, []), (2, [1])],
)
def test_timing_releases_created_events_on_setup_failure(failed_at, expected_freed):
    allocated = []
    destroyed = []

    def create_event(pointer, _flags):
        handle = len(allocated) + 1
        if handle == failed_at:
            return 42
        cast(pointer, POINTER(c_void_p))[0] = handle
        allocated.append(handle)
        return 0

    def unexpected_invocation():
        pytest.fail("The operator should not run after setup fails")

    runtime = object.__new__(RESIDUAL.Runtime)
    runtime.acl = SimpleNamespace(
        aclrtCreateEventWithFlag=create_event,
        aclrtDestroyEvent=lambda event: destroyed.append(event.value),
    )
    with pytest.raises(RuntimeError, match="event: status=42"):
        runtime.time_interval(unexpected_invocation, unexpected_invocation, 1)
    assert allocated == destroyed == expected_freed


def test_release_frees_all_allocations_when_sync_or_free_fails():
    calls = []

    def fake_free(pointer):
        calls.append(("free", pointer.value))
        return 7 if pointer.value == 20 else 0

    runtime = object.__new__(RESIDUAL.Runtime)
    runtime.acl = SimpleNamespace(
        aclrtSynchronizeStream=lambda _s: (calls.append(("sync",)), 5)[1],
        aclrtFree=fake_free,
    )
    runtime.stream = c_void_p(1)
    runtime.allocations = [c_void_p(10), c_void_p(20)]

    with pytest.raises(RuntimeError, match="synchronize: status=5"):
        runtime.release()
    assert calls == [("sync",), ("free", 20), ("free", 10)]
    assert runtime.allocations == []


def test_close_completes_teardown_when_release_fails():
    calls = []
    runtime = object.__new__(RESIDUAL.Runtime)
    runtime.acl = SimpleNamespace(
        aclrtSynchronizeStream=lambda _s: (calls.append("sync"), 5)[1],
        aclrtFree=lambda p: (calls.append(f"free:{p.value}"), 0)[1],
        aclrtDestroyStream=lambda _s: (calls.append("destroy_stream"), 0)[1],
        aclrtResetDevice=lambda _d: (calls.append("reset_device"), 0)[1],
        aclFinalize=lambda: (calls.append("finalize"), 0)[1],
    )
    runtime.solver = SimpleNamespace(
        aclsolverDestroy=lambda _h: (calls.append("destroy_handle"), 0)[1],
    )
    runtime.stream = c_void_p(1)
    runtime.handle = c_void_p(2)
    runtime.allocations = [c_void_p(10), c_void_p(20)]

    with pytest.raises(RuntimeError, match="synchronize: status=5"):
        runtime.close()
    assert calls == [
        "sync",
        "free:20",
        "free:10",
        "destroy_handle",
        "destroy_stream",
        "reset_device",
        "finalize",
    ]
    assert runtime.allocations == []
    assert runtime.handle is None
    assert runtime.stream is None
