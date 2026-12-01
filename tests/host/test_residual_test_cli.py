# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""residual_test 的 --limit/--iterations/空用例集在进入设备前拒绝（#784）。"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "test" / "complex_solver" / "residual_test.py"
TWO_CASES = [{"case_id": "a"}, {"case_id": "b"}]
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
