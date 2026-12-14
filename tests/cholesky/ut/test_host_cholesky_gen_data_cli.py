# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 回归：Cholesky 族遗留 gen_data.py 的 CLI 解析与安全清理守卫（#959）。

已迁入声明式冒烟框架的算子（cpotrf/cpotri/cpotrs/cpotrf_batched/spotrf）不再保留
data/gen_data.py，其 CLI 由 tests/common/solver_smoke/runner.py 承担，契约见
tests/common/test_host_solver_smoke.py。
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
# cpotrf_950 / cpotrs_batched 已迁入声明式框架（tests/<op>/st/cases.json），其 data/ 薄封装
# 与 CLI 契约已删除；本回归守护剩余仍保留 data/gen_data.py 的 Cholesky 族目录。
OPS = ("cholesky",)


def _stage_cholesky_sample(tmp_path: Path) -> Path:
    sample_dir = tmp_path / "tests" / "cholesky" / "data"
    sample_dir.mkdir(parents=True)
    script = sample_dir / "gen_data.py"
    shutil.copyfile(ROOT / "tests/cholesky/data/gen_data.py", script)
    return script


def _stage_complex_cholesky(tmp_path: Path, op: str) -> Path:
    utils_dir = tmp_path / "tests" / "utils"
    cholesky_utils = utils_dir / "cholesky"
    cholesky_utils.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "tests/utils/verify_utils.py", utils_dir / "verify_utils.py")
    shutil.copyfile(
        ROOT / "tests/utils/cholesky/fixtures.py", cholesky_utils / "fixtures.py"
    )
    data_dir = tmp_path / "tests" / op / "data"
    data_dir.mkdir(parents=True)
    script = data_dir / "gen_data.py"
    shutil.copyfile(ROOT / "tests" / op / "data" / "gen_data.py", script)
    return script


def test_cholesky_help_and_invalid_args_have_zero_side_effects(tmp_path):
    script = _stage_cholesky_sample(tmp_path)
    output_dir = script.parent / "output"
    output_dir.mkdir()
    keep = output_dir / "keep-me.bin"
    keep.write_text("user-kept-npu-output", encoding="utf-8")

    help_run = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_run.returncode == 0
    assert "usage:" in help_run.stdout.lower()
    assert keep.read_text(encoding="utf-8") == "user-kept-npu-output"
    assert not (script.parent / "input").exists()

    bad_run = subprocess.run(
        [sys.executable, str(script), "--n", "4"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_run.returncode == 2
    assert keep.read_text(encoding="utf-8") == "user-kept-npu-output"
    assert not (script.parent / "input").exists()


def test_cholesky_refuses_to_delete_unexpected_output_without_flag(tmp_path):
    script = _stage_cholesky_sample(tmp_path)
    output_dir = script.parent / "output"
    output_dir.mkdir()
    keep = output_dir / "keep-me.bin"
    keep.write_text("user-kept-npu-output", encoding="utf-8")

    refused = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0
    assert "clean-output" in refused.stderr
    assert "Overwriting existing input data" not in refused.stdout
    assert keep.read_text(encoding="utf-8") == "user-kept-npu-output"

    forced = subprocess.run(
        [sys.executable, str(script), "--clean-output"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert forced.returncode == 0, forced.stdout + forced.stderr
    assert not keep.exists()
    assert (script.parent / "input" / "a.bin").exists()

    known = output_dir / "lower-factor.bin"
    known.write_bytes(b"stale")
    rerun = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert not known.exists()
    assert "Overwriting existing input data" in rerun.stdout


@pytest.mark.parametrize("op", OPS)
def test_complex_cholesky_gen_data_help_and_unknown_args(tmp_path, op):
    pytest.importorskip("scipy")
    script = _stage_complex_cholesky(tmp_path, op)

    help_run = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_run.returncode == 0, help_run.stderr
    assert "usage:" in help_run.stdout.lower()
    assert not (script.parent / "input").exists()
    assert not (script.parent / "golden").exists()

    bad_run = subprocess.run(
        [sys.executable, str(script), "--unknown-flag"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_run.returncode == 2
    assert not (script.parent / "input").exists()
    assert not (script.parent / "golden").exists()
