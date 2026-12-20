# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CLI behavior of the sgetrf data generation and verification scripts."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(script, *args, cwd=None):
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_gen_data_help_and_validation(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    script = data_dir / "gen_data.py"
    shutil.copy2(ROOT / "tests/sgetrf/data/gen_data.py", script)

    help_run = _run(script, "--help")
    assert help_run.returncode == 0
    assert "usage:" in help_run.stdout

    bad_run = _run(script, "abc")
    assert bad_run.returncode != 0
    assert "Traceback" not in bad_run.stderr
    assert "argument m" in bad_run.stderr

    nonpositive_run = _run(script, "0", "1")
    assert nonpositive_run.returncode != 0
    assert "Traceback" not in nonpositive_run.stderr
    assert "positive integer" in nonpositive_run.stderr

    default_run = _run(script)
    assert default_run.returncode == 0, default_run.stderr
    output = data_dir / "input" / "A_gm.bin"
    assert output.is_file()
    assert output.stat().st_size == 32 * 32 * 4


def test_verify_result_help(tmp_path):
    verify = ROOT / "tests/sgetrf/data/verify_result.py"
    result = _run(verify, "--help", cwd=tmp_path)
    assert result.returncode == 0
    assert "usage:" in result.stdout


def test_verify_result_default_dimensions():
    verify = ROOT / "tests/sgetrf/data/verify_result.py"
    spec = importlib.util.spec_from_file_location("sgetrf_verify_result", verify)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_args([]) == (32, 32)
