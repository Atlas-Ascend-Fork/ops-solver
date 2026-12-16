# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check Host UT deadline validation before invoking Python."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("value", "expected_exit"),
    [("0", 2), ("00", 2), ("999999999999999999999999", 2), ("001", 1), ("08", 1)],
)
def test_host_ut_deadline_must_fit_a_positive_shell_integer(value, expected_exit):
    bash = shutil.which("bash") or pytest.skip("Bash is required")
    false_bin = shutil.which("false") or pytest.skip("false is required")
    run = subprocess.run(
        [bash, str(ROOT / "scripts/ci/run_host_ut.sh"), "--skip-install"],
        env=dict(os.environ, UT_TIMEOUT_SECONDS=value, PYTHON=false_bin),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == expected_exit, run.stdout + run.stderr
    if expected_exit == 2:
        assert "UT_TIMEOUT_SECONDS must be a positive integer" in run.stderr
