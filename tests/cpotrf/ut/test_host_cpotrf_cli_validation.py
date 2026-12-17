# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests for cpotrf_test CLI argument count and range validation."""

import subprocess

import pytest

from common.cli_test_program import CASES, build_program


@pytest.fixture(scope="module")
def cpotrf_cli(tmp_path_factory):
    """Build cpotrf_test stub once per module for all CLI validation cases."""
    build_dir = tmp_path_factory.mktemp("cpotrf_cli")
    return build_program(build_dir, "cpotrf")


@pytest.mark.parametrize(
    ("arguments", "expected_msg"),
    [
        (["-1", "4"], "deviceId >= 0"),
        (["perf", "-1", "4"], "deviceId >= 0"),
        (["0", "4", "extra"], "valid integer arguments"),
        (["perf", "0", "4", "extra"], "valid integer arguments"),
        (["0", "0"], "N > 0"),
        (["bad", "4"], "valid integer arguments"),
    ],
)
def test_cpotrf_cli_rejects_invalid_and_extra_args(
    cpotrf_cli, tmp_path, arguments, expected_msg
):
    """Negative deviceId, extra arguments, and bad N must fail before ACL."""
    binary, _ = cpotrf_cli
    run = subprocess.run(
        [str(binary), *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    output = run.stdout + run.stderr
    assert run.returncode != 0, output
    assert expected_msg in output, output
    assert "A_gm.bin" not in output, output


def test_cpotrf_cli_accepts_valid_args_with_input(cpotrf_cli, tmp_path):
    """Valid deviceId and N complete stubbed execution and emit outputs."""
    binary, arguments = cpotrf_cli
    _, _, relative, size, _ = CASES["cpotrf"]
    data = tmp_path / relative
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_bytes(bytes(size))
    out_dir = tmp_path / "tests" / "cpotrf" / "assets" / "data" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    run = subprocess.run(
        [str(binary), *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    output = run.stdout + run.stderr
    assert run.returncode == 0, output
    assert (out_dir / "U_gm.bin").is_file()
    assert (out_dir / "L_gm.bin").is_file()
