# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise Compile_A5 without a CANN installation or an NPU."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CI = Path(__file__).resolve().parents[1]


@pytest.fixture
def compile_pr(tmp_path):
    scripts = tmp_path / "scripts/ci"
    scripts.mkdir(parents=True)
    for name in ("run_smoke.sh", "select_ops.py"):
        shutil.copy2(CI / name, scripts)
    for op in ("syevj", "sgetrf", "untouched"):
        directory = tmp_path / "tests" / op
        directory.mkdir(parents=True)
        (directory / "CMakeLists.txt").touch()
    (tmp_path / "build.sh").write_text(
        'echo "$@" >> builds.txt\nif [[ "$2" == "--ops=$FAIL_OPS" ]]; then exit 17; fi\n',
        encoding="utf-8",
    )

    def run(paths, fail_ops=""):
        filelist = tmp_path / "pr_filelist.txt"
        filelist.write_text(paths, encoding="utf-8-sig")
        result = subprocess.run(
            [scripts / "run_smoke.sh", "--compile-only", filelist.name],
            cwd=tmp_path,
            env=dict(
                os.environ,
                PYTHON=sys.executable,
                SOC_VERSION="ascend950",
                FAIL_OPS=fail_ops,
            ),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        log = tmp_path / "builds.txt"
        builds = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return result, builds

    return run


def test_build_once_even_with_shared_files(compile_pr):
    result, builds = compile_pr(
        "./src/syevj/arch35/kernel.cpp\r\ntests/syevj/CMakeLists.txt\n"
        "include/cann_ops_solver.h\nsrc/CMakeLists.txt\nsrc/utils/common.h\n"
        "tests/common/framework/framework.cmake\nscripts/ci/run_smoke.sh\n"
    )
    assert result.returncode == 0, result.stderr
    assert builds == ["--soc=ascend950 --ops=syevj"]


def test_compile_each_then_together(compile_pr):
    result, builds = compile_pr("src/syevj/kernel.cpp\ntests/sgetrf/st/cases.json\n")
    assert result.returncode == 0, result.stderr
    assert builds == [
        "--soc=ascend950 --ops=sgetrf",
        "--soc=ascend950 --ops=syevj",
        "--soc=ascend950 --ops=sgetrf,syevj",
    ]


@pytest.mark.parametrize("failed", ["sgetrf", "sgetrf,syevj"])
def test_compile_failure_blocks_pr(compile_pr, failed):
    result, builds = compile_pr("src/syevj/kernel.cpp\nsrc/sgetrf/host.cpp\n", failed)
    assert result.returncode == 17
    assert builds[-1] == f"--soc=ascend950 --ops={failed}"


@pytest.mark.parametrize(
    "paths, expected",
    [
        ("README.md\nsrc/syevj/README.md\n", 0),
        ("CMakeLists.txt\ntests/common/framework/framework.cmake\n", 0),
        ("src/unregistered/host.cpp\ninclude/cann_ops_solver.h\n", 1),
        ("\n", 2),
    ],
)
def test_no_unfiltered_build(compile_pr, paths, expected):
    result, builds = compile_pr(paths)
    assert result.returncode == expected, result.stderr
    assert builds == []


@pytest.mark.parametrize("shared", ["include/cann_ops_solver.h", "CMakeLists.txt"])
def test_presmoke_still_selects_all_for_shared_changes(tmp_path, shared):
    filelist = tmp_path / "pr_filelist.txt"
    filelist.write_text(f"src/syevj/kernel.cpp\n{shared}\n", encoding="utf-8")
    output = subprocess.check_output(
        [sys.executable, CI / "select_ops.py", filelist],
        text=True,
        timeout=20,
    )
    assert "reason=all" in output.splitlines()
