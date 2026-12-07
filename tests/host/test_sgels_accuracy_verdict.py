# Copyright (c) 2026 Xztxzt
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile the entire SSgels test TU; transport and outputs are CPU fixtures."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).with_name("sgels_accuracy")


def test_qr_sweep_reports_no_usable_cases_as_failure(tmp_path):
    source = tmp_path / "sweep.cpp"
    source.write_text(
        '#include "qr_test_utils.h"\n'
        "int main(int, char** argv) {\n"
        "  int seen = 0;\n"
        "  bool loaded = ForEachCaseRow(argv[1], 3, [&](const auto&, int) { ++seen; });\n"
        '  std::printf("rows=%d\\n", seen);\n'
        "  return loaded ? 0 : 1;\n"
        "}\n",
        encoding="utf-8",
    )
    compiler = shutil.which("g++") or shutil.which("c++")
    assert compiler is not None, "Host C++17 compiler required"
    binary = tmp_path / "sweep"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(FIXTURE),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "test/utils"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = tmp_path / "cases.txt"
    manifest.write_text("# test cases\n2 2\n", encoding="utf-8")
    skipped = subprocess.run(
        [str(binary), str(manifest)], capture_output=True, text=True
    )
    assert skipped.returncode == 1 and "rows=0" in skipped.stdout, skipped.stdout

    manifest.write_text("# test cases\n2 2 2\n", encoding="utf-8")
    accepted = subprocess.run(
        [str(binary), str(manifest)], capture_output=True, text=True
    )
    assert accepted.returncode == 0 and "rows=1" in accepted.stdout, accepted.stdout


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_nonfinite_solutions_and_residuals_fail(
    optimization, tmp_path, ubsan_toolchain
):
    compiler = shutil.which("g++") or shutil.which("c++")
    assert compiler is not None, "Host C++17 compiler required"
    binary = tmp_path / "verdict"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            optimization,
            "-fno-fast-math",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-ffunction-sections",
            "-fdata-sections",
            "-I" + str(FIXTURE),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "test/sgels"),
            str(FIXTURE / "verdict_test.cpp"),
            "-Wl,--gc-sections",
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "cases=40 failures=0" in run.stdout
