# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host CLI dispatch tests for tests/sormqr/sormqr_test.cpp main."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests/sormqr/sormqr_test.cpp"

STUBS = r"""
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>
using aclrtStream = void *;
using aclsolverHandle_t = void *;
enum aclsolverSideMode_t { ACLSOLVER_SIDE_LEFT = 0, ACLSOLVER_SIDE_RIGHT = 1 };
int RunFileCase(int, char **) { std::puts("files"); return 0; }
int RunChainMode(int, char **) { std::puts("chain"); return 0; }
int RunFloorMode() { std::puts("floor"); return 0; }
int RunSweepMode(int, char **) { std::puts("sweep"); return 0; }
bool InitAcl(aclrtStream *, aclsolverHandle_t *) {
    std::puts("basic");
    return true;
}
bool RunBadParams(aclsolverHandle_t, aclrtStream) { return true; }
bool RunEmpty(aclsolverHandle_t, int, int, int) { return true; }
bool RunTransCEqualsT(
    aclsolverHandle_t, aclrtStream, aclsolverSideMode_t, int, int, int) {
    return true;
}
void RunShapeMatrix(aclsolverHandle_t, aclrtStream, int *, int *) {}
void TeardownAcl(aclsolverHandle_t, aclrtStream) {}
void Tally(bool ok, int *p, int *t) {
    if (ok) ++(*p);
    ++(*t);
}
"""


def test_sormqr_cli_rejects_invalid_mode_and_arity(tmp_path):
    """Ensure sormqr_test checks mode names and arity before InitAcl."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for sormqr CLI mode tests")
    text = SOURCE.read_text(encoding="utf-8")
    start = text.index("int main(int argc, char **argv)")
    cpp = tmp_path / "sormqr_cli.cpp"
    exe = tmp_path / "sormqr_cli"
    cpp.write_text(STUBS + text[start:], encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", str(cpp), "-o", str(exe)], check=True)

    bad = (
        ["sweep"], ["perfsweep"], ["perfsweep", "a", "extra"],
        ["sweep", "a", "1", "2", "extra"], ["floor", "extra"],
        ["chain", "1", "2", "extra"], ["unknown"],
    )
    for args in bad:
        run = subprocess.run([str(exe), *args], capture_output=True, text=True)
        assert run.returncode == 2, (args, run.stdout, run.stderr)
        assert "Usage:" in run.stderr
        assert not run.stdout

    good = (
        ([], "basic"), (["--files", "x"], "files"), (["chain"], "chain"),
        (["chain", "64", "64"], "chain"), (["floor"], "floor"),
        (["sweep", "c.txt"], "sweep"), (["sweep", "c.txt", "32", "8"], "sweep"),
        (["perfsweep", "c.txt"], "sweep"),
    )
    for args, tag in good:
        run = subprocess.run([str(exe), *args], capture_output=True, text=True)
        assert run.returncode == 0, (args, run.stdout, run.stderr)
        assert run.stdout.splitlines()[0] == tag
