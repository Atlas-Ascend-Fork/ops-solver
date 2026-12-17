# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host CLI dispatch tests for tests/xlarft/xlarft_test.cpp main."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests/xlarft/xlarft_test.cpp"

STUBS = r"""
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
using aclrtStream = void *;
using aclsolverHandle_t = void *;
bool InitAcl(aclrtStream *, aclsolverHandle_t *) {
    std::puts("init");
    return true;
}
bool RunPerfMode(aclsolverHandle_t, aclrtStream) {
    std::puts("perf");
    return true;
}
bool RunBadParams(aclsolverHandle_t, aclrtStream) {
    std::puts("basic");
    return true;
}
bool RunEmpty(aclsolverHandle_t, int64_t, int64_t) { return true; }
void RunShapeSweep(aclsolverHandle_t, aclrtStream, int *, int *) {}
void TeardownAcl(aclsolverHandle_t, aclrtStream) {}
void Tally(bool ok, int *p, int *t) {
    if (ok) ++(*p);
    ++(*t);
}
"""


def test_xlarft_cli_rejects_invalid_mode_and_arity(tmp_path):
    """Ensure xlarft_test rejects unknown modes or extra args before InitAcl."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for xlarft CLI mode tests")
    text = SOURCE.read_text(encoding="utf-8")
    start = text.index("int main(int argc, char **argv)")
    cpp = tmp_path / "xlarft_cli.cpp"
    exe = tmp_path / "xlarft_cli"
    cpp.write_text(STUBS + text[start:], encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", str(cpp), "-o", str(exe)], check=True)

    for args in (["unknown"], ["perf", "extra"], ["--help"], ["sweep", "c.txt"]):
        run = subprocess.run([str(exe), *args], capture_output=True, text=True)
        assert run.returncode == 2, (args, run.stdout, run.stderr)
        assert "Usage:" in run.stderr
        assert not run.stdout

    ok_basic = subprocess.run([str(exe)], capture_output=True, text=True)
    assert ok_basic.returncode == 0
    lines = ok_basic.stdout.splitlines()
    assert lines[0] == "init" and "basic" in lines

    ok_perf = subprocess.run([str(exe), "perf"], capture_output=True, text=True)
    assert ok_perf.returncode == 0
    assert ok_perf.stdout.splitlines() == ["init", "perf"]
