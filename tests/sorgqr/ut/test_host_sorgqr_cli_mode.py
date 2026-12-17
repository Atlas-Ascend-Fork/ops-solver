# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests for sorgqr_test CLI mode and argument arity guards."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC_PATH = ROOT / "tests" / "sorgqr" / "sorgqr_test.cpp"

_STUB_HEADER = r"""#include <cstdio>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

using aclrtStream = void *;
using aclsolverHandle_t = void *;

int RunFileCase(int argc, char **argv)
{
    printf("DISPATCH:files:%d\n", argc);
    (void)argv;
    return 11;
}

int RunSweepMode(const std::string &mode, int argc, char **argv)
{
    printf("DISPATCH:%s:%d\n", mode.c_str(), argc);
    (void)argv;
    return 12;
}

bool InitAcl(aclrtStream *, aclsolverHandle_t *)
{
    printf("DISPATCH:default_acl\n");
    return true;
}

bool RunBadParams(aclsolverHandle_t, aclrtStream) { return true; }
bool RunEmpty(aclsolverHandle_t, int, int, int) { return true; }
bool RunKZero(aclsolverHandle_t, aclrtStream, int, int) { return true; }
void RunShapeCases(aclsolverHandle_t, aclrtStream, int *, int *) {}
void TeardownAcl(aclsolverHandle_t, aclrtStream) {}
void Tally(bool ok, int *pass, int *total)
{
    *total += 1;
    if (ok) {
        *pass += 1;
    }
}
"""


def _extract_main() -> str:
    """Extract main from sorgqr_test.cpp verbatim."""
    text = SRC_PATH.read_text(encoding="utf-8")
    anchor = "int main(int argc, char **argv)"
    start = text.index(anchor)
    brace_start = text.index("{", start)
    depth = 0
    for idx in range(brace_start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    raise AssertionError("Unmatched braces in sorgqr_test.cpp main")


@pytest.fixture(scope="module")
def sorgqr_cli_bin(tmp_path_factory):
    """Compile extracted sorgqr_test main with lightweight stubs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ not available")
    out_dir = tmp_path_factory.mktemp("sorgqr_cli")
    cpp_path = out_dir / "sorgqr_cli_driver.cpp"
    bin_path = out_dir / "sorgqr_cli_driver"
    source = _STUB_HEADER + "\n" + _extract_main() + "\n"
    cpp_path.write_text(source, encoding="utf-8")
    res = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            str(cpp_path),
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    return bin_path


@pytest.mark.parametrize(
    "args",
    [
        ["unknown"],
        ["--help"],
        ["perf"],
        [""],
        ["sweep", "cases.txt", "16", "0", "extra"],
        ["perfsweep", "cases.txt", "0", "extra"],
    ],
)
def test_invalid_cli_modes_and_over_arity_rejected(sorgqr_cli_bin, args):
    """Unknown modes and extra positional arguments must exit 2 before ACL."""
    res = subprocess.run(
        [str(sorgqr_cli_bin), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "Usage:" in res.stderr
    assert res.stdout == ""


@pytest.mark.parametrize(
    ("args", "expected_rc", "marker"),
    [
        ([], 0, "DISPATCH:default_acl"),
        (["--files", "a.bin"], 11, "DISPATCH:files:3"),
        (["sweep"], 12, "DISPATCH:sweep:2"),
        (["sweep", "cases.txt", "16", "0"], 12, "DISPATCH:sweep:5"),
        (["perfsweep"], 12, "DISPATCH:perfsweep:2"),
        (["perfsweep", "cases.txt", "0"], 12, "DISPATCH:perfsweep:4"),
    ],
)
def test_valid_cli_modes_dispatch_as_expected(
    sorgqr_cli_bin, args, expected_rc, marker
):
    """Supported modes and valid positional counts keep original dispatch."""
    res = subprocess.run(
        [str(sorgqr_cli_bin), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == expected_rc
    assert marker in res.stdout
    assert res.stderr == ""
