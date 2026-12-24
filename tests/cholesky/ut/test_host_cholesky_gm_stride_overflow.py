# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: Cholesky GM row-gap guard falls back beyond the 16-bit stride limit."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

ACL_STUB = """#pragma once
#include <stddef.h>
"""

DRIVER = r"""#include <cassert>
#include <cstdio>

// cholesky_config.h arrives via -include; the guard is constexpr, so the boundary
// matrix below is verified at compile time (issue #1744).
static_assert(!Cholesky::GmRowStrideOverflows(0, 1), "single-row copies never traverse a gap");
static_assert(!Cholesky::GmRowStrideOverflows(65528, 2), "largest representable gap keeps the blocked copy");
static_assert(Cholesky::GmRowStrideOverflows(65536, 2), "first wrapping gap must fall back to per-row copies");
static_assert(!Cholesky::GmRowStrideOverflows(131064, 1), "gap width is irrelevant for single-row copies");
static_assert(Cholesky::GmRowStrideOverflows((16384 - 100) * 8, 100), "n=100 lda=16384 gap wraps the 16-bit stride");
static_assert(!Cholesky::GmRowStrideOverflows((8291 - 100) * 8, 100), "8191-byte gap stays within the limit");

int runtimeGaps[] = {(16384 - 100) * 8, (8291 - 100) * 8, (16384 - 8192) * 8, (16384 - 8193) * 8, 0};

int main() {
    assert(Cholesky::GmRowStrideOverflows(runtimeGaps[0], 100));
    assert(!Cholesky::GmRowStrideOverflows(runtimeGaps[1], 100));
    assert(Cholesky::GmRowStrideOverflows(runtimeGaps[2], 8192));
    assert(!Cholesky::GmRowStrideOverflows(runtimeGaps[3], 8193));
    assert(!Cholesky::GmRowStrideOverflows(runtimeGaps[4], 4096));
    assert(!Cholesky::GmRowStrideOverflows(65528, 4096));
    assert(Cholesky::GmRowStrideOverflows(65536, 4096));
    std::puts("gm stride overflow guard verified");
    return 0;
}
"""


def test_cholesky_gm_stride_overflow(tmp_path):
    """Verify the GM row-gap overflow guard at the 0xffff boundary (issue #1744)."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for Cholesky GM stride overflow test")
    stubs = tmp_path / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    inc = '#include "acl/acl.h"\n'
    (stubs / "acl" / "acl_rt.h").write_text(inc, encoding="utf-8")
    out = stubs / "gm_stride_bin"
    config_header = ROOT / "src" / "utils" / "cholesky" / "cholesky_config.h"
    cmd = [
        compiler,
        "-std=c++17",
        "-x",
        "c++",
        "-o",
        str(out),
        "-I" + str(stubs),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
        "-include",
        str(config_header),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    subprocess.run([str(out)], check=True)
