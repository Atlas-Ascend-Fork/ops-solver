# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the real QR test programs with CPU transport and optional stream failures."""

import shutil
from pathlib import Path

import pytest

from common.acl_transport import ACL_STUB

ROOT = Path(__file__).resolve().parents[2]


def run_qr_program(tmp_path, compile_and_run, operator, source):
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++17 compiler required")
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(ACL_STUB)
    driver = tmp_path / "driver.cpp"
    driver.write_text(source, encoding="utf-8")
    return compile_and_run(
        tmp_path / "program",
        compiler,
        "-std=c++17",
        "-O0",
        "-fno-fast-math",
        "-ffunction-sections",
        "-fdata-sections",
        "-I" + str(tmp_path),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT / "tests" / operator),
        "-I" + str(ROOT / "tests/common"),
        str(driver),
        "-Wl,--gc-sections",
    )
