# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared fixtures for Host-side tests."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def toolkit_roots():
    """Return candidate CANN toolkit roots, most explicit first."""
    roots = []
    for variable in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        value = os.environ.get(variable)
        if value:
            roots.append(Path(value))
    roots.extend(
        [
            Path("/usr/local/Ascend/ascend-toolkit/latest"),
            Path.home() / "Ascend/ascend-toolkit/latest",
        ]
    )
    for parent in (Path("/usr/local/Ascend"), Path.home() / "Ascend"):
        roots.extend(sorted(parent.glob("cann-*")))
    return roots


# 共享 test/utils 路径（issue #647）：消除各测试文件重复的 sys.path.insert
# —— 需要消费 test/utils 的测试文件直接 import 即可，无需自行注入。
_utils_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "test", "utils")
if _utils_dir not in sys.path:
    sys.path.insert(0, _utils_dir)


@pytest.fixture
def ubsan_toolchain(tmp_path_factory):
    """Skip unless the Host compiler can link a program with -fsanitize=undefined."""
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("Host C++ compiler required")
    probe = tmp_path_factory.mktemp("ubsan") / "probe.cpp"
    probe.write_text("int main() { return 0; }\n", encoding="utf-8")
    binary = probe.with_suffix(".bin")
    build = subprocess.run(
        [compiler, "-fsanitize=undefined", str(probe), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    if build.returncode != 0:
        # 缺少 UBSan 运行库（如链接报 cannot find -lubsan）属环境缺失，按 hook 约定以 skip 结束
        pytest.skip("Host toolchain cannot link -fsanitize=undefined: " + build.stderr.strip()[-200:])
    return compiler
