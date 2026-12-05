# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：test/CMakeLists.txt 对 build.sh 专有环境变量的回退守卫。"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# 探针工程只执行仓库的 test/CMakeLists.txt：TEST_NAMES 置空使 add_subdirectory 循环不展开，
# 随后把两个环境变量回显到 stdout
PROBE = """cmake_minimum_required(VERSION 3.16)
project(probe NONE)
set(BUILD_TEST ON)
set(TEST_NAMES "")
set(ASCEND_CANN_PACKAGE_PATH "{cann}")
add_subdirectory("{test_dir}" probe)
execute_process(
    COMMAND
        "${{CMAKE_COMMAND}}" -E echo "LINUX_INCLUDE_PATH=$ENV{{LINUX_INCLUDE_PATH}}"
)
execute_process(
    COMMAND
        "${{CMAKE_COMMAND}}" -E echo "EAGER_LIBRARY_PATH=$ENV{{EAGER_LIBRARY_PATH}}"
)
"""


def cmake_binary():
    """Return a cmake executable, skipping when none is installed."""
    try:
        from cmake import CMAKE_BIN_DIR

        candidate = Path(CMAKE_BIN_DIR) / "cmake"
        if candidate.is_file():
            return str(candidate)
    except ImportError:
        pass
    found = shutil.which("cmake")
    if found is None:
        pytest.skip("cmake not found; install requirements.txt or add it to PATH")
    return found


def configure_probe(tmp_path, cann, exported):
    """Configure the probe project and return its combined output."""
    # 路径统一用正斜杠：Windows 的反斜杠放进 CMake 字符串会被当成转义字符
    (tmp_path / "CMakeLists.txt").write_text(
        PROBE.format(cann=cann, test_dir=(ROOT / "test").as_posix()), encoding="utf-8"
    )
    # 继承当前环境但剔除 build.sh 专有的两个变量，再按用例需要显式注入
    env = {}
    for key, value in os.environ.items():
        if key not in ("LINUX_INCLUDE_PATH", "EAGER_LIBRARY_PATH"):
            env[key] = value
    env.update(exported)
    return subprocess.run(
        [cmake_binary(), "-S", str(tmp_path), "-B", str(tmp_path / "build")],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_direct_cmake_falls_back_to_cann_package_paths(tmp_path):
    run = configure_probe(tmp_path, "/fake/cann", {})
    assert run.returncode == 0, run.stdout + run.stderr
    assert "LINUX_INCLUDE_PATH=/fake/cann/include" in run.stdout, run.stdout
    assert "EAGER_LIBRARY_PATH=/fake/cann/lib64" in run.stdout, run.stdout


def test_build_sh_exports_take_precedence(tmp_path):
    exported = {
        "LINUX_INCLUDE_PATH": "/from/build.sh/include",
        "EAGER_LIBRARY_PATH": "/from/build.sh/lib64",
    }
    run = configure_probe(tmp_path, "/fake/cann", exported)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "LINUX_INCLUDE_PATH=/from/build.sh/include" in run.stdout, run.stdout
    assert "EAGER_LIBRARY_PATH=/from/build.sh/lib64" in run.stdout, run.stdout


def test_no_cann_package_leaves_variables_empty(tmp_path):
    # CANN 安装路径未知时不伪造路径：回显应为空值而不是 "/include"、"/lib64"
    run = configure_probe(tmp_path, "", {})
    assert run.returncode == 0, run.stdout + run.stderr
    lines = run.stdout.splitlines()
    assert "LINUX_INCLUDE_PATH=" in lines, run.stdout
    assert "EAGER_LIBRARY_PATH=" in lines, run.stdout
