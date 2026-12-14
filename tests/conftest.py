# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2026 Xztxzt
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


@pytest.fixture
def acl_include(toolkit_roots):
    configured = os.environ.get("ACL_INCLUDE_PATH")
    if configured:
        include = Path(configured)
        if not (include / "acl/acl.h").is_file():
            pytest.fail(f"ACL_INCLUDE_PATH={configured} does not contain acl/acl.h")
        return str(include)
    suffixes = (
        "aarch64-linux/include",
        "x86_64-linux/include",
        "include",
        "runtime/include",
        "runtime/include/external",
    )
    for root in toolkit_roots:
        for suffix in suffixes:
            include = root / suffix
            if (include / "acl/acl.h").is_file():
                return str(include)
    return None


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
        timeout=120,
    )
    if build.returncode != 0:
        # 缺少 UBSan 运行库（如链接报 cannot find -lubsan）属环境缺失，按 hook 约定以 skip 结束
        pytest.skip(
            "Host toolchain cannot link -fsanitize=undefined: "
            + build.stderr.strip()[-200:]
        )
    return compiler


@pytest.fixture(scope="session")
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


@pytest.fixture
def compile_and_run():
    """Build a Host test executable, run it and return its standard output."""

    def checked_output(command, timeout):
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=timeout
        )
        if result.returncode:
            pytest.fail(
                f"{command[0]} exited with {result.returncode}\n{result.stdout}{result.stderr}"
            )
        return result.stdout

    def run(binary, *compiler_args):
        checked_output([*compiler_args, "-o", str(binary)], timeout=600)
        return checked_output([str(binary)], timeout=120)

    return run
