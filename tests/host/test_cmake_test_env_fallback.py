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


# 探针工程只 include 仓库的 catlass-fetch.cmake，并把接口目标的 include 目录回显到文件
CATLASS_PROBE = """cmake_minimum_required(VERSION 3.18)
project(catlass_probe LANGUAGES NONE)
set(CANN_3RD_LIB_PATH "{work}/third_party")
include("{fetch}")
get_target_property(_include_dir ops_solver_catlass_headers INTERFACE_INCLUDE_DIRECTORIES)
file(WRITE "{work}/include-dir.txt" "${{_include_dir}}\\n")
"""


def test_catlass_headers_come_from_the_selected_source_tree(tmp_path):
    """#900：显式指定 FETCHCONTENT_SOURCE_DIR_CATLASS 时，OPS_SOLVER::catlass 必须从所选源码目录导出 include。"""
    source = tmp_path / "catlass-src"
    (source / "include/catlass").mkdir(parents=True)
    (source / "include/CMakeLists.txt").write_text(
        "project(catlass_stub LANGUAGES NONE)\n", encoding="utf-8"
    )
    (source / "include/catlass/stub.h").write_text("#pragma once\n", encoding="utf-8")
    (tmp_path / "CMakeLists.txt").write_text(
        CATLASS_PROBE.format(
            work=tmp_path.as_posix(),
            fetch=(ROOT / "cmake/third_party/catlass-fetch.cmake").as_posix(),
        ),
        encoding="utf-8",
    )
    run = subprocess.run(
        [
            cmake_binary(),
            "-S",
            str(tmp_path),
            "-B",
            str(tmp_path / "build"),
            "-DFETCHCONTENT_SOURCE_DIR_CATLASS=" + source.as_posix(),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    exported = (tmp_path / "include-dir.txt").read_text(encoding="utf-8").strip()
    assert exported == (source / "include").as_posix()


# <op>_independent 用例的跨目录去重（#1017）：adapter.cmake 被 test/complex_qr 与 test/<op> 各 include 一次。
DEDUP_PROBE = """cmake_minimum_required(VERSION 3.16)
project(complex_qr_dedup_probe LANGUAGES NONE)
enable_testing()
set(SOC_ARCH_DIRS arch35)
set(QR_ADAPTER_TARGET ccgels)
# 探针没有编译器：预置同名目标让 adapter.cmake 跳过 add_library，只保留登记用例的尾段
add_custom_target(ccgels_adapter)
add_subdirectory(a)
add_subdirectory(b)
"""


def test_independent_case_is_registered_once_across_directories(tmp_path):
    """同一算子的 <op>_independent 在 ctest 中只能出现一次，回退成按目录判重后会出现两份同名用例。"""
    cmake = cmake_binary()
    ctest = Path(cmake).with_name("ctest")
    if not ctest.is_file():
        pytest.skip("ctest not found next to cmake")
    adapter = (ROOT / "test" / "complex_qr" / "adapter.cmake").as_posix()
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "CMakeLists.txt").write_text(
            f'include("{adapter}")\n', encoding="utf-8"
        )
    (tmp_path / "CMakeLists.txt").write_text(DEDUP_PROBE, encoding="utf-8")
    build = tmp_path / "build"
    configure = subprocess.run(
        [cmake, "-S", str(tmp_path), "-B", str(build)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert configure.returncode == 0, configure.stdout + configure.stderr
    listing = subprocess.run(
        [str(ctest), "-N"], cwd=build, capture_output=True, text=True, check=False
    )
    assert listing.returncode == 0, listing.stdout + listing.stderr
    assert "ccgels_independent" in listing.stdout, listing.stdout
    assert "Total Tests: 1" in listing.stdout, listing.stdout
