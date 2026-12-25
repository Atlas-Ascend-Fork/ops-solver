# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host tests for the public aclsolverGetVersion API without an ACL runtime."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def includes(tmp_path):
    acl = tmp_path / "acl"
    acl.mkdir()
    for header in ("acl.h", "acl_rt.h"):
        (acl / header).write_text(
            "typedef int aclError;\ntypedef void* aclrtStream;\n", encoding="utf-8"
        )
    return ["-I", str(ROOT / "include"), "-I", str(tmp_path)]


def test_version_c_header(tmp_path, includes):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("Host C compiler required")
    probe = tmp_path / "version.c"
    probe.write_text(
        '#include "cann_ops_solver.h"\n'
        "aclsolverStatus_t (*query)(int*) = aclsolverGetVersion;\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Werror",
            "-c",
            *includes,
            str(probe),
            "-o",
            str(tmp_path / "version.o"),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "major,minor,patch,expected",
    [
        (0, 0, 0, 0),
        (9, 0, 0, 9000),
        # The cuSOLVER encoding overlaps at patch 100 and minor 10.
        (9, 0, 99, 9099),
        (9, 0, 100, 9100),
        (9, 1, 0, 9100),
        (9, 9, 99, 9999),
        (9, 10, 0, 10000),
        (10, 0, 0, 10000),
        (12, 3, 45, 12345),
        (2147483, 6, 47, 2147483647),
        (2147483, 6, 48, 2147483648),
        (2147483647, 0, 0, 2147483647000),
    ],
)
def test_version_without_runtime(tmp_path, includes, major, minor, patch, expected):
    definitions = [
        f"OPS_SOLVER_VERSION_MAJOR={major}",
        f"OPS_SOLVER_VERSION_MINOR={minor}",
        f"OPS_SOLVER_VERSION_PATCH={patch}",
    ]
    run_version_probe(tmp_path, includes, definitions, expected)


@pytest.mark.parametrize("preload", [False, True], ids=["standalone", "with-version"])
def test_version_from_cholesky_target(
    tmp_path, includes, cmake_binary, acl_include, preload
):
    """Use the version macros of the real target in an external CMake project."""
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.18)
project(version_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(BUILD_TEST ON)
set(TEST_NAMES cholesky)
set(SOLVER_TEST_ARCH arch32)
if(PRELOAD_VERSION)
    include("${SOLVER_ROOT}/cmake/version.cmake")
endif()
add_subdirectory("${SOLVER_ROOT}/tests" tests)
get_target_property(defs cholesky_destroy_test COMPILE_DEFINITIONS)
file(WRITE "${CMAKE_BINARY_DIR}/defs.txt" "${defs}")
if(ACL_INCLUDE)
    target_include_directories(cholesky_destroy_test PRIVATE "${ACL_INCLUDE}")
endif()
""",
        encoding="utf-8",
    )
    build = tmp_path / "build"
    subprocess.run(
        [
            cmake_binary,
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            f"-DSOLVER_ROOT={ROOT.as_posix()}",
            f"-DPRELOAD_VERSION={'ON' if preload else 'OFF'}",
            f"-DACL_INCLUDE={acl_include or ''}",
        ],
        check=True,
    )
    if acl_include:
        subprocess.run(
            [cmake_binary, "--build", str(build), "--target", "cholesky_destroy_test"],
            check=True,
        )
    definitions = (build / "defs.txt").read_text(encoding="utf-8").split(";")
    source = (ROOT / "cmake/version.cmake").read_text(encoding="utf-8")
    version = re.search(r'set\(OPS_SOLVER_RUN_VERSION "(\d+)\.(\d+)\.(\d+)', source)
    major, minor, patch = map(int, version.groups())
    run_version_probe(
        tmp_path, includes, definitions, major * 1000 + minor * 100 + patch
    )


def run_version_probe(tmp_path, includes, definitions, expected):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Host C++ compiler required")
    # The standalone query must compile and link without any ACL runtime functions.
    binary = tmp_path / "solver_version_test"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            *includes,
            *(f"-D{definition}" for definition in definitions),
            str(ROOT / "src/get_version/get_version.cpp"),
            str(ROOT / "tests/common/solver_version_test.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary), str(expected)], check=True)
