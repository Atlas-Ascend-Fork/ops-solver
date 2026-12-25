# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host test helpers for public solver headers and standalone CMake targets."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _compile(tmp_path, compilers, *args, source=None):
    """Compile against minimal ACL declarations without requiring a CANN installation."""
    compiler = shutil.which(compilers[0]) or shutil.which(compilers[1])
    if not compiler:
        pytest.skip(f"{' or '.join(compilers)} required")
    include = tmp_path / "stub_include"
    acl = include / "acl"
    acl.mkdir(parents=True, exist_ok=True)
    for name in ("acl.h", "acl_rt.h"):
        (acl / name).write_text(
            "typedef int aclError;\ntypedef void* aclrtStream;\n", encoding="utf-8"
        )
    subprocess.run(
        [compiler, "-Werror", "-I", ROOT / "include", "-I", include, *args],
        input=source,
        text=True,
        check=True,
    )


def compile_c_header(tmp_path, declaration, *, header="cann_ops_solver.h"):
    """Check an operator's function pointer declaration without linking ACL."""
    _compile(
        tmp_path,
        ("gcc", "clang"),
        "-std=c11",
        "-x",
        "c",
        "-c",
        "-",
        "-o",
        tmp_path / "probe.o",
        source=f'#include "{header}"\n{declaration}\n',
    )


def run_cpp_probe(tmp_path, sources, *, definitions=(), args=()):
    """Build a standalone C++17 program and return its output for API-specific checks."""
    binary = tmp_path / "probe"
    _compile(
        tmp_path,
        ("g++", "clang++"),
        "-std=c++17",
        "-Wall",
        "-Wextra",
        *(f"-D{definition}" for definition in definitions),
        *sources,
        "-o",
        binary,
    )
    return subprocess.run(
        [binary, *map(str, args)], capture_output=True, text=True, check=True
    )


def cmake_target_property(
    tmp_path,
    cmake_binary,
    suite,
    target,
    *,
    arch="",
    property_name="COMPILE_DEFINITIONS",
    preload=None,
    build_with_acl=None,
):
    """Read a test target property and build the target if ACL headers are provided."""
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.18)
project(host_probe LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(BUILD_TEST ON)
if(PRELOAD_CMAKE)
    include("${PRELOAD_CMAKE}")
endif()
add_subdirectory("${SOLVER_ROOT}/tests" tests)
if(ACL_INCLUDE)
    target_include_directories(${PROBE_TARGET} PRIVATE "${ACL_INCLUDE}")
endif()
get_property(value TARGET "${PROBE_TARGET}" PROPERTY "${PROBE_PROPERTY}")
file(WRITE "${CMAKE_BINARY_DIR}/property.txt" "${value}")
""",
        encoding="utf-8",
    )
    build_dir = tmp_path / "build"
    subprocess.run(
        [
            cmake_binary,
            "-S",
            str(tmp_path),
            "-B",
            str(build_dir),
            f"-DSOLVER_ROOT={ROOT.as_posix()}",
            f"-DTEST_NAMES={suite}",
            f"-DPROBE_TARGET={target}",
            f"-DPROBE_PROPERTY={property_name}",
            f"-DSOLVER_TEST_ARCH={arch}",
            f"-DPRELOAD_CMAKE={Path(preload).as_posix() if preload else ''}",
            f"-DACL_INCLUDE={build_with_acl or ''}",
        ],
        check=True,
    )
    if build_with_acl:
        subprocess.run(
            [cmake_binary, "--build", str(build_dir), "--target", target], check=True
        )
    return (build_dir / "property.txt").read_text(encoding="utf-8")
