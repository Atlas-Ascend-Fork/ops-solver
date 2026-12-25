# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host tests for the public aclsolverGetVersion API without an ACL runtime."""

import re
from pathlib import Path

import pytest

from common import host_api

ROOT = Path(__file__).resolve().parents[3]


def test_version_c_header(tmp_path):
    host_api.compile_c_header(
        tmp_path, "aclsolverStatus_t (*query)(int*) = aclsolverGetVersion;"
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
def test_version_without_runtime(tmp_path, major, minor, patch, expected):
    definitions = [
        f"OPS_SOLVER_VERSION_MAJOR={major}",
        f"OPS_SOLVER_VERSION_MINOR={minor}",
        f"OPS_SOLVER_VERSION_PATCH={patch}",
    ]
    run_version_probe(tmp_path, definitions, expected)


@pytest.mark.parametrize("preload", [False, True], ids=["standalone", "with-version"])
def test_version_from_cholesky_target(tmp_path, cmake_binary, acl_include, preload):
    """Use the version macros of the real target in an external CMake project."""
    definitions = host_api.cmake_target_property(
        tmp_path,
        cmake_binary,
        "cholesky",
        "cholesky_destroy_test",
        arch="arch32",
        preload=ROOT / "cmake/version.cmake" if preload else None,
        build_with_acl=acl_include,
    ).split(";")
    source = (ROOT / "cmake/version.cmake").read_text(encoding="utf-8")
    version = re.search(r'set\(OPS_SOLVER_RUN_VERSION "(\d+)\.(\d+)\.(\d+)', source)
    major, minor, patch = map(int, version.groups())
    run_version_probe(tmp_path, definitions, major * 1000 + minor * 100 + patch)


def run_version_probe(tmp_path, definitions, expected):
    host_api.run_cpp_probe(
        tmp_path,
        sources=[
            ROOT / "src/get_version/get_version.cpp",
            ROOT / "tests/get_version/get_version_test.cpp",
        ],
        definitions=definitions,
        args=[expected],
    )
