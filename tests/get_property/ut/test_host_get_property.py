# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the production property API without a CANN installation."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from common import host_api

ROOT = Path(__file__).resolve().parents[3]
VERSION = ROOT / "cmake/version.cmake"


def parse_version(tmp_path, version=None):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("cmake is required")
    source = VERSION.read_text(encoding="utf-8")
    if version is not None:
        source, count = re.subn(
            r'set\(OPS_SOLVER_RUN_VERSION "[^"]*"\)',
            f'set(OPS_SOLVER_RUN_VERSION "{version}")',
            source,
        )
        assert count == 1
    script = tmp_path / "version.cmake"
    script.write_text(
        source + '\nmessage("PARSED=${OPS_SOLVER_VERSION_MAJOR}.'
        '${OPS_SOLVER_VERSION_MINOR}.${OPS_SOLVER_VERSION_PATCH}")\n'
        'message("DEFS=${OPS_SOLVER_VERSION_DEFINITIONS}")\n',
        encoding="utf-8",
    )
    return subprocess.run([cmake, "-P", str(script)], capture_output=True, text=True)


@pytest.mark.parametrize(
    "version",
    [
        "",
        "9.0",
        "9.0.x",
        "09.0.0",
        "9.00.0",
        "9.0.00",
        "v9.0.0",
        "9.0.0_beta",
        "2147483648.0.0",
        "0.2147483648.0",
        "0.0.9999999999999999999999",
    ],
)
def test_reject_invalid_version(tmp_path, version):
    result = parse_version(tmp_path, version)
    assert result.returncode != 0
    assert "Invalid OPS_SOLVER_RUN_VERSION" in result.stderr


@pytest.mark.parametrize(
    "version", [None, "0.0.0", "2147483647.0.1", "9.1.2.alpha001", "10.2.3-rc1"]
)
def test_version_components(tmp_path, version):
    result = parse_version(tmp_path, version)
    assert result.returncode == 0, result.stderr
    if version is None:
        version = re.search(
            r'set\(OPS_SOLVER_RUN_VERSION "([^"]+)"',
            VERSION.read_text(encoding="utf-8"),
        )[1]
    expected = re.match(r"\d+\.\d+\.\d+", version)[0]
    assert f"PARSED={expected}" in result.stderr.splitlines()
    assert f"DEFS={version_definitions(expected)}" in result.stderr.splitlines()


def version_definitions(version):
    return ";".join(
        f"OPS_SOLVER_VERSION_{key}={value}"
        for key, value in zip(("MAJOR", "MINOR", "PATCH"), version.split("."))
    )


@pytest.mark.parametrize("preload", [False, True], ids=["standalone", "with-version"])
def test_cholesky_destroy_version_definitions(
    tmp_path, cmake_binary, acl_include, preload
):
    """Check the actual target when tests/ is included from a separate CMake project."""
    definitions = host_api.cmake_target_property(
        tmp_path,
        cmake_binary,
        "cholesky",
        "cholesky_destroy_test",
        arch="arch32",
        preload=VERSION if preload else None,
        build_with_acl=acl_include,
    )
    version = re.search(
        r'set\(OPS_SOLVER_RUN_VERSION "(\d+\.\d+\.\d+)',
        VERSION.read_text(encoding="utf-8"),
    )[1]
    assert definitions == version_definitions(version)


def test_c_header(tmp_path):
    host_api.compile_c_header(
        tmp_path,
        "aclsolverStatus_t (*query)(aclsolverLibraryPropertyType_t, int*) = aclsolverGetProperty;",
    )


def test_property_without_runtime(tmp_path):
    result = host_api.run_cpp_probe(
        tmp_path,
        sources=[
            ROOT / "src/get_property/get_property.cpp",
            ROOT / "tests/get_property/get_property_test.cpp",
        ],
        definitions=version_definitions("12.34.56").split(";"),
        args=["12.34.56"],
    )
    assert "unsupported library property type" in result.stderr
    assert "property value output is null" in result.stderr
