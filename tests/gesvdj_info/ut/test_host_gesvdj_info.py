# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the real GesvdjInfo implementation against the common Host pointer stub."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(scope="module")
def host_binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("GesvdjInfo Host tests require g++")
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    build = tmp_path_factory.mktemp("gesvdj_info")
    acl = build / "acl"
    acl.mkdir()
    (acl / "acl.h").write_text(
        '#pragma once\n#include "acl_device_pointer_stub.h"\n'
        "using aclrtContext = void*;\nusing aclrtEvent = void*;\n"
        "int aclrtSynchronizeStream(void*);\nint aclrtFreeHost(void*);\nint aclrtFree(void*);\n"
        "using aclrtStream = void*;\nusing aclError = int;\nconstexpr int ACL_SUCCESS = 0;\n",
        encoding="utf-8",
    )
    utils = root / "src/utils"
    binary = build / "gesvdj_info_host"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DNDEBUG",
            f"-I{build}",
            f"-I{root / 'tests/common'}",
            f"-I{root / 'include'}",
            "-iquote",
            str(utils),
            here.parent / "gesvdj_info_host_test.cpp",
            utils / "gesvdj/aclsolver_gesvdj_info.cpp",
            "-o",
            binary,
        ],
        check=True,
        timeout=90,
    )
    return binary


@pytest.mark.parametrize(
    "api",
    [
        "CreateGesvdjInfo",
        "DestroyGesvdjInfo",
        "XgesvdjSetTolerance",
        "XgesvdjSetMaxSweeps",
        "XgesvdjSetSortEig",
        "XgesvdjGetResidual",
        "XgesvdjGetSweeps",
    ],
)
def test_host_jacobi_svd_info(host_binary, api):
    subprocess.run([host_binary, api], check=True, timeout=10)


@pytest.mark.parametrize(
    "soc,command,success",
    [
        ("Ascend950", "true", True),
        ("ascend950", "false", False),
        ("ascend950", None, False),
        ("ascend910b", "false", True),
        ("ascend910_93", "false", True),
        ("ascend310p", "false", True),
        ("", "true", False),
    ],
)
def test_jacobi_svd_info_runner(tmp_path, soc, command, success):
    """Check test selection and error propagation with CTest and no hardware."""
    cmake = shutil.which("cmake")
    if not cmake or not shutil.which("ctest"):
        pytest.skip("Runner checks require CMake and CTest")
    build = tmp_path / "test build"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(
        f"SOC_VERSION:STRING={soc}\n", encoding="utf-8"
    )
    tests = f'add_test(unrelated "{cmake}" -E false)\n'
    if command:
        tests += f'add_test(aclsolverDnGesvdjInfo "{cmake}" -E {command})\n'
    (build / "CTestTestfile.cmake").write_text(tests, encoding="utf-8")
    runner = Path(__file__).resolve().parents[1] / "run_tests.sh"
    result = subprocess.run([runner, build], capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    if success and command == "false":
        assert "[SKIP]" in result.stdout
