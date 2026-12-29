# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile both Cungtr public entries and exercise their validation without CANN."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


@pytest.fixture(scope="module")
def headers(tmp_path_factory):
    build = tmp_path_factory.mktemp("cungtr")
    acl = build / "acl"
    acl.mkdir()
    (acl / "acl_rt.h").write_text(
        "#pragma once\ntypedef int aclError;\ntypedef void* aclrtStream;\n",
        encoding="utf-8",
    )
    shutil.copyfile(HERE / "cungtr_mock.h", acl / "acl.h")
    return build


@pytest.mark.parametrize(
    "api,args",
    [
        (
            "aclsolverDnCungtr_bufferSize",
            "const aclsolverFloatComplex*, int, const aclsolverFloatComplex*, int*",
        ),
        (
            "aclsolverDnCungtr",
            "aclsolverFloatComplex*, int, const aclsolverFloatComplex*, aclsolverFloatComplex*, int, int*",
        ),
    ],
)
def test_cungtr_c_signature(headers, api, args):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("C compiler required")
    probe = (
        '#include "cann_ops_solver.h"\n'
        "aclsolverStatus_t (*entry)(aclsolverHandle_t, aclsolverFillMode_t, "
        f"int, {args}) = {api};\n"
    )
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Werror",
            "-fsyntax-only",
            f"-I{headers}",
            f"-I{ROOT / 'include'}",
            "-x",
            "c",
            "-",
        ],
        check=True,
        text=True,
        input=probe,
    )


@pytest.fixture(scope="module")
def binary(headers):
    cc = shutil.which("gcc") or shutil.which("clang")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cc or not cxx:
        pytest.skip("C and C++ compilers required")
    target = headers / "check_cungtr"
    obj = headers / "invalid_enum.o"
    flags = [
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{headers}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src'}",
    ]
    subprocess.run(
        [cc, "-std=c11", *flags, "-c", HERE / "cungtr_invalid_enum.c", "-o", obj],
        check=True,
    )
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            *flags,
            HERE / "cungtr_entry_guards.cpp",
            ROOT / "src/cungtr/arch35/cungtr_host.cpp",
            obj,
            "-o",
            target,
        ],
        check=True,
    )
    return target


@pytest.mark.parametrize(
    "case",
    [
        "query_shape",
        "query_sizes",
        "query_output",
        "query_unknown_host",
        "query_handle",
        "query_environment",
        "panel_threshold",
        "panel_empty",
        "panel_tail",
        "panel_columns",
        "panel_rounds",
        "panel_core_limit",
        "panel_large_order",
        "invalid_enum",
        "zero_tau",
        "context_failure",
        "missing_soc",
        "device_query_failure",
        "null_info",
        "misaligned_info",
        "wrapped_matrix",
        "offset_matrix",
        "invalid_matrix_base",
        "info_matrix",
        "info_tau",
        "work_matrix",
        "zero_work",
        "negative_order",
        "short_stride",
        "missing_stream",
        "get_stream",
        "foreign_device",
        "host_info",
        "info_work",
        "range_matrix",
        "unknown_tau",
        "tau_matrix",
        "work_tau",
        "overstated_work",
        "short_work",
        "short_matrix",
        "launch_error",
        "empty",
        "sync",
        "copy",
        "negative_work",
        "singleton",
        "lower",
        "upper",
    ],
)
def test_cungtr_host(binary, case):
    subprocess.run([binary, case], check=True, timeout=30)


def test_cungtr_unsupported_arch(headers):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("C++ compiler required")
    target = headers / "unsupported"
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            f"-I{headers}",
            f"-I{ROOT / 'include'}",
            ROOT / "src/cungtr/cungtr_unsupported.cpp",
            "-x",
            "c++",
            "-",
            "-o",
            target,
        ],
        check=True,
        text=True,
        input="""
#include "cann_ops_solver.h"
int main()
{
    const auto mode = ACLSOLVER_FILL_MODE_LOWER;
    const auto error = ACLSOLVER_STATUS_ARCH_MISMATCH;
    int count = 42;
    return aclsolverDnCungtr_bufferSize(nullptr, mode, 1, nullptr, 1, nullptr, &count) != error ||
           count != 42 ||
           aclsolverDnCungtr(nullptr, mode, 1, nullptr, 1, nullptr, nullptr, 0, nullptr) != error;
}
""",
    )
    subprocess.run([target], check=True, timeout=30)
