# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile both Xhetrf public entries and exercise their validation without CANN."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


@pytest.fixture(scope="module")
def headers(tmp_path_factory):
    build = tmp_path_factory.mktemp("xhetrf")
    acl = build / "acl"
    acl.mkdir()
    (acl / "acl_rt.h").write_text(
        "#pragma once\ntypedef int aclError;\ntypedef void* aclrtStream;\n",
        encoding="utf-8",
    )
    shutil.copyfile(HERE / "xhetrf_mock.h", acl / "acl.h")
    return build


@pytest.mark.parametrize(
    "api,args",
    [
        (
            "aclsolverDnXhetrf_bufferSize",
            "const void*, int64_t, const int64_t*, aclsolverDataType_t, size_t*, size_t*",
        ),
        (
            "aclsolverDnXhetrf",
            "void*, int64_t, int64_t*, aclsolverDataType_t, void*, size_t, void*, size_t, int*",
        ),
    ],
)
def test_xhetrf_c_signature(headers, api, args):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("C compiler required")
    probe = (
        '#include "cann_ops_solver.h"\n'
        "aclsolverStatus_t (*entry)(aclsolverHandle_t, aclsolverParams_t, "
        f"aclsolverFillMode_t, int64_t, aclsolverDataType_t, {args}) = {api};\n"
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
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler required")
    target = headers / "check_xhetrf"
    enum_probe = headers / "invalid_enums.o"
    subprocess.run(
        [
            compiler,
            "-x",
            "c",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{headers}",
            f"-I{ROOT / 'include'}",
            "-c",
            str(HERE / "xhetrf_invalid_enums.c"),
            "-o",
            str(enum_probe),
        ],
        check=True,
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-I{headers}",
            f"-I{ROOT / 'include'}",
            f"-I{ROOT / 'src'}",
            str(HERE / "xhetrf_entry_guards.cpp"),
            str(ROOT / "src/xhetrf/arch35/xhetrf_host.cpp"),
            str(ROOT / "src/utils/aclsolver_params.cpp"),
            str(enum_probe),
            "-o",
            str(target),
        ],
        check=True,
    )
    return target


@pytest.mark.parametrize(
    "case", ["query", "params", "stream", "size", "address", "empty", "launch", "sync"]
)
def test_xhetrf_entry_guards(binary, case):
    subprocess.run([binary, case], check=True)


def test_xhetrf_large_complex_pivot(binary):
    subprocess.run([binary, "large_complex_pivot"], check=True)


@pytest.mark.parametrize(
    "case",
    [
        "host_complex_lower",
        "complex_upper",
        "block_swap",
        "degenerate_block",
        "pivot_swap",
        "pivot_singular",
        "host_read_failure",
        "host_write_failure",
        "host_pivot_failure",
        "host_info_failure",
        "guard_null_handle",
        "guard_no_context",
        "guard_wrong_soc",
        "guard_negative_n",
        "guard_short_lda",
        "guard_missing_work",
        "guard_host_info",
        "guard_get_stream",
        "guard_range",
        "query_no_context",
        "workspace_limit",
        "invalid_uplo",
        "invalid_type",
        "conjugate_swap",
        "query_unknown_handle",
        "query_unknown_device_size",
        "query_unknown_host_size",
        "query_handle_on_device",
        "query_device_size_on_device",
        "query_host_size_on_device",
        "host_unknown_workspace",
        "reject_device_workspace",
        "reject_misaligned_workspace",
        "reject_unknown_matrix",
        "shape_limits",
        "runtime_context_failure",
        "runtime_missing_soc",
        "runtime_device_failure",
        "runtime_foreign_device",
        "runtime_launch_success",
        "buffer_missing_matrix",
        "buffer_offset_matrix",
        "buffer_null_info",
        "buffer_pivot_info",
        "buffer_misaligned_matrix",
        "float_block",
        "threshold",
        "extreme_values",
        "parallel_empty",
        "parallel_threshold",
        "parallel_block_tail",
        "parallel_core_limit",
        "parallel_fallback",
        "parallel_large_order",
        "parallel_lower_1x1",
        "parallel_upper_1x1",
        "parallel_lower_2x2",
        "parallel_upper_2x2",
    ],
)
def test_xhetrf_host_path(binary, case):
    subprocess.run([binary, case], check=True, timeout=30)


def test_xhetrf_unsupported_arch(headers):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler required")
    target = headers / "unsupported"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{headers}",
            f"-I{ROOT / 'include'}",
            ROOT / "src/xhetrf/xhetrf_unsupported.cpp",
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
    constexpr auto mode = ACLSOLVER_FILL_MODE_LOWER;
    constexpr auto type = ACLSOLVER_C_32F;
    constexpr auto error = ACLSOLVER_STATUS_ARCH_MISMATCH;
    size_t device = 33;
    size_t host = 44;
    int info = 99;
    const auto query = aclsolverDnXhetrf_bufferSize(nullptr, nullptr, mode, 0, type, nullptr, 1,
                                                    nullptr, type, &device, &host);
    const auto run = aclsolverDnXhetrf(nullptr, nullptr, mode, 0, type, nullptr, 1, nullptr, type,
                                      nullptr, 0, nullptr, 0, &info);
    return query != error || run != error || device != 33 || host != 44 || info != 99;
}
""",
    )
    subprocess.run([target], check=True, timeout=30)
