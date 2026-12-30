# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile both Xsytrs public entries and exercise their validation without CANN."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


@pytest.fixture(scope="module")
def headers(tmp_path_factory):
    build = tmp_path_factory.mktemp("xsytrs")
    acl = build / "acl"
    acl.mkdir()
    (acl / "acl_rt.h").write_text(
        "#pragma once\ntypedef int aclError;\ntypedef void* aclrtStream;\n",
        encoding="utf-8",
    )
    # Keep the small mock allocations for the short-span tests. The 32-row
    # launch needs additional device ranges provided by the entry test.
    shutil.copyfile(ROOT / "tests/common/bunch_kaufman/mock.h", acl / "mock.h")
    (acl / "acl.h").write_text(
        """#pragma once
#define aclrtMemGetAddressRange SmallAddressRange
#define aclrtPointerGetAttributes SmallPointerAttributes
#include "mock.h"
#undef aclrtMemGetAddressRange
#undef aclrtPointerGetAttributes
int aclrtMemGetAddressRange(void*, void**, size_t*);
int aclrtPointerGetAttributes(const void*, aclrtPtrAttributes*);
""",
        encoding="utf-8",
    )
    return build


@pytest.mark.parametrize(
    "api,tail",
    [
        ("aclsolverDnXsytrs_bufferSize", "size_t*, size_t*"),
        ("aclsolverDnXsytrs", "void*, size_t, void*, size_t, int*"),
    ],
)
def test_xsytrs_c_signature(headers, api, tail):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("C compiler required")
    probe = (
        '#include "cann_ops_solver.h"\n'
        "aclsolverStatus_t (*entry)(aclsolverHandle_t, aclsolverFillMode_t, "
        "int64_t, int64_t, aclsolverDataType_t, const void*, int64_t, const int64_t*, "
        f"aclsolverDataType_t, void*, int64_t, {tail}) = {api};\n"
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
    target = headers / "check_xsytrs"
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
            str(HERE / "xsytrs_invalid_enums.c"),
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
            str(HERE / "xsytrs_entry_guards.cpp"),
            str(ROOT / "src/xsytrs/arch35/xsytrs_host.cpp"),
            str(enum_probe),
            "-o",
            str(target),
        ],
        check=True,
    )
    return target


@pytest.mark.parametrize(
    "scenario",
    [
        "query",
        "invalid_uplo",
        "invalid_type",
        "empty",
        "no_rhs",
        "launch",
        "launch_failure",
        "warp_below_min_rows",
        "warp_max_rows",
        "warp_above_max_rows",
        "warp_max_rhs",
        "warp_above_max_rhs",
        "warp_partial_tail",
        "warp_last_order",
        "warp_fallback_order",
        "plan_empty_rhs",
        "warp_order_4095",
        "warp_order_4096",
        "warp_order_4097",
        "tiled_single_rhs",
        "tiled_multiple_rounds",
        "tiled_large_order",
        "fp64_pool_reuse",
        "fp64_pool_reduce",
        "fp64_pool_tail",
        "fp64_plan_rows",
        "fp64_plan_columns",
        "fp64_plan_work",
        "fp64_plan_cores",
        "fp64_packed_below",
        "fp64_packed_exact",
        "fp64_full_batch",
        "fp64_tail",
        "fp64_padded",
        "fp64_no_pivots",
        "fp64_bad_pivot",
        "fp64_read",
        "fp64_write",
        "fp64_tail_read",
        "fp64_tail_write",
        "fp64_pack_below",
        "fp64_pack_exact",
        "fp64_pack_above",
        "fp64_pack_alloc",
        "fp64_pack_launch",
        "fp64_pack_retry",
        "fp64_pack_sync",
        "fp64_pack_copy",
        "fp64_pack_free",
        "fp64_pack_split",
        "fp64_pack_split_copy",
        "fp64_middle_read",
        "fp64_middle_write",
        "fp64_real_plan",
        "fp64_real_two_workers",
        "fp64_real_four_workers",
        "fp64_real_tail",
        "fp64_real_padded",
        "few_wide_products",
        "few_deferred_bits",
        "few_tail_limit",
        "few_tail_real",
        "few_tail_imag",
        "few_tail_nonfinite",
        "few_scaled_cancel",
        "few_scaled_factors",
        "few_single_group",
        "few_min_rows",
        "few_rhs_range",
        "few_empty",
        "few_large_rhs",
        "few_core_limit",
        "few_default_cores",
        "few_zero_group",
        "few_two_columns",
        "few_three_columns",
        "few_four_columns",
        "few_five_columns",
        "few_six_columns",
        "few_seven_columns",
        "few_eight_columns",
        "single_threshold",
        "single_fallback",
        "single_core_count",
        "single_block_tail",
        "single_block_limit",
        "single_no_pivots",
        "single_lower_split",
        "single_upper_split",
        "single_lower_aligned",
        "single_upper_aligned",
        "plan_15_columns",
        "plan_8_columns",
        "plan_7_columns",
        "plan_4_columns",
        "plan_one_wide_column",
        "plan_one_rhs",
        "plan_parallel_rhs",
        "plan_full_device",
        "plan_partial_group",
        "plan_full_group",
        "plan_multiple_rounds",
        "plan_unknown_cores",
        "plan_large_rhs",
        "warp_launch",
        "warp_no_rhs",
        "unpivoted",
        "lower",
        "upper",
        "swap",
        "block_swap",
        "huge",
        "tiny",
        "real",
        "null_handle",
        "missing_context",
        "wrong_soc",
        "stream",
        "get_stream",
        "sync",
        "sync_invalid",
        "range",
        "unknown_rhs",
        "negative_n",
        "negative_rhs",
        "short_lda",
        "short_ldb",
        "wrong_type",
        "missing_a",
        "missing_b",
        "overlap_ab",
        "overlap_pivot",
        "alias_info",
        "host_info",
        "missing_work",
        "short_work",
        "device_work",
        "misaligned_work",
        "unknown_host",
        "copy_a",
        "copy_b",
        "copy_pivot",
        "write_b",
        "write_info",
        "zero_pivot",
        "invalid_pair",
        "bad_target",
        "overflow_pivot",
        "query_failures",
        "workspace_limit",
        "real_block_swap",
        "real_upper",
        "null_info",
        "misaligned_matrix",
        "short_factor_span",
        "unknown_pivots",
        "pivots_in_rhs",
        "alias_info_matrix",
        "alias_info_pivots",
        "partial_block",
        "positive_pivot_overflow",
        "second_rhs_write",
        "real_zero_pivot",
        "real_partial_block",
        "real_positive_pivot_overflow",
        "real_overflow_pivot",
        "real_invalid_pair",
        "real_bad_target",
        "real_copy_a",
        "real_copy_b",
        "real_copy_pivot",
        "real_write_b",
    ],
)
def test_xsytrs_host(binary, scenario):
    subprocess.run([binary, scenario], check=True, timeout=30)


def test_xsytrs_unsupported_arch(headers):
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
            ROOT / "src/xsytrs/xsytrs_unsupported.cpp",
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
    const auto type = ACLSOLVER_C_64F;
    const auto error = ACLSOLVER_STATUS_ARCH_MISMATCH;
    int info = 99;
    size_t d = 33, h = 44;
    const auto query = aclsolverDnXsytrs_bufferSize(
        nullptr, mode, 1, 1, type, nullptr, 1, nullptr, type, nullptr, 1, &d, &h);
    const auto run = aclsolverDnXsytrs(
        nullptr, mode, 1, 1, type, nullptr, 1, nullptr, type, nullptr, 1, nullptr, 0, nullptr, 0, &info);
    return query != error || run != error || d != 33 || h != 44 || info != 99;
}
""",
    )
    subprocess.run([target], check=True, timeout=30)
