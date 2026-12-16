# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: aclsolverCpotrfBatched allows null Aarray when n == 0."""

import pytest

from cholesky.entry_test_support import run_entry_scenarios

EMPTY_N_DRIVER = r"""using C = aclsolverFloatComplex;
static C g_a[64];
static C* g_list[2] = {g_a, g_a + 16};
static int g_writes = 0, g_kernels = 0;
namespace Cholesky {
aclsolverStatus_t Finish(aclsolverHandle_t, int* info, int arg) {
    if (!info) return ACLSOLVER_STATUS_INVALID_VALUE;
    *info = -arg;
    ++g_writes;
    return arg ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS;
}
void Factor(aclrtStream, bool, int, C*, C**, int, int*, int, C*) { ++g_kernels; }
}
extern "C" aclsolverStatus_t aclsolverGetStream(
    aclsolverHandle_t h, aclrtStream* s) {
    *s = g_unbound ? nullptr : h;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    for (int mode = 0; mode < 4; ++mode) {
        g_writes = g_kernels = g_allocs = g_unbound = 0;
        g_info[0] = -99;
        g_span = 1 << 20;
        g_hostPtr = nullptr;
        _aclsolver_handle st;
        aclsolverHandle_t h = &st;
        int n = (mode == 3) ? 2 : 0;
        int lda = (mode == 3) ? 2 : 1;
        C** list = (mode == 2) ? g_list : nullptr;
        if (mode == 1) g_unbound = 1;
        if (mode == 2) g_hostPtr = g_list;
        aclsolverStatus_t rc = aclsolverCpotrfBatched(
            h, ACLSOLVER_FILL_MODE_UPPER, n, list, lda, g_info, 2);
        std::printf("RESULT %d %d %d %d %d %d\n",
                    mode, int(rc), g_info[0], g_writes, g_kernels, g_allocs);
    }
}
"""

EXPECTED = {
    0: "0 0 1 1 0",
    1: "3 0 1 0 0",
    2: "0 0 1 1 0",
    3: "3 -3 1 0 0",
}


@pytest.fixture(scope="module")
def cpotrf_empty_n_results(tmp_path_factory):
    """Compile cpotrf_batched onto shared ACL stub and run four scenarios."""
    return run_entry_scenarios(
        tmp_path_factory.mktemp("cpotrf_batched_empty_n"),
        EMPTY_N_DRIVER,
        ("cpotrf_batched/arch35/cpotrf_batched.cpp",),
        4,
    )


@pytest.mark.parametrize("mode", range(4))
def test_cpotrf_batched_empty_n_contract(cpotrf_empty_n_results, mode):
    """Verify n == 0 permits null array while preserving stream guards."""
    assert cpotrf_empty_n_results.get(mode) == EXPECTED.get(mode)
