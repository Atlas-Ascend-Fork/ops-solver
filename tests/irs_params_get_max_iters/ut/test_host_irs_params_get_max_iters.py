# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import subprocess

import pytest

pytest_plugins = ("common.irs_params.fixtures",)

API = "aclsolverDnIRSParamsGetMaxIters"


def test_get_max_iters_c_header(check_irs_signature):
    check_irs_signature(API, "Params, int*")


def test_irs_params_get_max_iters(irs_binary):
    subprocess.run([irs_binary], check=True)


def test_get_max_iters_environment(irs_binary, irs_environment):
    subprocess.run([irs_binary, irs_environment], check=True)


def test_get_max_iters_unsupported_build(irs_unsupported_binary):
    subprocess.run([irs_unsupported_binary], check=True)


@pytest.mark.parametrize(
    "case", ["pointer_error", "pointer_device", "pointer_unregistered"]
)
def test_get_max_iters_output_pointer(irs_binary, case):
    subprocess.run([irs_binary, case], check=True)
