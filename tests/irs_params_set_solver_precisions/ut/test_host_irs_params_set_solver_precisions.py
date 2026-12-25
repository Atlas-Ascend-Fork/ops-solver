# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import subprocess

pytest_plugins = ("common.irs_params.fixtures",)

API = "aclsolverDnIRSParamsSetSolverPrecisions"


def test_set_solver_precisions_c_header(check_irs_signature):
    check_irs_signature(API, "Params, aclsolverPrecType_t, aclsolverPrecType_t")


def test_irs_params_set_solver_precisions(irs_binary):
    subprocess.run([irs_binary], check=True)


def test_set_solver_precisions_environment(irs_binary, irs_environment):
    subprocess.run([irs_binary, irs_environment], check=True)


def test_set_solver_precisions_unsupported_build(irs_unsupported_binary):
    subprocess.run([irs_unsupported_binary], check=True)
