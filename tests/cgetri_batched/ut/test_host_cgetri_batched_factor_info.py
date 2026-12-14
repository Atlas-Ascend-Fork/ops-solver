# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CgetriBatched must check each Cgetrf result before running inversion."""

import os
import subprocess

import pytest

from common.lu_cli_program import build_program


@pytest.mark.parametrize("factor_info", [0, 1])
def test_cgetri_batched_checks_factorization_before_inversion(tmp_path, factor_info):
    binary = build_program(tmp_path, "cgetri_batched")
    # cgetri_batched 已迁声明式框架，RunBatched 经 DataDirectory 读写 assets/data/。
    data = tmp_path / "tests/cgetri_batched/assets/data"
    (data / "input").mkdir(parents=True)
    (data / "output").mkdir()
    (data / "input/A_gm.bin").write_bytes(bytes(16))
    result = subprocess.run(
        [str(binary), "0", "1", "2"],
        cwd=tmp_path,
        env=dict(os.environ, SOLVER_LU_FACTOR_INFO=str(factor_info)),
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == factor_info, output
    assert ("batch inversion reached" in output) == (factor_info == 0), output
    assert ("nonzero Device info from Cgetrf" in output) == (factor_info != 0), output
