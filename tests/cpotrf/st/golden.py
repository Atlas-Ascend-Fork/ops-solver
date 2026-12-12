# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference for the cpotrf smoke suite (declared in cases.json).

cpotrf_test 一次运行先后做 uplo=U 与 uplo=L，分别写 ``output/U_gm.bin`` 与
``output/L_gm.bin``；本模块提供对应的 LAPACK 复数 Cholesky 因子（复数共轭转置）。
比对沿用存量 verify 的口径：阈值按参考因子最大模缩放，错配占比超 1e-4 判失败。
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.solver_smoke import matrices  # noqa: E402

STORAGE_DTYPE = "complex64"


def gen_inputs(case, rng):
    """Build the Hermitian positive-definite complex input the binary reads."""
    del rng
    return {
        "A": matrices.positive_definite(
            case["n"],
            case.get("seed", 0),
            STORAGE_DTYPE,
            case.get("shift", 1.0),
            owner=f"cpotrf/{case['name']}",
        )
    }


def golden(case, inputs):
    """Return the U/L factor references, keyed by the declared ``*_std.bin`` files."""
    matrix = inputs["A"]
    name = case["name"]
    lower = matrices.cholesky_factor(
        matrix, upper=False, dtype_name=STORAGE_DTYPE, owner=f"{name}.L"
    )
    return {
        "L_std.bin": lower,
        "U_std.bin": matrices.cholesky_factor(
            matrix, upper=True, dtype_name=STORAGE_DTYPE, owner=f"{name}.U"
        ),
    }
