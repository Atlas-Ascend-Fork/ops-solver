# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-side data construction for the declared cmatinv_batched smoke suite.

本套件驱动 aclsolverCmatinvBatched 的批量矩阵求逆入口，声明用例覆盖 legacy 默认
尺寸（3x3 双矩阵、16x16 双矩阵的直接批量阶数）。生成器、判据与 cgetri_batched
声明式套件同源：共享生成器为 ``tests/utils/batched_inverse_fixture.py``，判据为
每 batch 的 A[b]@Ainv[b]≈I（``inverse_residual``），本文件仅保留套件入口包装，
不再复述构造细节。
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))
from batched_inverse_fixture import gen_batched_inverse_inputs  # noqa: E402


def gen_inputs(case, rng):
    """框架传入的 rng 仅作占位；历史数据固定 seed 42，直接委托家族共享生成器。"""
    return gen_batched_inverse_inputs(case)


def golden(case, inputs):
    """No CPU reference: the direct batched inverse verdict is backward (per-block A@Ainv)."""
    return {}
