# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-side data construction for the declared sgetri smoke suite.

复现旧 ``data/gen_data.py`` 的输入构造：seed 42 下取 ``randn(n, n).astype(float32)``，
打乱行序后逐行把对角元抬到该行其余元素绝对值之和以上（实数对角占优）。RNG 消耗次序
（randn、shuffle、n 次 rand）与旧脚本逐一对应，保证设备消费的字节与迁移前一致。

判据为 A@Ainv≈I 的后向自校验（``inverse_residual``，与存量
``verify_utils.verify_inverse`` 同源）：sgetri 的旧 gen_data 不产出 golden 参考文件，
verify 只读 input 与 output 两份文件互校。
"""

import numpy as np

STORAGE_DTYPE = "float32"
# 旧 gen_data.py 的固定种子：设备侧行为对齐的前提，勿随意改动。
LEGACY_SEED = 42


def gen_inputs(case, rng):
    """Reproduce the legacy diagonally-dominant real matrix byte for byte.

    ``rng`` 由框架按用例 seed 构造；本算子的历史数据固定使用 seed 42，故忽略入参，
    与 cgetri 声明式套件保持同一「复现存量构造」口径。
    """
    n = case["n"]
    state = np.random.RandomState(LEGACY_SEED)
    a = state.randn(n, n).astype(np.float32)
    state.shuffle(a)
    for i in range(n):
        row_sum = np.sum(np.abs(a[i, :])) - np.abs(a[i, i])
        a[i, i] = row_sum + state.rand() * 10
    return {"A": np.ascontiguousarray(a)}


def golden(case, inputs):
    """No CPU reference: the inverse verdict is backward (device output re-multiplies A)."""
    return {}
