# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-side data construction for the declared cgetri smoke suite.

复现旧 ``data/gen_data.py`` 的输入构造：seed 42 下先后取两个 ``randn(n, n).astype(float32)``
充当实部与虚部，组合成 complex64 后打乱行序，再把每一行的对角元抬到该行其余元素模之和
以上（复数对角占优，``(row_sum + rand * 10) * (1 + 1j)``）。RNG 消耗次序（randn、randn、
shuffle、n 次 rand）与旧脚本逐一对应，保证设备消费的字节与迁移前一致。

cgetri 是求逆算子：判据为 A@Ainv≈I 的后向自校验（``inverse_residual``，与存量
``verify_utils.verify_inverse`` 同源），不产出任何 golden 参考文件——旧
``golden/Ainv_gm.bin`` 无消费者，属死产物（对齐 cgetri 清理口径）。
"""

import numpy as np

STORAGE_DTYPE = "complex64"
# 旧 gen_data.py 的固定种子：设备侧行为对齐的前提，勿随意改动。
LEGACY_SEED = 42


def gen_inputs(case, rng):
    """Reproduce the legacy diagonally-dominant complex matrix byte for byte.

    ``rng`` 由框架按用例 seed 构造；本算子的历史数据固定使用 seed 42，故忽略入参，
    与 sgetrs/cgetrs/cgetrf 的声明式套件保持同一「复现存量构造」口径。
    """
    n = case["m"]
    state = np.random.RandomState(LEGACY_SEED)
    a_real = state.randn(n, n).astype(np.float32)
    a_imag = state.randn(n, n).astype(np.float32)
    a = a_real + 1j * a_imag
    state.shuffle(a)
    for i in range(n):
        row_sum = np.sum(np.abs(a[i, :])) - np.abs(a[i, i])
        a[i, i] = (row_sum + state.rand() * 10) * (1 + 1j)
    return {"A": np.ascontiguousarray(a.astype(np.complex64))}


def golden(case, inputs):
    """No CPU reference: the inverse verdict is backward (device output re-multiplies A)."""
    return {}
