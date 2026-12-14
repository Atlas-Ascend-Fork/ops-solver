# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared legacy input construction for the batched inverse suites (cgetri_batched / cmatinv_batched).

两个批量求逆声明套件复现同一段存量 ``data/gen_data.py`` 构造：seed 42 下取两个
``randn(batch, n, n).astype(float32)`` 充当实部与虚部，逐 batch、逐行把对角元抬到
该行其余元素模之和以上（复数对角占优）；RNG 消耗次序与旧脚本一致，保证设备消费的
字节与迁移前完全相同。生成器收敛为单一来源（对齐 cholesky 家族 fixtures 共享模块
口径），各套件 golden.py 只保留声明入口包装与套件自述。
"""

import numpy as np

STORAGE_DTYPE = "complex64"
# 旧 gen_data.py 的固定种子：设备侧行为对齐的前提，勿随意改动。
LEGACY_SEED = 42


def gen_batched_inverse_inputs(case):
    """Reproduce the legacy batched diagonally-dominant complex matrices byte for byte."""
    n = case["n"]
    batch = case["batchSize"]
    state = np.random.RandomState(LEGACY_SEED)
    a_real = state.randn(batch, n, n).astype(np.float32)
    a_imag = state.randn(batch, n, n).astype(np.float32)
    a = a_real + 1j * a_imag
    for b in range(batch):
        for i in range(n):
            row_sum = np.sum(np.abs(a[b, i, :])) - np.abs(a[b, i, i])
            a[b, i, i] = (row_sum + state.rand() * 10) * (1 + 1j)
    return {"A": np.ascontiguousarray(a.astype(np.complex64))}
