# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference for the sgetrs smoke suite (declared in cases.json).

复现旧 data/gen_data.py 的构造：seed=149 的整数矩阵经对角占优调整、行打乱、
随机右端项，scipy.linalg.lu_factor 得 LU 分解，逐 trans 档 lu_solve 生成参考解。
比对沿用旧 verify 的口径：rtol≈1e-3、mismatch_rate=1e-4（EPS / ERROR_TOL）。
"""

import numpy as np
import scipy.linalg

STORAGE_DTYPE = "float32"
TRANS_LIST = (0, 1)


def gen_inputs(case, rng):
    """Reproduce the legacy diagonal-dominant input construction exactly."""
    n = case["n"]
    nrhs = case["nrhs"]
    # 旧 gen_data.py 固定 seed=149；框架传入的 rng 不用于此算子
    state = np.random.RandomState(149)
    a = state.randint(1, 11, size=(n, n)).astype(np.float32)
    for i in range(n):
        row_sum = np.sum(np.abs(a[i, :])) - np.abs(a[i, i])
        a[i, i] = row_sum + state.rand() * 10
    state.shuffle(a)
    b = state.randn(n, nrhs).astype(np.float32)
    lu, piv = scipy.linalg.lu_factor(a)
    return {
        "A": lu.astype(np.float32),
        "B": b,
        "W": (piv + 1).astype(np.int32),
    }


def golden(case, inputs):
    """Return per-trans references keyed by the declared golden file names."""
    lu = inputs["A"]
    b = inputs["B"]
    piv = inputs["W"].astype(np.int64) - 1
    refs = {}
    for trans in TRANS_LIST:
        x = scipy.linalg.lu_solve((lu, piv), b, trans=trans).astype(np.float32)
        name = "X_std.bin" if trans == 0 else f"X_trans{trans}_std.bin"
        refs[name] = x
    return refs
