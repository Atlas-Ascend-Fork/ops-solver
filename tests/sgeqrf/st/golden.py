# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""sgeqrf 声明式冒烟数据：实数矩阵，SQRT01 后向判据，无需 golden 参考文件。"""

import numpy as np


def gen_inputs(case, rng):
    """Generate a real matrix A with a fixed per-case seed.

    输入落在 operator 契约的 FP32 有效窗口内（与 basic 的 ``[-5, 5]`` 同量级）。
    ``zero_ratio`` 允许注入零列；至少保留一列非零，避免 SQRT01 分母为 0 而侥幸判过。
    """
    m = int(case["m"])
    n = int(case["n"])
    zero_ratio = float(case.get("zero_ratio", 0.0))
    a = rng.standard_normal((m, n), dtype=np.float32)
    if zero_ratio > 0.0:
        count = min(max(1, int(round(n * zero_ratio))), n - 1)
        cols = np.random.RandomState(int(case.get("seed", 0))).choice(
            n, size=count, replace=False
        )
        a[:, cols] = np.float32(0.0)
    return {"A": np.ascontiguousarray(a)}


def golden(case, inputs):
    """SQRT01 是后向判据（Q 由设备因子与 tau 重建），不产出 CPU 参考文件。"""
    del case, inputs
    return {}
