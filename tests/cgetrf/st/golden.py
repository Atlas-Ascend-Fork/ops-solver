# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-side data construction for the declared cgetrf smoke suite.

复现旧 ``data/gen_data.py`` 的输入构造：``np.random.seed(149)`` 后取
``randint(1, 11, (m, 2n)).astype(float32)`` 直接落盘。测试二进制按 complex64 读回
同一份字节，即第 2j / 2j+1 个整数分别充当实部与虚部，因此这里把该 float32 数组按
每两个元素重新解释为 complex64，保证设备消费的字节与迁移前完全一致。

cgetrf 是分解类算子：LU 主元序列由实现决定，无法与 CPU 分解逐元素对齐，故判据为
后向（``lu_residual`` / ``pivot``，见 cases.json 的 accuracy 声明），本模块不需要
产出 golden 参考文件。
"""

import numpy as np

STORAGE_DTYPE = "complex64"
# 旧 gen_data.py 的固定种子：设备侧行为对齐的前提，勿随意改动。
LEGACY_SEED = 149


def gen_inputs(case, rng):
    """Reproduce the legacy integer-matrix input byte for byte.

    ``rng`` 由框架按用例 seed 构造；本算子的历史数据固定使用 seed 149，故忽略入参，
    与 sgetrs/cgetrs 的声明式套件保持同一「复现存量构造」口径。
    """
    m = case["m"]
    n = case["n"]
    state = np.random.RandomState(LEGACY_SEED)
    values = state.randint(1, 11, size=(m, n * 2)).astype(np.float32)
    # 两个相邻 float32 = 一个 complex64（实部、虚部），字节序与小端布局一致。
    matrix = values.view(np.complex64)
    return {"A": np.ascontiguousarray(matrix)}


def golden(case, inputs):
    """No CPU reference: the LU verdict is backward (device pivots reconstruct P·A)."""
    return {}
