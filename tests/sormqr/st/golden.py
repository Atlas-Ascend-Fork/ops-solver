# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""sormqr 声明式冒烟数据：Householder 因子 A + tau + 原始 C，判据 SQRT03，无需 golden 参考。"""

import numpy as np
from scipy.linalg import lapack


def gen_inputs(case, rng):
    """Generate (A, tau) for op(Q) and the original C.

    op(Q) 的阶数 nq：side=L 时取 m，side=R 时取 n。A 为 nq x k 的紧凑因子矩阵
    （geqrf 输出：上三角 R + 下梯形 v），tau 长度 k。C 为 m x n 原始右操作数。
    与 legacy ``MakeInput`` 一致：先对 nq x k 随机矩阵做 geqrf 得到合法因子。
    """
    m = int(case["m"])
    n = int(case["n"])
    k = int(case["k"])
    side = case["side"]
    nq = m if side == "L" else n
    a0 = rng.standard_normal((nq, k), dtype=np.float32)
    qr, tau, _work, info = lapack.sgeqrf(np.asfortranarray(a0))
    if info != 0:
        raise ValueError(f"sormqr golden: sgeqrf failed with info={info}")
    c = rng.standard_normal((m, n), dtype=np.float32)
    return {
        "A": np.ascontiguousarray(qr, dtype=np.float32),
        "tau": np.ascontiguousarray(tau[:k], dtype=np.float32),
        "C": np.ascontiguousarray(c),
    }


def golden(case, inputs):
    """SQRT03 是后向判据（op2 由测试二进制内设备 sorgqr 的显式 Q 相乘），不产出 CPU 参考文件。"""
    del case, inputs
    return {}
