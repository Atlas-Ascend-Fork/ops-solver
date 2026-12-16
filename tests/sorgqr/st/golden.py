# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""sorgqr 声明式冒烟数据：先 CPU geqrf 造合法 (v, tau)，判据 SQRT02，无需 golden 参考。"""

import numpy as np
from scipy.linalg import lapack


def gen_inputs(case, rng):
    """Generate Householder factors and tau by factorising a random m x n matrix.

    ``k``（消费的前 k 个反射子）可小于 n；geqrf 的完整 tau 只截取前 k 个，
    与 legacy ``MakeInput`` 一致（Geqr2 写 min(m, n) 个 tau，这里按 k 截断）。
    输出 A 为紧凑 m x n 因子矩阵（含上三角 R 与下梯形 v），行主序写文件；
    测试二进制读回后转列主序消费，与设备 ``aclsolverSorgqr`` 契约一致。
    """
    m = int(case["m"])
    n = int(case["n"])
    k = int(case["k"])
    a0 = rng.standard_normal((m, n), dtype=np.float32)
    qr, tau_full, _work, info = lapack.sgeqrf(np.asfortranarray(a0))
    if info != 0:
        raise ValueError(f"sorgqr golden: sgeqrf failed with info={info}")
    tau = np.ascontiguousarray(tau_full[:k], dtype=np.float32)
    return {"A": np.ascontiguousarray(qr, dtype=np.float32), "tau": tau}


def golden(case, inputs):
    """SQRT02 是后向判据（设备输出 Q 直接判正交性），不产出 CPU 参考文件。"""
    del case, inputs
    return {}
