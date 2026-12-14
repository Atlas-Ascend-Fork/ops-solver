# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-side data construction for the declared cgetri_batched smoke suite.

本套件驱动 aclsolverCgetriBatched（getrf 分解家族的批量复数求逆入口），声明用例
保留 legacy 默认尺寸（48x48 双矩阵、16x16 三矩阵，n<=32 走非分块路径）。输入构造
不在本文件重复展开：与 cmatinv_batched 套件共用批量求逆家族的单一来源生成器
``tests/utils/batched_inverse_fixture.py``（seed 42 复数对角占优，逐字节复现旧
``data/gen_data.py``）。判据为每个 batch 满足 A[b]@Ainv[b]≈I 的后向自校验
（``inverse_residual``，与存量 ``verify_utils.verify_batched_inverse`` 同源，含整块
全零逆输出的硬失败）；旧 ``golden/Ainv_gm.bin`` 无任何消费者（verify 只读 input
与 output），属死产物，随迁移删除。
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))
from batched_inverse_fixture import gen_batched_inverse_inputs  # noqa: E402


def gen_inputs(case, rng):
    """Delegate to the shared legacy generator (rng ignored: seed 42 is fixed by history)."""
    return gen_batched_inverse_inputs(case)


def golden(case, inputs):
    """No CPU reference: the batched inverse verdict is backward (per-block A@Ainv)."""
    return {}
