# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-side data construction for the declared sgetri_batched smoke suite.

本套件驱动 aclsolverSgetriBatched（实数 getrf 分解家族的批量求逆入口）。输入构造
不在本文件重复展开：与批量求逆家族共用单一来源生成器
``tests/utils/batched_inverse_fixture.py``（seed 42 实数对角占优，与单矩阵
``tests/sgetri/st/golden.py`` 同族口径）。声明用例的输入是原矩阵 A：测试二进制
（``--files`` 模式）先在设备上逐 batch 做 Sgetrf，再调用 SgetriBatched。判据为每个
batch 满足 A[b]@Ainv[b]≈I 的后向自校验（``inverse_residual``，与复数孪生
cgetri_batched 同源，含整块全零逆输出的硬失败）；设备内部自检（basic 模式的奇异
矩阵、极小尺寸、行间隙守卫等）不受迁移影响，build.sh/smoke_suite.sh 保留无参数
二次执行。
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))
from batched_inverse_fixture import gen_real_batched_inverse_inputs  # noqa: E402


def gen_inputs(case, rng):
    """Delegate to the shared batched inverse generator (rng ignored: seed 42 by convention)."""
    return gen_real_batched_inverse_inputs(case)


def golden(case, inputs):
    """No CPU reference: the batched inverse verdict is backward (per-block A@Ainv)."""
    return {}
