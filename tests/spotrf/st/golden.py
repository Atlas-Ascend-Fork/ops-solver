# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU reference for the spotrf smoke suite (declared in cases.json).

判据是用设备因子重建 ``L·Lᵀ`` 的后向残差（cases.json 的 ``cholesky-residual``），
因此这里只提供输入构造；不产出逐元素参考文件。
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.solver_smoke import matrices  # noqa: E402

STORAGE_DTYPE = "float32"
# Manual samples use the same A_gm.bin paths as the smoke cases.
ISOLATE_SMOKE_DATA = True


def gen_inputs(case, rng):
    """Build the positive-definite input the spotrf test binary reads."""
    del rng  # 种子由矩阵构造器内部按 case 派生，保证同声明同数据。
    return {
        "A": matrices.positive_definite(
            case["n"],
            case.get("seed", 0),
            STORAGE_DTYPE,
            owner=f"spotrf/{case['name']}",
        )
    }


def golden(case, inputs):
    """No elementwise reference: the residual gate compares against the input."""
    del case, inputs
    return {}
