# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CCgesv declared inputs: well-conditioned square complex systems."""

import numpy as np


def gen_inputs(case, rng):
    n, nrhs = int(case["n"]), int(case["nrhs"])
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    # A dominant diagonal keeps every declared system comfortably solvable in single precision.
    a += n * np.eye(n, dtype=np.complex64)
    b = rng.standard_normal((n, nrhs)) + 1j * rng.standard_normal((n, nrhs))
    return {
        "A": np.ascontiguousarray(a, dtype=np.complex64),
        "B": np.ascontiguousarray(b, dtype=np.complex64),
    }


def golden(case, inputs):
    del case, inputs
    return {}
