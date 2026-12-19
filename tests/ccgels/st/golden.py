# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CCgels declared inputs: full-rank square and overdetermined systems."""

import numpy as np


def gen_inputs(case, rng):
    m, n, nrhs = int(case["m"]), int(case["n"]), int(case["nrhs"])
    a = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    b = rng.standard_normal((m, nrhs)) + 1j * rng.standard_normal((m, nrhs))
    return {
        "A": np.ascontiguousarray(a, dtype=np.complex64),
        "B": np.ascontiguousarray(b, dtype=np.complex64),
    }


def golden(case, inputs):
    del case, inputs
    return {}
