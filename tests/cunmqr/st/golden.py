# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""cunmqr declared inputs: complex Householder A/tau and original C."""

import numpy as np
from scipy.linalg import lapack


def gen_inputs(case, rng):
    m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
    nq = m if case["side"] == "L" else n
    a = rng.standard_normal((nq, k)) + 1j * rng.standard_normal((nq, k))
    qr, tau, _work, info = lapack.cgeqrf(np.asfortranarray(a.astype(np.complex64)))
    if info != 0:
        raise ValueError(f"cunmqr golden: cgeqrf failed with info={info}")
    c = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    return {
        "A": np.ascontiguousarray(qr, dtype=np.complex64),
        "tau": np.ascontiguousarray(tau[:k], dtype=np.complex64),
        "C": np.ascontiguousarray(c, dtype=np.complex64),
    }


def golden(case, inputs):
    del case, inputs
    return {}
