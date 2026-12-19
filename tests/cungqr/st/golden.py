# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""cungqr declared inputs: legal complex Householder factors and tau."""

import numpy as np
from scipy.linalg import lapack


def gen_inputs(case, rng):
    m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
    if k == 0:
        identity = np.eye(m, n, dtype=np.complex64)
        return {"A": np.ascontiguousarray(identity), "tau": np.empty(0, np.complex64)}
    a = rng.standard_normal((m, max(k, n))) + 1j * rng.standard_normal((m, max(k, n)))
    qr, tau, _work, info = lapack.cgeqrf(np.asfortranarray(a.astype(np.complex64)))
    if info != 0:
        raise ValueError(f"cungqr golden: cgeqrf failed with info={info}")
    return {
        "A": np.ascontiguousarray(qr[:, :n], dtype=np.complex64),
        "tau": np.ascontiguousarray(tau[:k], dtype=np.complex64),
    }


def golden(case, inputs):
    del case, inputs
    return {}
