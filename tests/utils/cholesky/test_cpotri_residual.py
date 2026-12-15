# Copyright (c) 2026 Xztxzt.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression for the complex POTRI residual and the POTRF factor diagonal."""

import numpy as np
import pytest
from scipy.linalg import lapack

from fixtures import lapack_ratio, verify_residuals


def hermitian_matrix_and_factor(order, upper):
    """Build a well-conditioned Hermitian matrix and its LAPACK Cholesky factor."""
    rng = np.random.default_rng(order)
    z = rng.normal(size=(order, order)) + 1j * rng.normal(size=(order, order))
    a = (z.conj().T @ z + order * np.eye(order)).astype(np.complex64)
    factor, info = lapack.cpotrf(a, lower=not upper)
    assert info == 0
    return a[None], factor


@pytest.mark.parametrize("upper", [False, True])
def test_inverse_residual_keeps_imaginary_diagonal(upper):
    identity = np.eye(2, dtype=np.complex64)[None]
    cpu = lapack_ratio("cpotri", identity, identity, None, upper)
    result = identity.copy()
    result[0, 0, 0] += 2j
    ratio = lapack_ratio("cpotri", identity, result, None, upper)

    assert cpu[0] == 0
    with pytest.raises(RuntimeError, match="LAPACK residual"):
        verify_residuals("cpotri", [{"case": 0, "cpu_ratio": cpu, "ratio": ratio}])


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("kind", ["sign", "phase"])
def test_factor_residual_rejects_rotated_diagonal(upper, kind):
    # issue #546：L·Lᴴ == A 对整体变号或整体旋转相位后的因子同样成立，仅看残差会放行；
    # 判据须要求因子对角元有限、实部为正、虚部为 0
    a, factor = hermitian_matrix_and_factor(6, upper)
    cpu = lapack_ratio("cpotrf", a, factor[None], None, upper)
    rotated = -factor if kind == "sign" else factor * np.complex64(np.exp(0.7j))
    ratio = lapack_ratio("cpotrf", a, rotated[None], None, upper)

    assert np.isfinite(cpu[0]) and cpu[0] > 0
    verify_residuals("cpotrf", [{"case": 0, "cpu_ratio": cpu, "ratio": cpu}])
    assert np.isinf(ratio[0])
    with pytest.raises(RuntimeError, match="LAPACK residual"):
        verify_residuals("cpotrf", [{"case": 0, "cpu_ratio": cpu, "ratio": ratio}])
