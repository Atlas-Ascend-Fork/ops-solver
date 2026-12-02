# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""getrf 系 verify 的 gemm（L@U）与原逐元素实现的等价性（#781）。"""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test" / "utils"))


def reference_entry(a, i, j):
    """逐元素三重循环实现中 (i, j) 的累加项，k 的累加次序与 master 完全一致。"""
    total = a.dtype.type(0)
    for k in range(min(i, j) + 1):
        if k == i:
            total += 1.0 * a[k, j]
        else:
            total += a[i, k] * a[k, j]
    return total


def reference_gemm(a):
    """master 上逐元素三重循环实现的等价拆分，作为 BLAS 版的逐字等价基准。"""
    m, n = a.shape
    b = np.zeros((m, n), dtype=a.dtype)
    for i in range(m):
        for j in range(n):
            b[i, j] = reference_entry(a, i, j)
    return b


def sample(shape, complex_values):
    rng = np.random.default_rng(3)
    real = rng.standard_normal(shape)
    if complex_values:
        return (real + 1j * rng.standard_normal(shape)).astype(np.complex64) * 0.5
    return real.astype(np.float32) * 0.5


@pytest.mark.parametrize("shape", [(17, 23), (23, 17), (32, 32), (65, 65)])
@pytest.mark.parametrize(
    "operator,complex_values", [("cgetrf", True), ("sgetrf", False)]
)
def test_gemm_matches_elementwise_reference(operator, complex_values, shape):
    module = runpy.run_path(str(ROOT / "test" / operator / "data/verify_result.py"))
    a = sample(shape, complex_values)
    expected = reference_gemm(a)
    actual = module["gemm"](a)
    assert actual.dtype == expected.dtype
    # 求和次序不同带来的 float32/complex64 舍入差异，远低于 verify 的 eps=1e-3
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_cgetrf_large_finite_reference_rejects_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "test/cgetrf/data"
    for name in ("input", "output"):
        (data / name).mkdir(parents=True)
    reference = np.array([3e38 + 3e38j], dtype=np.complex64)
    reference.tofile(data / "input/A_gm.bin")
    np.array([1], dtype=np.uint32).tofile(data / "output/W_gm.bin")
    module = runpy.run_path(str(ROOT / "test/cgetrf/data/verify_result.py"))
    monkeypatch.setattr(sys, "argv", ["verify_result.py", "1", "1"])
    reference.tofile(data / "output/A_gm.bin")
    assert module["main"]()
    np.zeros_like(reference).tofile(data / "output/A_gm.bin")
    assert not module["main"]()
