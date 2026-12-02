# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""getrf 系 verify：gemm 等价性（#781）；主元置换、共享比对与失配明细（#853）。"""

import logging
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "test" / "utils"))

import getrf_verify_utils as shared  # noqa: E402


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


OPERATORS = (("cgetrf", np.complex64), ("sgetrf", np.float32))


def lu_fixture(rng, dtype, m, n):
    """构造 PA = L@U 的夹具：返回 A、乘积 L@U、打包 LU 与 1-based 主元。"""
    k = min(m, n)
    lower = rng.standard_normal((m, k)).astype(dtype) * 0.1
    upper = rng.standard_normal((k, n)).astype(dtype)
    if dtype == np.complex64:
        lower = lower + 1j * rng.standard_normal((m, k)).astype(dtype) * 0.1
        upper = upper + 1j * rng.standard_normal((k, n)).astype(dtype)
    rows = np.arange(k)
    lower = np.tril(lower, -1)
    lower[rows, rows] = 1.0
    upper = np.triu(upper)
    upper[rows, rows] = 1.0 + np.abs(upper[rows, rows])
    permutation = np.arange(m)
    pivots = np.empty(k, dtype=np.uint32)
    for i in range(k):
        pivot = int(rng.integers(i + 1, m + 1))
        pivots[i] = pivot
        permutation[[i, pivot - 1]] = permutation[[pivot - 1, i]]
    product = lower @ upper
    a = np.empty_like(product)
    a[permutation] = product
    packed = np.zeros((m, n), dtype=dtype)
    packed[:, :k] = np.tril(lower, -1)
    packed[:k, :] += upper
    return a, product, packed, pivots


def write_lu_fixture(directory, operator, a, packed, pivots):
    """按 verify 的 cwd 相对布局写出 input/A_gm.bin、output/A_gm.bin 与 W_gm.bin。"""
    target = directory / "test" / operator / "data"
    (target / "input").mkdir(parents=True)
    (target / "output").mkdir()
    a.tofile(target / "input/A_gm.bin")
    packed.tofile(target / "output/A_gm.bin")
    pivots.tofile(target / "output/W_gm.bin")


def run_verify(operator, m, n, directory):
    """以 directory 为 cwd 运行 verify。"""
    script = ROOT / "test" / operator / "data/verify_result.py"
    command = [sys.executable, str(script), str(m), str(n)]
    return subprocess.run(
        command,
        cwd=directory,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("operator,dtype", OPERATORS)
@pytest.mark.parametrize("shape", [(8, 8), (12, 5), (5, 12)])
def test_pivoted_product_passes_and_unpermuted_fails(tmp_path, operator, dtype, shape):
    """PA = L@U 判过；把未经主元重排的 L@U 当作 A 输入则置换后不匹配，判败。"""
    rng = np.random.default_rng(21)
    a, product, packed, pivots = lu_fixture(rng, dtype, *shape)
    m, n = shape
    write_lu_fixture(tmp_path, operator, a, packed, pivots)
    passed = run_verify(operator, m, n, tmp_path)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert "Wrong Indices: 0" in passed.stdout
    bad = tmp_path / "bad"
    write_lu_fixture(bad, operator, product, packed, pivots)
    failed = run_verify(operator, m, n, bad)
    assert failed.returncode == 1, failed.stdout + failed.stderr


@pytest.mark.parametrize("operator,dtype", OPERATORS)
def test_invalid_pivot_reports_first_offending_index(tmp_path, operator, dtype):
    """越界主元在首个越界下标处以 ValueError 报告并退出 1。"""
    rng = np.random.default_rng(5)
    _, _, packed, pivots = lu_fixture(rng, dtype, 6, 6)
    pivots[1] = 1
    write_lu_fixture(tmp_path, operator, np.eye(6, dtype=dtype), packed, pivots)
    run = run_verify(operator, 6, 6, tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "invalid pivot at index 1: 1, expected [2, 6]" in run.stdout + run.stderr


@pytest.mark.parametrize("operator,dtype", OPERATORS)
def test_mismatch_details_keep_loop_order_and_cap(tmp_path, operator, dtype):
    """全部 64 个元素失配：明细恰好 32 条、按 j 外层 i 内层排序，无告警。"""
    rng = np.random.default_rng(9)
    a, _, _, pivots = lu_fixture(rng, dtype, 8, 8)
    write_lu_fixture(tmp_path, operator, a, np.zeros((8, 8), dtype=dtype), pivots)
    run = run_verify(operator, 8, 8, tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    listed = re.findall(r"^index: (\d+), (\d+),", run.stdout, re.M)
    assert len(listed) == 32
    assert listed[:9] == [
        ("0", "0"),
        ("1", "0"),
        ("2", "0"),
        ("3", "0"),
        ("4", "0"),
        ("5", "0"),
        ("6", "0"),
        ("7", "0"),
        ("0", "1"),
    ]
    assert "Wrong Indices: 64, ratio: 1.0000" in run.stdout
    assert "RuntimeWarning" not in run.stdout + run.stderr


def test_error_ratio_zero_reference_falls_back_to_absolute_error():
    """参考为 0 的位置退化为绝对误差，其余为相对误差，且无告警（#703）。"""
    reference = np.array([[0.0, 2.0, -4.0]], dtype=np.float32)
    actual = np.array([[0.5, 1.0, -2.0]], dtype=np.float32)
    with np.errstate(all="raise"):
        ratio = shared.error_ratio(reference, actual)
    np.testing.assert_allclose(ratio, [[0.5, 0.5, 0.5]])


def test_report_mismatches_orders_capped_and_returns_total(caplog):
    """全部 64 个元素失配：明细恰好 32 条、按 j 外层 i 内层排序，无告警。"""
    reference = np.ones((8, 8), dtype=np.float32)
    actual = np.zeros((8, 8), dtype=np.float32)
    with caplog.at_level(logging.INFO):
        total = shared.report_mismatches(reference, actual, 1e-3, shared.format_real)
    lines = [record.getMessage() for record in caplog.records]
    assert total == 64
    assert len(lines) == 32
    assert lines[0] == "index: 0, 0, golden: 1.0000, actual: 0.0000, ratio: 1.0000"
    assert lines[8] == "index: 0, 1, golden: 1.0000, actual: 0.0000, ratio: 1.0000"


def test_both_verify_scripts_use_the_shared_helper():
    """cgetrf 与 sgetrf 的 verify 均取用 getrf_verify_utils 的比对口径。"""
    for operator in ("cgetrf", "sgetrf"):
        module = runpy.run_path(str(ROOT / "test" / operator / "data/verify_result.py"))
        assert module["report_mismatches"] is shared.report_mismatches
        assert (
            "error_ratio" not in module or module["error_ratio"] is shared.error_ratio
        )
