# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run actual Solver CLIs on Host fixtures, never pretend to produce NPU output."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

from lu_verify_utils import solve_lu

ROOT = Path(__file__).resolve().parents[2]


OPERATORS = (
    "sgetrf",
    "cgetrf",
    "sgetri",
    "cgetri",
    "cgetri_batched",
    "cmatinv_batched",
)
CASES = (
    "identity",
    "valid_diagonal",
    "finite_outlier",
    "finite_large_error",
    "nan_output",
    "inf_output",
    "nan_input",
    "inf_input",
    "finite_overflow_product",
)


def make_inputs(operator):
    # Explicit finite Host fixtures, never claimed device kernel outputs.
    dtype = np.float32 if operator.startswith("s") else np.complex64
    batched = operator.endswith("batched")
    n, batch = (32, 512) if batched else (128, 1)
    a = np.repeat(np.eye(n, dtype=dtype)[np.newaxis, :, :], batch, axis=0)
    return a, a.copy(), n, batch


def apply_case(case, a, output, lu):
    if case == "valid_diagonal":
        a *= 2
        output *= 2 if lu else 0.5
    elif case == "finite_outlier":
        output[0, -1, -1] = 1.1
    elif case == "finite_large_error":
        output.fill(0)
    elif case in ("nan_output", "inf_output"):
        output[0, -1, -1] = float("nan" if case == "nan_output" else "inf")
    elif case in ("nan_input", "inf_input"):
        a[0, -1, -1] = float("nan" if case == "nan_input" else "inf")
    elif case == "finite_overflow_product":
        if lu:
            # Nonsingular A corner; deliberately invalid finite factors overflow.
            for matrix in (a, output):
                matrix[0, -1, 0] = 1e30
                matrix[0, 0, -1] = 1e30
        else:
            a[0, -1, -1] = 1e30
            output[0, -1, -1] = 1e30


def write_inputs(operator, a, output, directory):
    target = directory / "test" / operator / "data"
    (target / "input").mkdir(parents=True)
    (target / "output").mkdir()
    a.tofile(target / "input/A_gm.bin")
    output_file = "Ainv_gm.bin" if operator.endswith("batched") else "A_gm.bin"
    output.tofile(target / "output" / output_file)
    if operator.endswith("getrf"):
        np.arange(1, a.shape[-1] + 1, dtype=np.uint32).tofile(
            target / "output/W_gm.bin"
        )


def run_comparison(operator, n, batch, directory):
    # 参数序与 #377 修正后的 verify 脚本对齐：(n, batchSize)——此前按 (batch, n)
    # 传参使两个 batched 算子的 18 个用例因 reshape 崩溃全红（issue #447）。
    arguments = (
        [str(n), str(n)]
        if operator.endswith("getrf")
        else [str(n), str(batch)]
        if operator.endswith("batched")
        else [str(n)]
    )
    script = ROOT / "test" / operator / "data/verify_result.py"
    # cgetri 的数据定位已对齐全仓 cwd 相对路径契约（issue #448），不再需要
    # 按 __file__ 特例拷贝整套模块到临时目录。
    command = [sys.executable, str(script), *arguments]
    return subprocess.run(
        command,
        cwd=directory,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("operator", ("cgetri_batched", "cmatinv_batched"))
def test_exact_batched_inverse_with_cancellation(operator, tmp_path):
    n = 8192
    a = np.array([[[n, n - 1], [n + 1, n]]], dtype=np.complex64)
    inverse = np.array([[[n, 1 - n], [-1 - n, n]]], dtype=np.complex64)
    write_inputs(operator, a, inverse, tmp_path)
    assert run_comparison(operator, 2, 1, tmp_path).returncode == 0


@pytest.mark.parametrize("operator", ("cgetri_batched", "cmatinv_batched"))
@pytest.mark.parametrize("missing_inverse", (False, True))
def test_batched_inverse_cannot_hide_zero_slot(operator, missing_inverse, tmp_path):
    batch = 10_000
    a = np.ones((batch, 1, 1), dtype=np.complex64)
    output = a.copy()
    if missing_inverse:
        output[-1] = 0

    write_inputs(operator, a, output, tmp_path)
    run = run_comparison(operator, 1, batch, tmp_path)

    assert run.returncode == int(missing_inverse), run.stdout + run.stderr
    if missing_inverse:
        assert "batch 9999: zero inverse output" in run.stdout + run.stderr


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("case", CASES)
def test_nonfinite_accuracy_is_not_a_tolerated_error(operator, case, tmp_path):
    a, output, n, batch = make_inputs(operator)
    apply_case(case, a, output, operator.endswith("getrf"))
    write_inputs(operator, a, output, tmp_path)
    run = run_comparison(operator, n, batch, tmp_path)
    # Preserve the existing 1e-4 finite mismatch allowance and rejection.
    valid = case in ("identity", "valid_diagonal", "finite_outlier")
    expected = 0 if valid else 1
    assert run.returncode == expected, run.stdout + run.stderr
    assert ("[Success]" if valid else "[Failed]") in run.stdout + run.stderr


@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("steps", (0, 1, 32, 64))
def test_qr_ulp_cli_keeps_a_finite_hard_limit(sign, steps, tmp_path):
    """Use controlled finite QR files; no device output is produced by this test."""
    n = 16
    maximum = np.float32(np.finfo(np.float32).max * sign)
    a = np.eye(n, dtype=np.complex64) * maximum
    result = a.copy()
    changed = maximum
    for _ in range(steps):
        changed = np.nextafter(changed, np.float32(0))
    result[0, 0] = changed
    data = tmp_path / "test/cgeqrf/data"
    (data / "input").mkdir(parents=True)
    (data / "output").mkdir()
    a.T.tofile(data / "input/A_gm.bin")
    result.T.tofile(data / "output/R_gm.bin")
    np.zeros(n, dtype=np.complex64).tofile(data / "output/tau.bin")
    # Q is exactly the identity (zero tau); A has condition number one.
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "test/cgeqrf/data/verify_result.py"),
            str(n),
            str(n),
        ],
        cwd=tmp_path,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )
    valid = steps <= 32
    assert run.returncode == (0 if valid else 1), run.stdout + run.stderr
    assert ("[Success]" if valid else "[Failed]") in run.stdout + run.stderr


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        (np.finfo(np.float32).max, np.ldexp(1.0, 104)),
        (-np.finfo(np.float32).max, np.ldexp(1.0, 104)),
        (1.0, np.ldexp(1.0, -23)),
        (-1.0, np.ldexp(1.0, -23)),
        (0.0, np.ldexp(1.0, -149)),
    ),
)
def test_qr_ulp_spacing_matches_float32_grid(value, expected):
    module = runpy.run_path(str(ROOT / "test/cgeqrf/data/verify_result.py"))
    assert module["ulp_f32"](value) == expected


CGETRS_SCRIPT = (
    Path(__file__).resolve().parents[2] / "test/cgetrs/data/verify_result.py"
)
SGETRS_SCRIPT = (
    Path(__file__).resolve().parents[2] / "test/sgetrs/data/verify_result.py"
)
CPOTRF_SCRIPT = (
    Path(__file__).resolve().parents[2] / "test/cpotrf/data/verify_result.py"
)


def identity_inputs(n=2, nrhs=1, dtype=np.complex64):
    lu = np.eye(n, dtype=dtype)
    rhs = np.ones((n, nrhs), dtype=dtype)
    return {
        "LU": lu,
        "B": rhs,
        "X": rhs.copy(),
        "piv": np.arange(1, n + 1, dtype=np.int32),
    }


def run_cli(directory, arrays, operator="cgetrs"):
    data = directory / f"test/{operator}/data"
    (data / "input").mkdir(parents=True, exist_ok=True)
    (data / "output").mkdir(exist_ok=True)
    for name, location in {
        "LU": "input/A_gm.bin",
        "B": "input/B_gm.bin",
        "X": "output/X_gm.bin",
        "piv": "input/W_gm.bin",
    }.items():
        if arrays.get(name) is not None:
            arrays[name].tofile(data / location)
    n = arrays["LU"].shape[0]
    nrhs = arrays["B"].shape[1]
    script = SGETRS_SCRIPT if operator == "sgetrs" else CGETRS_SCRIPT
    return subprocess.run(
        [sys.executable, str(script), str(n), str(nrhs)],
        cwd=directory,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("field", ("LU", "B", "X"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf"), float("-inf")))
def test_cgetrs_nonfinite_input_or_solution_is_rejected(tmp_path, field, bad):
    arrays = identity_inputs()
    arrays[field][0, 0] = bad
    run = run_cli(tmp_path, arrays)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout


@pytest.mark.parametrize("case", ("overflow", "zero_division"))
def test_cgetrs_nonfinite_reference_from_finite_arrays_is_rejected(tmp_path, case):
    arrays = identity_inputs()
    arrays["LU"][0, 0] = 1e-30 if case == "overflow" else 0
    arrays["B"][0, 0] = 1e30 if case == "overflow" else 0
    arrays["X"].fill(0)
    assert all(np.isfinite(value).all() for value in arrays.values())
    run = run_cli(tmp_path, arrays)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "Non-finite reference solution" in run.stdout
    assert "[Failed]" in run.stdout


@pytest.mark.parametrize(
    "case", ("identity", "zero_rhs", "complex", "small_error", "large_error", "pivot")
)
def test_cgetrs_finite_reference_preserves_accuracy_verdict(tmp_path, case):
    arrays = identity_inputs()
    if case == "zero_rhs":
        arrays["B"].fill(0)
        arrays["X"].fill(0)
    elif case == "complex":
        arrays["LU"] *= 2 + 1j
        arrays["B"] *= 2 + 1j
    elif case in ("small_error", "large_error"):
        arrays["X"][0, 0] += 5e-4 if case == "small_error" else 0.1
    elif case == "pivot":
        arrays["LU"] = np.array([[1, 1], [0, 2]], dtype=np.complex64)
        arrays["B"] = np.array([[4], [3]], dtype=np.complex64)
        arrays["X"] = np.array([[1], [2]], dtype=np.complex64)
        arrays["piv"] = np.array([2, 2], dtype=np.int32)
    run = run_cli(tmp_path, arrays)
    passed = case != "large_error"
    assert run.returncode == (0 if passed else 1), run.stdout + run.stderr
    assert ("[Success]" if passed else "[Failed]") in run.stdout


def test_cgetrs_existing_finite_mismatch_fraction_is_preserved(tmp_path):
    arrays = identity_inputs(128, 128)
    arrays["X"][0, 0] += 0.1
    run = run_cli(tmp_path, arrays)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout


@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_cgetrs_nonfinite_solution_is_not_diluted_by_mismatch_fraction(tmp_path, bad):
    arrays = identity_inputs(128, 128)
    arrays["X"][0, 0] = bad
    run = run_cli(tmp_path, arrays)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout


@pytest.mark.parametrize("field", ("LU", "B", "X"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf"), float("-inf")))
def test_sgetrs_nonfinite_input_or_solution_is_rejected(tmp_path, field, bad):
    arrays = identity_inputs(dtype=np.float32)
    arrays[field][0, 0] = bad
    run = run_cli(tmp_path, arrays, operator="sgetrs")
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout


@pytest.mark.parametrize("case", ("overflow", "zero_division"))
def test_sgetrs_nonfinite_reference_from_finite_arrays_is_rejected(tmp_path, case):
    arrays = identity_inputs(dtype=np.float32)
    arrays["LU"][0, 0] = 1e-30 if case == "overflow" else 0
    arrays["B"][0, 0] = 1e30 if case == "overflow" else 0
    arrays["X"].fill(0)
    assert all(np.isfinite(value).all() for value in arrays.values())
    run = run_cli(tmp_path, arrays, operator="sgetrs")
    assert run.returncode == 1, run.stdout + run.stderr
    assert "Non-finite reference solution" in run.stdout
    assert "[Failed]" in run.stdout


@pytest.mark.parametrize(
    "case", ("identity", "zero_rhs", "small_error", "large_error", "pivot")
)
def test_sgetrs_finite_reference_preserves_accuracy_verdict(tmp_path, case):
    arrays = identity_inputs(dtype=np.float32)
    if case == "zero_rhs":
        arrays["B"].fill(0)
        arrays["X"].fill(0)
    elif case in ("small_error", "large_error"):
        arrays["X"][0, 0] += 5e-4 if case == "small_error" else 0.1
    elif case == "pivot":
        arrays["LU"] = np.array([[1, 1], [0, 2]], dtype=np.float32)
        arrays["B"] = np.array([[4], [3]], dtype=np.float32)
        arrays["X"] = np.array([[1], [2]], dtype=np.float32)
        arrays["piv"] = np.array([2, 2], dtype=np.int32)
    run = run_cli(tmp_path, arrays, operator="sgetrs")
    passed = case != "large_error"
    assert run.returncode == (0 if passed else 1), run.stdout + run.stderr
    assert ("[Success]" if passed else "[Failed]") in run.stdout


def test_sgetrs_existing_finite_mismatch_fraction_is_preserved(tmp_path):
    arrays = identity_inputs(128, 128, dtype=np.float32)
    arrays["X"][0, 0] += 0.1
    run = run_cli(tmp_path, arrays, operator="sgetrs")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout


@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_sgetrs_nonfinite_solution_is_not_diluted_by_mismatch_fraction(tmp_path, bad):
    arrays = identity_inputs(128, 128, dtype=np.float32)
    arrays["X"][0, 0] = bad
    run = run_cli(tmp_path, arrays, operator="sgetrs")
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout


def write_cpotrf_matrix(path, matrix):
    np.stack((matrix.real, matrix.imag), axis=-1).astype(np.float32).tofile(path)


def run_cpotrf_cli(directory, upper, gm, std, n):
    data = directory / "test/cpotrf/data/output"
    data.mkdir(parents=True)
    clean = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    prefix, other = ("U", "L") if upper else ("L", "U")
    write_cpotrf_matrix(data / f"{prefix}_gm.bin", gm)
    write_cpotrf_matrix(data / f"{prefix}_std.bin", std)
    write_cpotrf_matrix(data / f"{other}_gm.bin", clean)
    write_cpotrf_matrix(data / f"{other}_std.bin", clean)
    return subprocess.run(
        [sys.executable, str(CPOTRF_SCRIPT), str(n)],
        cwd=directory,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("upper", (True, False))
@pytest.mark.parametrize("field", ("gm", "std"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_cpotrf_nonfinite_output_or_reference_is_rejected(tmp_path, upper, field, bad):
    n = 4
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    std = factor.copy()
    index = (0, 1) if upper else (1, 0)
    if field == "gm":
        gm[index] = bad
    else:
        std[index] = bad
    run = run_cpotrf_cli(tmp_path, upper, gm, std, n)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "Non-finite output or reference" in run.stdout
    assert "[Failed]" in run.stdout


@pytest.mark.parametrize("upper", (True, False))
@pytest.mark.parametrize("field", ("gm", "std"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_cpotrf_nonfinite_unselected_triangle_is_ignored(tmp_path, upper, field, bad):
    n = 4
    gm = np.eye(n, dtype=np.complex64)
    std = gm.copy()
    index = (1, 0) if upper else (0, 1)
    if field == "gm":
        gm[index] = bad
    else:
        std[index] = bad
    run = run_cpotrf_cli(tmp_path, upper, gm, std, n)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_cpotrf_nonfinite_solution_is_not_diluted_by_mismatch_fraction(tmp_path, bad):
    n = 256
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    gm[0, 1] = bad
    run = run_cpotrf_cli(tmp_path, True, gm, factor, n)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "Non-finite output or reference" in run.stdout
    assert "[Failed]" in run.stdout


def test_cpotrf_existing_finite_mismatch_fraction_is_preserved(tmp_path):
    n = 256
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    gm[0, 1] += 1e-3
    run = run_cpotrf_cli(tmp_path, True, gm, factor, n)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout


@pytest.mark.parametrize("upper", (True, False))
def test_cpotrf_negative_diagonal_is_not_a_tolerated_mismatch(tmp_path, upper):
    n = 160
    reference = np.eye(n, dtype=np.complex64)
    result = reference.copy()
    result[-1, -1] = -1
    run = run_cpotrf_cli(tmp_path, upper, result, reference, n)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "nonpositive diagonal" in run.stdout + run.stderr


@pytest.mark.parametrize("upper", (True, False))
def test_cpotrf_nonreal_diagonal_is_not_a_tolerated_mismatch(tmp_path, upper):
    n = 160
    reference = np.eye(n, dtype=np.complex64)
    result = reference.copy()
    result[-1, -1] += 5j
    run = run_cpotrf_cli(tmp_path, upper, result, reference, n)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "nonreal diagonal" in run.stdout + run.stderr


def test_cpotrf_finite_match_passes(tmp_path):
    n = 4
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    run = run_cpotrf_cli(tmp_path, True, factor, factor.copy(), n)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout


def test_cpotrf_finite_large_error_still_fails(tmp_path):
    n = 4
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    gm[1, 2] += 1.0
    run = run_cpotrf_cli(tmp_path, True, gm, factor, n)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
@pytest.mark.parametrize(
    "location",
    ("input/A_gm.bin", "input/B_gm.bin", "input/W_gm.bin", "output/X_gm.bin"),
)
def test_getrs_rejects_partial_binary_elements(tmp_path, operator, location):
    dtype = np.float32 if operator == "sgetrs" else np.complex64
    arrays = identity_inputs(dtype=dtype)
    data = tmp_path / f"test/{operator}/data"
    (data / "input").mkdir(parents=True)
    (data / "output").mkdir()
    for name, target in {
        "LU": "input/A_gm.bin",
        "B": "input/B_gm.bin",
        "X": "output/X_gm.bin",
        "piv": "input/W_gm.bin",
    }.items():
        arrays[name].tofile(data / target)
    corrupted = data / location
    corrupted.write_bytes(corrupted.read_bytes() + b"\x00")
    script = SGETRS_SCRIPT if operator == "sgetrs" else CGETRS_SCRIPT
    run = subprocess.run(
        [sys.executable, str(script), "2", "1"],
        cwd=tmp_path,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    assert "corrupted binary file" in run.stdout


@pytest.mark.parametrize("dtype", (np.float32, np.complex64))
def test_solve_lu_transposed_chain_matches_numpy(dtype):
    """trans≠0 转置链参考解与 numpy 转置方程一致（随机矩阵含主元交换，issue #637）。

    矩阵不做对角占优偏置（检视采纳）：严格对角占优会使部分主元法恒取对角行、
    piv 恒为单位置换，inverse_permutation 的置换 gather 退化为拷贝而零真实覆盖；
    此处断言 piv 非单位置换，保证逆序 laswp / P^T 还原解序路径被真实触发。
    """
    rng = np.random.RandomState(42)
    n = 16
    trans = 1 if dtype is np.float32 else 2
    if dtype is np.float32:
        a = rng.rand(n, n).astype(np.float32)
        b = rng.rand(n, 3).astype(dtype)
    else:
        a = (rng.rand(n, n) + 1j * rng.rand(n, n)).astype(np.complex64)
        b = (rng.rand(n, 3) + 1j * rng.rand(n, 3)).astype(dtype)
    target = np.complex128 if np.iscomplexobj(a) else np.float64
    lu, piv = scipy.linalg.lu_factor(a.astype(target))
    assert not np.array_equal(piv, np.arange(1, n + 1)), (
        "piv is identity, no real pivot swap"
    )
    x = solve_lu(lu.astype(dtype), b, piv.astype(np.int32), trans)
    lhs = a.T if trans == 1 else a.conj().T
    expected = np.linalg.solve(lhs.astype(target), b.astype(target))
    np.testing.assert_allclose(x, expected, rtol=1e-3, atol=1e-4)


def make_nontrivial_getrs_case(operator):
    """构造含真实主元交换的非平凡 getrs 用例（检视采纳），返回 (dtype, a, lu, piv, rhs)。

    [[1, 2], [3, 4]] 实数 / 对角含虚部的复数变体，scipy 部分主元法首列必选
    第 2 行（piv=[2, 2]），置换路径被真实触发；cgetrs 对角虚部使 trans=2 共轭档非平凡。
    """
    dtype = np.float32 if operator == "sgetrs" else np.complex64
    n = 2
    if operator == "sgetrs":
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    else:
        a = np.array([[1 + 1j, 2.0], [3.0, 4 - 0.5j]], dtype=np.complex128)
    lu_np, piv_np = scipy.linalg.lu_factor(a)
    lu = lu_np.astype(dtype)
    # scipy lu_factor 返回 0-based 交换伙伴索引，W_gm.bin 契约为 1-based LAPACK ipiv（与 gen_data 口径一致）
    piv = (piv_np + 1).astype(np.int32)
    assert not np.array_equal(piv, np.arange(1, n + 1)), (
        "piv is identity, no real pivot swap"
    )
    rhs = np.array([[1.0], [2.0]], dtype=dtype)
    return dtype, a, lu, piv, rhs


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
def test_getrs_trans_outputs_are_verified_per_case(tmp_path, operator, monkeypatch):
    """逐档输出文件与转置链参考解一致（含真实主元交换的非平凡 LU，issue #637）。"""
    dtype, a, lu, piv, rhs = make_nontrivial_getrs_case(operator)
    expected = {
        0: np.linalg.solve(a, rhs),
        1: np.linalg.solve(a.T, rhs),
        2: np.linalg.solve(a.conj().T, rhs),
    }
    trans_list = (0, 1) if operator == "sgetrs" else (0, 1, 2)
    arrays = {
        "LU": lu,
        "B": rhs,
        "X": expected[0].astype(dtype),
        "piv": piv,
    }
    # 仅提供 X_gm.bin 的历史 fixture 形态：trans=0 参与比对，非零档缺文件自动跳过
    run = run_cli(tmp_path, arrays, operator)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout
    assert "not found, skipped" in run.stdout
    monkeypatch.setenv("SOLVER_REQUIRE_ALL_GETRS_TRANS", "1")
    run = run_cli(tmp_path, arrays, operator)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "trans=1 required output" in run.stdout
    # 逐档补齐输出文件后：全部档位参与比对
    output_dir = tmp_path / f"test/{operator}/data/output"
    for trans in trans_list:
        name = "X_gm.bin" if trans == 0 else f"X_gm_trans{trans}.bin"
        reference = expected.get(trans)
        assert reference is not None, f"missing expected reference for trans={trans}"
        reference.astype(dtype).tofile(output_dir / name)
    run = run_cli(tmp_path, arrays, operator)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout
    for trans in trans_list:
        assert f"verify trans={trans}" in run.stdout


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
def test_getrs_wrong_trans_output_fails(tmp_path, operator):
    """trans=1 档输出错误必须判失败且失败可归因于该档（issue #637，检视采纳）。

    trans=0 输出提供正确解：失败轮中唯一错误档为 trans=1，[Failed] 可归因于
    非零档确实被读取比对，而非 trans=0 自身错误混入。
    """
    dtype, a, lu, piv, rhs = make_nontrivial_getrs_case(operator)
    x0 = np.linalg.solve(a, rhs).astype(dtype)
    arrays = {"LU": lu, "B": rhs, "X": x0, "piv": piv}
    # 第一轮：trans=0 正确、非零档缺文件跳过 → 通过
    run = run_cli(tmp_path, arrays, operator)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout
    # 第二轮：trans=1 写入错误解（cgetrs 的 trans=2 提供正确解，失败仅归因 trans=1）
    output_dir = tmp_path / f"test/{operator}/data/output"
    x_trans1 = np.linalg.solve(a.T, rhs)
    wrong = x_trans1.copy()
    wrong[0, 0] += 0.1
    wrong.astype(dtype).tofile(output_dir / "X_gm_trans1.bin")
    if operator == "cgetrs":
        x_trans2 = np.linalg.solve(a.conj().T, rhs)
        x_trans2.astype(dtype).tofile(output_dir / "X_gm_trans2.bin")
    run = run_cli(tmp_path, arrays, operator)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout
    assert "verify trans=1" in run.stdout


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
def test_getrs_missing_all_trans_outputs_fails(tmp_path, operator):
    """全部档位输出缺失必须判失败：零比对不得假通过（issue #637，检视采纳）。

    算子未产出任何 X 输出（调用失败/提前返回/落盘路径不一致）时，旧口径
    all_pass 初值 True 会静默判过；新口径零命中返回 False 并明确报错。
    """
    dtype = np.float32 if operator == "sgetrs" else np.complex64
    if operator == "sgetrs":
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    else:
        a = np.array([[1 + 1j, 2.0], [3.0, 4 - 0.5j]], dtype=np.complex128)
    lu_np, piv_np = scipy.linalg.lu_factor(a)
    arrays = {
        "LU": lu_np.astype(dtype),
        "B": np.array([[1.0], [2.0]], dtype=dtype),
        # 0-based 交换伙伴转 1-based LAPACK ipiv（与 gen_data 口径一致）
        "piv": (piv_np + 1).astype(np.int32),
    }
    run = run_cli(tmp_path, arrays, operator)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout
    assert "no trans output was compared" in run.stdout


@pytest.mark.parametrize("operator", ("sgetri", "cgetri"))
def test_zero_golden_mismatch_reports_absolute_difference(operator, tmp_path):
    """单位阵非对角失配的明细不得打印 rdiff: inf，且须限流 32 条（issue #699）。

    golden 非对角位置 expected=0，相对差分母为 0：此前 sgetri/cgetri 的
    format_mismatch 直接相除，打印 inf 并伴随 RuntimeWarning。输入取循环
    移位矩阵使对角与非对角同时失配，明细应恰好 32 条且同时含 rdiff 与
    absdiff。两脚本经 logging 显式输出到 stderr（#662），按合并流断言。
    """
    a, output, n, batch = make_inputs(operator)
    output.fill(0)
    rows = np.arange(n)
    output[:, rows, (rows + 1) % n] = 1
    write_inputs(operator, a, output, tmp_path)
    run = run_comparison(operator, n, batch, tmp_path)
    combined = run.stdout + run.stderr
    assert run.returncode == 1, combined
    assert "[Failed]" in combined
    details = [line for line in combined.splitlines() if "data index:" in line]
    assert len(details) == 32, len(details)
    assert any("rdiff:" in line for line in details)
    assert any("absdiff:" in line for line in details)
    assert "rdiff: inf" not in combined
    assert "RuntimeWarning" not in combined


def test_cgetrf_zero_reference_mismatch_reports_absolute_error(tmp_path):
    """cgetrf verify 对零参考元素的失配不得打印 inf 并伴随 RuntimeWarning（#703）。

    golden 为输入矩阵 A（按主元重排），单位阵的非对角位置为 0；!508 只给
    sgetrf 补了分母防护，cgetrf 仍直接相除。注入 U 的一行非对角元素，使
    乘积在 127 个零参考位置同时失配（超过 error_tol）。
    """
    operator = "cgetrf"
    a, output, n, batch = make_inputs(operator)
    output[0, 0, 1:] = 0.5
    write_inputs(operator, a, output, tmp_path)
    run = run_comparison(operator, n, batch, tmp_path)
    combined = run.stdout + run.stderr
    assert run.returncode == 1, combined
    assert "[Failed]" in combined
    assert "ratio: inf" not in combined
    assert "RuntimeWarning" not in combined


def run_verifier(operator, arguments, directory):
    # 按 CLI 直接运行校验脚本：build.sh --run 正是以其退出码判定 PASS
    script = ROOT / "test" / operator / "data/verify_result.py"
    return subprocess.run(
        [sys.executable, str(script), *(str(value) for value in arguments)],
        cwd=directory,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("operator", ("cgetri_batched", "cmatinv_batched"))
def test_batched_missing_output_file_exits_nonzero(operator, tmp_path):
    # 校验脚本抛异常（算子失败后输出缺失）必须以非零退出，否则会被记成"精度校验通过"
    a, output, n, batch = make_inputs(operator)
    write_inputs(operator, a, output, tmp_path)
    (tmp_path / f"test/{operator}/data/output/Ainv_gm.bin").unlink()
    run = run_verifier(operator, [n, batch], tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Success]" not in run.stdout + run.stderr


def test_cpotrf_missing_output_file_exits_nonzero(tmp_path):
    # 只写参考 U_std.bin、不写算子输出 U_gm.bin：异常路径须返回非零
    n = 4
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    data = tmp_path / "test/cpotrf/data/output"
    data.mkdir(parents=True)
    write_cpotrf_matrix(data / "U_std.bin", factor)
    run = run_verifier("cpotrf", [n], tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Success]" not in run.stdout + run.stderr


def test_cgeqrf_missing_output_file_exits_nonzero(tmp_path):
    # 只缺 R_gm.bin：异常路径须返回非零
    n = 16
    data = tmp_path / "test/cgeqrf/data"
    (data / "input").mkdir(parents=True)
    (data / "output").mkdir()
    np.eye(n, dtype=np.complex64).T.tofile(data / "input/A_gm.bin")
    np.zeros(n, dtype=np.complex64).tofile(data / "output/tau.bin")
    run = run_verifier("cgeqrf", [n, n], tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Success]" not in run.stdout + run.stderr


def write_cgeqrf_fixture(directory, a, r, tau):
    # 三份文件均按列主序落盘（算子按列写出，校验脚本以 fortran_order=True 读回）
    data = directory / "test/cgeqrf/data"
    (data / "input").mkdir(parents=True)
    (data / "output").mkdir()
    np.asarray(a, dtype=np.complex64).T.tofile(data / "input/A_gm.bin")
    np.asarray(r, dtype=np.complex64).T.tofile(data / "output/R_gm.bin")
    np.asarray(tau, dtype=np.complex64).tofile(data / "output/tau.bin")


def test_cgeqrf_upper_triangle_error_fails_dqrt01(tmp_path):
    # A=I、Q=I（tau=0）、R=I 且 R[0,1]=1e-4：|A-QR| 的最大偏差落在重构容差（2^-13）之内、
    # Q 精确正交，只剩 DQRT01（相对 LAPACK 参考的残差比约 105 > 10）判负。
    # 三判据合取里去掉 DQRT01 后，上三角出错的输出会被判 [Success]
    n = 16
    a = np.eye(n, dtype=np.complex64)
    r = a.copy()
    r[0, 1] = np.float32(1e-4)
    write_cgeqrf_fixture(tmp_path, a, r, np.zeros(n, dtype=np.complex64))
    run = run_verifier("cgeqrf", [n, n], tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout + run.stderr


@pytest.mark.parametrize(("r_entry", "exit_code"), [(0.0, 0), (1e-4, 1)])
def test_cgeqrf_zero_input_requires_zero_residual(tmp_path, r_entry, exit_code):
    n = 16
    a = np.zeros((n, n), dtype=np.complex64)
    r = a.copy()
    r[0, 1] = r_entry
    write_cgeqrf_fixture(tmp_path, a, r, np.zeros(n, dtype=np.complex64))
    run = run_verifier("cgeqrf", [n, n], tmp_path)
    assert run.returncode == exit_code, run.stdout + run.stderr


def test_cgeqrf_accepts_column_major_files_of_nonsymmetric_matrix(tmp_path):
    # 非对称随机矩阵 + LAPACK cgeqrf 的精确输出（紧凑形式 + tau）：按列主序读回必须判过；
    # 校验脚本改成按 C 序读回时，精确的 QR 输出被误拒
    n = 8
    rng = np.random.default_rng(3)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    compact, tau, _work, info = scipy.linalg.lapack.cgeqrf(np.asfortranarray(a))
    assert info == 0
    write_cgeqrf_fixture(tmp_path, a, compact, tau)
    run = run_verifier("cgeqrf", [n, n], tmp_path)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout + run.stderr


# ---------------------------------------------------------------------------
# 精度容差常量的钉住。cpotrf 的 TOLERANCE（相对因子最大模 1e-4）与 ERROR_TOL（错配占比 1e-4）、
# cgetri_batched / cmatinv_batched 的 relative_tol / absolute_tol（5e-3）与 error_tol（1e-4）都没有被
# 现有用例触达：既有夹具的失配要么是 10% 量级（finite_outlier），要么整体为零。回退（放宽 10~100 倍）
# 后，中等偏差的输出被判 [Success]，而 Host 回归 全量不变红。
# ---------------------------------------------------------------------------
CPOTRF_MODERATE_ERROR = (
    5e-4  # TOLERANCE×因子最大模 3(3e-4) < 偏差 < 该阈值放宽 10 倍后的 3e-3
)
BATCHED_MODERATE_ERROR = 2e-2  # rtol + atol(1e-2) < 偏差 < 放宽 10 倍后的阈值
CPOTRF_TOLERATED_FRACTION = 1e-2  # ERROR_TOL 放宽 100 倍后的占比上限


def test_cpotrf_moderate_element_error_is_rejected(tmp_path):
    # 单个元素偏 5e-4：在 TOLERANCE = 1e-4 × 因子最大模 3 = 3e-4 下不合格，且 1/2080 的错配占比超过 ERROR_TOL = 1e-4；
    # TOLERANCE 放宽 10 倍或 ERROR_TOL 放宽 100 倍后都会判过
    n = 64
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    gm[0, 0] += CPOTRF_MODERATE_ERROR
    run = run_cpotrf_cli(tmp_path, True, gm, factor, n)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout
    # 夹具自身的两个边界：错配占比落在 (ERROR_TOL, ERROR_TOL × 100) 内，元素偏差落在两个阈值之间
    assert 1e-4 < 1 / (n * (n + 1) / 2) <= CPOTRF_TOLERATED_FRACTION
    assert 1e-4 * 3 < CPOTRF_MODERATE_ERROR < 1e-3


def test_cpotrf_small_factor_rejects_hundredfold_error(tmp_path):
    # 因子量级 1e-6 时 TOLERANCE×scale=1e-10；偏差 1e-4 是参考元素的 100 倍，
    # 固定 1e-4 的旧绝对阈值会判过，相对阈值必须判失败（#1149 第一类误判）。
    n = 64
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 1e-6)
    gm = factor.copy()
    gm[0, 1] = 1e-4
    run = run_cpotrf_cli(tmp_path, True, gm, factor, n)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout


def test_cpotrf_large_factor_accepts_one_ulp_rounding(tmp_path):
    # 因子量级 1e4 时 TOLERANCE×scale=1.0；1 ULP≈9.77e-4 的舍入偏差应判过，
    # 固定 1e-4 的旧绝对阈值会把它误拒（#1149 第二类误判）。
    n = 64
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 1e4)
    gm = factor.copy()
    gm[1, 2] += np.spacing(np.float32(1e4))
    run = run_cpotrf_cli(tmp_path, True, gm, factor, n)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[Success]" in run.stdout


def test_cpotrf_zero_reference_factor_is_rejected(tmp_path):
    # 参考三角区全零时不能因为 0-0 差值为 0 就判过，须走显式早退并报告全零提示。
    n = 4
    zero = np.zeros((n, n), dtype=np.complex64)
    run = run_cpotrf_cli(tmp_path, True, zero, zero, n)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "Cholesky reference factor is all zero" in run.stdout
    assert "[Failed]" in run.stdout


@pytest.mark.parametrize("operator", ("cgetri_batched", "cmatinv_batched"))
def test_batched_moderate_error_beyond_mismatch_allowance_is_rejected(
    operator, tmp_path
):
    # 两个 batch 的 64 个对角元各偏 2e-2：超过 rtol + atol = 1e-2，占比 1.2e-4 超过 error_tol = 1e-4；
    # 容差放宽 10 倍或 error_tol 放宽 100 倍后都会判过
    a, output, n, batch = make_inputs(operator)
    diagonal = np.arange(n)
    output[:2, diagonal, diagonal] += BATCHED_MODERATE_ERROR
    write_inputs(operator, a, output, tmp_path)
    run = run_comparison(operator, n, batch, tmp_path)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "[Failed]" in run.stdout + run.stderr


# ---------------------------------------------------------------------------
# cgeqrf 校验脚本其余判定阈值的钉住。除 DQRT01（见上）之外的阈值都没有被现有用例触达：重构判据的混合容差
# （RTOL / ATOL）、逐元素通过率下限（FAIL_RATIO）、ULP 锚定硬限的下限（HARD_LIMIT_FLOOR），以及 Q 的正交性
# 上限（ORTHO_TOL）。下面每个夹具只让一条判据判负；阈值被放宽后同一份输出被判 [Success]。
# ---------------------------------------------------------------------------
CGEQRF_TINY_ERROR = 3e-4  # 混合容差(2 × 2^-13 ≈ 2.4e-4) < 偏差 < 容差放宽 8 倍后的阈值
CGEQRF_SPREAD_ERROR = 5e-3  # 硬限之下；错配占比介于 FAIL_RATIO 与其 50 倍之间
CGEQRF_LARGE_NORM = 1e4  # 让单个元素的中等偏差相对列范数很小，DQRT01 与通过率判据都放行
CGEQRF_STRAY_TAU = 2e-4  # 平凡反射器被写回的非零 tau：Q 首列模长变成 1 - 2e-4


def run_cgeqrf_cli(directory, a, factor, tau):
    write_cgeqrf_fixture(directory, a, factor, tau)
    return run_verifier("cgeqrf", [a.shape[0], a.shape[1]], directory)


@pytest.mark.parametrize(
    ("error", "rows"), ((CGEQRF_TINY_ERROR, 16), (CGEQRF_SPREAD_ERROR, 9))
)
def test_cgeqrf_zero_matrix_with_nonzero_factor_is_rejected(tmp_path, error, rows):
    # A = 0 时 DQRT01 的分母为 0、直接返回比值 0（#854），Q = I 精确正交，5e-3 的偏差也在硬限之下：
    # 重构判据是唯一能拒掉"把零矩阵分解成非零 R"的判据。3e-4 铺满上三角、5e-3 铺满前 9 行的上三角，
    # 错配占比分别为 53% 与 42%：容差放宽 8 倍、通过率判据去掉或 FAIL_RATIO 放宽到 0.5 后都会判过
    n = 16
    zero = np.zeros((n, n), dtype=np.complex64)
    factor = np.triu(np.full((n, n), error, dtype=np.complex64))
    factor[rows:] = 0
    run = run_cgeqrf_cli(tmp_path, zero, factor, np.zeros(n, dtype=np.complex64))
    assert run.returncode == 1, run.stdout + run.stderr
    assert "通过率低于" in run.stdout + run.stderr


@pytest.mark.parametrize(("outlier", "passed"), ((5e-3, True), (5e-2, False)))
def test_cgeqrf_single_outlier_on_large_norm_matrix(tmp_path, outlier, passed):
    # A = 1e4·I、Q = I、R[0,1] 偏离 outlier：偏差相对列范数只有 1e-7 量级，DQRT01 放行；错配只占 1/256，
    # 通过率与范数判据也放行——单个元素的绝对误差只由硬限下限（1e-2）把守。放宽到 1.0 后 5e-2 判过，
    # 收紧到 1e-3 后 5e-3 被误拒
    n = 16
    a = np.eye(n, dtype=np.complex64) * CGEQRF_LARGE_NORM
    factor = a.copy()
    factor[0, 1] = outlier
    run = run_cgeqrf_cli(tmp_path, a, factor, np.zeros(n, dtype=np.complex64))
    assert run.returncode == (0 if passed else 1), run.stdout + run.stderr
    assert ("[Success]" if passed else "[Failed]") in run.stdout + run.stderr


def test_cgeqrf_moderate_residual_ratio_exceeds_dqrt01_floor(tmp_path):
    # A = I、Q = I、R[0,1] = 2e-5：残差比值 e / (m·‖A‖₁·eps32) ≈ 21，高于 DQRT01 的阈值下限 10、低于上限 30；
    # 偏差在混合容差以内、Q 精确正交，只有 DQRT01 判负。既有用例只证明了比值 105 被拒（阈值 ≤ 105）
    n = 16
    a = np.eye(n, dtype=np.complex64)
    factor = a.copy()
    factor[0, 1] = 2e-5
    run = run_cgeqrf_cli(tmp_path, a, factor, np.zeros(n, dtype=np.complex64))
    assert run.returncode == 1, run.stdout + run.stderr
    assert "重构误差在可接受范围内" in run.stdout + run.stderr


def test_cgeqrf_non_unitary_q_from_stray_tau_is_rejected(tmp_path):
    # A = blockdiag(0, 随机块)：首列为零，LAPACK 的精确 QR 给出 tau[0] = 0、R 的首行为零。kernel 若给这个
    # 平凡反射器写回非零的 tau[0]，用 cungqr 重建的 Q 首列模长变成 1 - 2e-4（max|Q^H Q - I| ≈ 4e-4），
    # 而 A = QR 仍然精确成立：只有正交性判据判负，ORTHO_TOL 放宽 10 倍后判过
    n = 16
    rng = np.random.default_rng(11)
    noise = rng.standard_normal
    a = np.zeros((n, n), dtype=np.complex64)
    a[1:, 1:] = noise((n - 1, n - 1)) + 1j * noise((n - 1, n - 1))
    compact, tau, _work, info = scipy.linalg.lapack.cgeqrf(np.asfortranarray(a))
    assert info == 0 and tau[0] == 0
    exact = run_cgeqrf_cli(tmp_path / "exact", a, compact, tau)
    assert exact.returncode == 0, exact.stdout + exact.stderr
    stray = np.array(tau, dtype=np.complex64, copy=True)
    stray[0] = CGEQRF_STRAY_TAU
    run = run_cgeqrf_cli(tmp_path / "stray", a, compact, stray)
    assert run.returncode == 1, run.stdout + run.stderr
    # 夹具只让正交性判负：DQRT01 与重构判据都通过
    assert "Q 非正交" in run.stdout + run.stderr
    assert "重构误差在可接受范围内" in run.stdout + run.stderr
