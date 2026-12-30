# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Real-QR declared strategies: SQRT01/02/03 verdicts and auxiliary-operand routing."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solver_smoke import cases as case_decl  # noqa: E402
from solver_smoke import compare, generator, runner  # noqa: E402


def _factors(rows, columns, seed=17):
    from scipy.linalg import lapack

    rng = np.random.default_rng(seed)
    source = rng.standard_normal((rows, columns), dtype=np.float32)
    qr, tau, _work, info = lapack.sgeqrf(np.asfortranarray(source))
    assert info == 0
    return source, qr, tau


def _explicit_q(factors, tau, order=None):
    from scipy.linalg import lapack

    order = factors.shape[0] if order is None else order
    packed = np.zeros((order, order), dtype=np.float32)
    packed[:, : tau.size] = factors[:order, : tau.size]
    q, _work, info = lapack.sorgqr(packed, tau)
    assert info == 0
    return q


@pytest.mark.parametrize("shape", [(9, 5), (5, 9), (7, 7)])
def test_real_qr_sqrt01_accepts_reference_and_wide_matrix(shape):
    source, qr, tau = _factors(*shape)
    passed, detail = compare.qr_residual(qr, tau, source)
    assert passed, detail
    assert set(detail) == {
        "qr_rows",
        "qr_cols",
        "qr_order",
        "qr_dtype",
        "finite",
        "dqrt01_ratio",
        "dqrt01_ratio_cpu",
        "dqrt01_limit",
        "dqrt01_passed",
    }, "real SQRT01 must not add complex reconstruction/orthogonality gates"
    assert detail["dqrt01_limit"] == pytest.approx(
        max(5.0 * detail["dqrt01_ratio_cpu"], 0.1)
    )


@pytest.mark.parametrize("eps", [0.0, 1e-320])
def test_real_qr_rejects_nonfinite_residual_ratios(eps):
    source = np.array([[1, 2], [3, 4]], dtype=np.float32)
    with np.errstate(over="ignore"):
        passed, detail = compare.qr_residual(
            np.zeros_like(source), np.zeros(2, dtype=np.float32), source, {"eps": eps}
        )
    assert not passed
    assert not detail["dqrt01_passed"]


def test_real_qr_rejects_perturbation_and_nonfinite_tau():
    source, qr, tau = _factors(8, 6)
    broken = qr.copy()
    broken[0, 0] += np.float32(0.5)
    passed, detail = compare.qr_residual(broken, tau, source)
    assert not passed and "dqrt01" in detail["reason"]
    broken_tau = tau.copy()
    broken_tau[0] = np.nan
    passed, detail = compare.qr_residual(qr, broken_tau, source)
    assert not passed and not detail["finite"]


@pytest.mark.parametrize("imag", [1.0, np.nan])
def test_real_qr_rejects_imaginary_tau(imag):
    q = np.eye(2, dtype=np.float32)
    tau = np.zeros(2, dtype=np.complex64)
    tau.imag[0] = imag
    for passed, detail in (
        compare.qr_residual(q, tau, q),
        compare.q_unitary_residual(q, tau, q),
        compare.ormqr_backward_residual(q, q, tau, q, "L", "N", q),
    ):
        assert not passed
        assert "tau" in detail["reason"]


def test_real_qr_defaults_preserve_dtype_specific_thresholds():
    real = case_decl.resolve_accuracy(
        {}, {}, {"accuracy": {"strategy": "qr_residual"}}, "float32", "real"
    )
    assert real["eps"] == 2.0**-24
    assert real["dqrt01_factor"] == 5.0
    assert real["dqrt01_floor"] == 0.1
    assert real["dqrt01_cap"] is None
    complex_defaults = case_decl.resolve_accuracy(
        {}, {}, {"accuracy": {"strategy": "qr_residual"}}, "complex64", "complex"
    )
    assert complex_defaults["dqrt01_factor"] == 10.0
    assert complex_defaults["dqrt01_floor"] == 10.0
    assert complex_defaults["dqrt01_cap"] == 30.0
    assert complex_defaults["ortho_tol"] == 1e-4


def test_real_qr_residual_avoids_intermediate_overflow():
    source = np.eye(2) * 1e308
    tau = np.zeros(2)
    assert compare.qr_residual(source, tau, source)[0]
    passed, detail = compare.qr_residual(source / 2, tau, source)
    assert not passed
    assert detail["dqrt01_ratio"] == pytest.approx(0.5 / (2 * 2.0**-53))


def test_real_qr_rejects_nonfinite_normalization():
    source = np.eye(2)
    with np.errstate(over="ignore"):
        passed, detail = compare.qr_residual(
            source / 2, np.zeros(2), source, {"eps": 1e308}
        )
    assert not passed
    assert not np.isfinite(detail["dqrt01_ratio"])


def test_dqrt01_large_complex_input_keeps_nonzero_ratio():
    source = np.array([[3e38 + 3e38j]], dtype=np.complex64)
    q = np.eye(1, dtype=np.complex64)
    upper = np.array([[3e38 + 2e38j]], dtype=np.complex64)
    ratio = compare.dqrt01_ratio(source, q, upper, 2.0**-24)
    expected = abs(complex(upper.item()) - source.item()) / abs(source.item()) * 2**24
    assert ratio == pytest.approx(expected)


def test_complex_qr_preserves_small_reconstruction_errors():
    source = np.diag([1.0, 1e-25]).astype(np.complex64)
    factors = source.copy()
    factors[1, 1] = 0
    tau = np.zeros(2, dtype=np.complex64)
    accuracy = {"atol": 0.0, "rtol": 0.0}
    passed, detail = compare.qr_residual(factors, tau, source, accuracy)
    assert not passed
    assert not detail["reconstruction_passed"]
    assert compare.qr_residual(source, tau, source, accuracy)[0]


def test_complex_qr_keeps_three_gates():
    source = np.array([[1 + 2j, 3 - 1j], [-2 + 0.5j, 4 + 1j]], dtype=np.complex64)
    from scipy.linalg import lapack

    qr, tau, _work, info = lapack.cgeqrf(np.asfortranarray(source))
    assert info == 0
    passed, detail = compare.qr_residual(qr, tau, source)
    assert passed, detail
    assert "reconstruction_passed" in detail and "orthogonality_passed" in detail


def test_q_unitary_accepts_partial_reflectors_and_rejects_bad_q():
    _source, qr, tau = _factors(10, 6)
    k = 3
    q, _work, info = __import__("scipy.linalg.lapack", fromlist=["sorgqr"]).sorgqr(
        qr, tau[:k]
    )
    assert info == 0
    passed, detail = compare.q_unitary_residual(q, tau[:k], qr)
    assert passed, detail
    assert detail["q_reflectors"] == k
    assert detail["unitary_limit"] == pytest.approx(
        max(5.0 * detail["unitary_ratio_cpu"], 1.5)
    )
    broken = q.copy()
    broken[:, 0] += np.float32(0.05)
    passed, detail = compare.q_unitary_residual(broken, tau[:k], qr)
    assert not passed and "sqrt02" in detail["reason"]
    broken[0, 0] = np.inf
    passed, detail = compare.q_unitary_residual(broken, tau[:k], qr)
    assert not passed and not detail["finite"]


def test_q_unitary_rejects_overflowing_normalization():
    q = np.eye(2, dtype=np.float64)
    tau = np.zeros(2)
    passed, detail = compare.q_unitary_residual(
        np.zeros_like(q), tau, q, {"eps": 1e308}
    )
    assert not passed
    assert not detail["finite"]


def test_q_unitary_rejects_extra_factor_axis():
    q = np.eye(3, dtype=np.float32)
    tau = np.zeros(2, dtype=np.float32)
    passed, detail = compare.q_unitary_residual(q, tau, q[:, :, None])
    assert not passed
    assert "(3, 3, 1)" in detail["reason"]


@pytest.mark.parametrize("shape", [(3,), (1, 3, 3)])
def test_qr_gates_reject_nonmatrix_outputs(shape):
    output = np.zeros(shape, dtype=np.float32)
    q = np.eye(3, dtype=np.float32)
    tau = np.zeros(1, dtype=np.float32)
    for passed, detail in (
        compare.q_unitary_residual(output, tau, q),
        compare.ormqr_backward_residual(output, q, tau, q, "L", "N", q),
    ):
        assert not passed
        assert "shape" in detail["reason"]


def test_q_unitary_rejects_too_many_reflectors():
    _source, qr, tau = _factors(4, 2)
    q = np.eye(4, 2, dtype=np.float32)
    passed, detail = compare.q_unitary_residual(q, np.ones(3, dtype=np.float32), qr)
    assert not passed and "tau length" in detail["reason"]
    del tau


@pytest.mark.parametrize(
    "side,trans", [("L", "N"), ("L", "T"), ("L", "C"), ("R", "N"), ("R", "T")]
)
def test_ormqr_uses_device_q_and_matches_all_directions(side, trans):
    _source, qr, tau = _factors(7, 3, seed=23)
    q = _explicit_q(qr, tau)
    rng = np.random.default_rng(29)
    c = rng.standard_normal((7, 4) if side == "L" else (4, 7), dtype=np.float32)
    op1 = compare.apply_householder_reflectors(qr, tau, side, trans, c)
    q_op = q.T if trans != "N" else q
    expected = q_op @ c if side == "L" else c @ q_op
    assert np.max(np.abs(op1 - expected)) < 2e-6
    passed, detail = compare.ormqr_backward_residual(op1, qr, tau, c, side, trans, q)
    assert passed, detail
    assert detail["multiply_ratio"] == pytest.approx(detail["multiply_ratio_cpu"])


def test_unitary_rejects_overflow_in_cpu_reference():
    factors = np.zeros((2, 1), dtype=np.float32)
    tau = np.array([2e20], dtype=np.float32)
    with np.errstate(over="ignore"):
        passed, detail = compare.q_unitary_residual(
            np.zeros_like(factors), tau, factors
        )
    assert not passed and not detail["finite"]


def test_unitary_rejects_overflow_outside_sampled_columns():
    factors = np.eye(10, dtype=np.float32)
    q = factors.copy()
    q[3, 3] = 2e20  # Only columns 0, 4 and 8 are sampled for the norm.
    with np.errstate(over="ignore"):
        passed, detail = compare.q_unitary_residual(
            q, np.zeros(1, dtype=np.float32), factors, {"max_cols": 3}
        )
    assert not passed and not detail["finite"]


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64])
@pytest.mark.parametrize("scale", [1.0, "tiny", 0.0])
def test_ormqr_identity_preserves_small_inputs(dtype, scale):
    factors = np.eye(4, 1, dtype=dtype)
    tau = np.zeros(1, dtype=dtype)
    q = np.eye(4, dtype=dtype)
    if scale == "tiny":
        scale = np.finfo(dtype).tiny
    c = factors * scale
    broken = np.zeros_like(c)
    if scale == 0:
        broken[0, 0] = np.finfo(dtype).tiny
    passed, detail = compare.ormqr_backward_residual(c, factors, tau, c, "L", "N", q)
    assert passed, detail
    passed, detail = compare.ormqr_backward_residual(
        broken, factors, tau, c, "L", "N", q
    )
    assert not passed, detail
    if scale:
        assert detail["multiply_ratio"] == 1 / (2 * np.finfo(dtype).eps)


def test_ormqr_rejects_overflow_in_denominator():
    c = np.array([[1e308], [0.0]])
    passed, detail = compare.ormqr_backward_residual(
        np.zeros_like(c), np.zeros((2, 1)), np.zeros(1), c, "L", "N", np.eye(2)
    )
    assert not passed and not detail["finite"]


def test_ormqr_rejects_overflow_in_cpu_reference():
    # The first reflection applied to C stores -sqrt(2) * 2.7e38 in float32.
    # The combined orthogonal transform splits it across two finite entries.
    tail = np.sqrt(2.0) - 1.0
    factors = np.zeros((3, 2), dtype=np.float32)
    factors[1, 0] = factors[2, 1] = tail
    tau = np.full(2, 2.0 / (1.0 + tail * tail), dtype=np.float32)
    q = _explicit_q(factors, tau)
    c = np.array([[0.0], [2.7e38], [2.7e38]], dtype=np.float32)
    assert np.isfinite(q @ c).all()
    with np.errstate(over="ignore", invalid="ignore"):
        passed, detail = compare.ormqr_backward_residual(
            np.zeros_like(c), factors, tau, c, "L", "N", q
        )
    assert not passed and not detail["finite"]
    assert detail["reason"] == "non-finite CPU SQRT03 residual"


@pytest.mark.parametrize("shape", [(1, 2), (3, 1), (3,), (3, 2, 1)])
def test_ormqr_rejects_incomplete_reflector_storage(shape):
    c = np.eye(3, dtype=np.float32)
    factors = np.zeros(shape, dtype=np.float32)
    tau = np.zeros(2, dtype=np.float32)
    passed, detail = compare.ormqr_backward_residual(c, factors, tau, c, "L", "N", c)
    assert not passed
    assert str(shape) in detail["reason"]
    assert "(3, 2)" in detail["reason"]


def test_ormqr_rejects_more_reflectors_than_q_order():
    c = np.eye(3, dtype=np.float32)
    factors = np.zeros((3, 4), dtype=np.float32)
    tau = np.zeros(4, dtype=np.float32)
    passed, detail = compare.ormqr_backward_residual(c, factors, tau, c, "L", "N", c)
    assert not passed
    assert "tau length 4 exceeds Q order 3" in detail["reason"]


def test_ormqr_rejects_bad_outputs_and_device_q():
    _source, qr, tau = _factors(6, 3)
    q = _explicit_q(qr, tau)
    c = np.arange(36, dtype=np.float32).reshape(6, 6) / 20.0
    op1 = compare.apply_householder_reflectors(qr, tau, "L", "N", c)
    broken = op1.copy()
    broken[0, 0] += np.float32(0.25)
    passed, detail = compare.ormqr_backward_residual(broken, qr, tau, c, "L", "N", q)
    assert not passed and "sqrt03" in detail["reason"]
    broken[0, 0] = np.inf
    passed, detail = compare.ormqr_backward_residual(broken, qr, tau, c, "L", "N", q)
    assert not passed and not detail["finite"]
    bad_q = q.copy()
    bad_q[0, 0] = np.nan
    passed, detail = compare.ormqr_backward_residual(op1, qr, tau, c, "L", "N", bad_q)
    assert not passed and not detail["finite"]


def test_ormqr_device_q_not_replaced_by_cpu_q():
    _source, qr, tau = _factors(5, 2)
    q = _explicit_q(qr, tau)
    c = np.eye(5, dtype=np.float32)
    op1 = np.zeros_like(c)
    passed, detail = compare.ormqr_backward_residual(op1, qr, tau, c, "L", "N", q)
    assert not passed
    assert detail["multiply_ratio"] > detail["multiply_limit"]


def _ormqr_document():
    return {
        "profile": "cli",
        "argv": ["--files", "{m}", "{n}", "{k}", "{side}", "{trans}", "{device}"],
        "cases": [
            {
                "name": "left",
                "m": 4,
                "n": 3,
                "k": 2,
                "side": "L",
                "trans": "T",
                "inputs": {
                    "A": {"file": "A_gm.bin", "dtype": "float32", "shape": ["m", "k"]},
                    "tau": {"file": "tau.bin", "dtype": "float32", "shape": ["k"]},
                    "C": {"file": "C_gm.bin", "dtype": "float32", "shape": ["m", "n"]},
                },
                "outputs": {
                    "op1": {
                        "file": "C_gm.bin",
                        "dtype": "float32",
                        "shape": ["m", "n"],
                        "input": "C",
                        "factors": "A",
                        "aux": {"file": "tau.bin", "dtype": "float32", "shape": ["k"]},
                        "unitary_q": {
                            "file": "Q_gm.bin",
                            "dtype": "float32",
                            "shape": ["m", "m"],
                        },
                        "accuracy": {"strategy": "ormqr_backward_residual"},
                    }
                },
            }
        ],
    }


def test_runner_routes_sormqr_inputs_and_inline_auxiliaries(tmp_path):
    document = _ormqr_document()
    op_dir = tmp_path / "sormqr"
    (op_dir / "st").mkdir(parents=True)
    (op_dir / "st" / "cases.json").write_text(json.dumps(document), encoding="utf-8")
    suite = case_decl.load(op_dir)
    case = suite.cases[0]
    assert runner.build_argv(suite, case, 2) == [
        "--files",
        "4",
        "3",
        "2",
        "L",
        "T",
        "2",
    ]
    _source, qr, tau = _factors(4, 2)
    q = _explicit_q(qr, tau)
    c = np.arange(12, dtype=np.float32).reshape(4, 3) / 5.0
    op1 = compare.apply_householder_reflectors(qr, tau, "L", "T", c)
    for folder in ("input", "output"):
        (tmp_path / folder).mkdir()
    for name, values in (("A_gm.bin", qr), ("tau.bin", tau), ("C_gm.bin", c)):
        generator.write_matrix(tmp_path / "input" / name, values, "float32")
    for name, values in (("C_gm.bin", op1), ("tau.bin", tau), ("Q_gm.bin", q)):
        generator.write_matrix(tmp_path / "output" / name, values, "float32")
    results = runner.compare_cli_case("sormqr", case, tmp_path, case["outputs"])
    assert len(results) == 1 and results[0]["passed"], results


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_q_unitary_rejects_more_columns_than_rows(dtype):
    q = np.eye(2, 3, dtype=dtype)
    tau = np.zeros(2, dtype=dtype)
    passed, detail = compare.q_unitary_residual(q, tau, q, {"max_cols": 1})
    assert not passed
    assert "(2, 3)" in detail["reason"]


def test_real_q_rejects_imaginary_reflector_tail():
    factors = np.eye(2, dtype=np.complex64)
    factors[1, 0] = 1j
    tau = np.ones(1, dtype=np.float32)
    q = np.eye(2, dtype=np.float32)
    passed, detail = compare.q_unitary_residual(q, tau, factors)
    assert not passed
    assert "factor" in detail["reason"]
    factors[1, 0] = 1
    assert compare.q_unitary_residual(q, tau, factors.real)[0]
