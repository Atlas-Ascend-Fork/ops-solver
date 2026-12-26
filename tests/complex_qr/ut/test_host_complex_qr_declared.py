# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Complex QR declared verdicts and CCgels auxiliary-output routing."""

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/common"))
from solver_smoke import cases as case_decl  # noqa: E402
from solver_smoke import compare, generator, runner  # noqa: E402


def _complex_factors(rows, columns, reflectors=None, seed=17):
    from scipy.linalg import lapack

    rng = np.random.default_rng(seed)
    source = rng.standard_normal((rows, columns)) + 1j * rng.standard_normal(
        (rows, columns)
    )
    qr, tau, _work, info = lapack.cgeqrf(np.asfortranarray(source.astype(np.complex64)))
    assert info == 0
    if reflectors is not None:
        tau = tau[:reflectors]
    return qr, tau


def _complex_q(factors, tau, order=None):
    from scipy.linalg import lapack

    order = factors.shape[0] if order is None else order
    packed = np.zeros((order, order), dtype=np.complex64)
    n_tau = tau.size
    packed[:, :n_tau] = factors[:order, :n_tau]
    q, _work, info = lapack.cungqr(np.asfortranarray(packed), tau)
    assert info == 0
    return q


def _gels_solution(source, rhs):
    from scipy.linalg import lapack

    _factored, solution, info = lapack.cgels(
        np.asfortranarray(source), np.asfortranarray(rhs)
    )
    assert info == 0
    return solution[: source.shape[1]]


def _gels_system(rows, columns, nrhs=2, seed=31):
    rng = np.random.default_rng(seed)
    source = (
        rng.standard_normal((rows, columns)) + 1j * rng.standard_normal((rows, columns))
    ).astype(np.complex64)
    rhs = (
        rng.standard_normal((rows, nrhs)) + 1j * rng.standard_normal((rows, nrhs))
    ).astype(np.complex64)
    return source, rhs, _gels_solution(source, rhs)


def test_cungqr_accepts_matching_q_and_rejects_unrelated_unitary_q():
    factors, tau = _complex_factors(7, 7)
    q = _complex_q(factors, tau)
    passed, detail = compare.q_unitary_residual(q, tau, factors)
    assert passed, detail
    assert detail["same_reflectors"]
    assert detail["unitary_limit"] == pytest.approx(
        max(5.0 * detail["unitary_ratio_cpu"], 1.5)
    )

    # Identity is perfectly unitary but unrelated to these reflectors. The old
    # orthogonality-only gate would accept it; the reflector binding must not.
    passed, detail = compare.q_unitary_residual(
        np.eye(7, dtype=np.complex64), tau, factors
    )
    assert not passed
    assert not detail["same_reflectors"]
    assert "supplied complex reflectors" in detail["reason"]

    broken = q.copy()
    broken[0, 0] = np.inf
    passed, detail = compare.q_unitary_residual(broken, tau, factors)
    assert not passed and not detail["finite"]


def test_cungqr_counts_imaginary_column_overlap():
    q = np.eye(2, dtype=np.complex64)
    tau = np.zeros(2, dtype=np.complex64)
    q[0, 1] = 1e-5j
    passed, detail = compare.q_unitary_residual(q, tau, np.eye(2, dtype=q.dtype))
    assert not passed
    assert detail["unitary_ratio"] > detail["unitary_limit"]


def test_cungqr_accepts_partial_reflectors():
    factors, tau = _complex_factors(9, 5, reflectors=3)
    q = compare.build_unitary_q(factors, tau, "complex64", reflectors=int(tau.size))
    passed, detail = compare.q_unitary_residual(q, tau, factors)
    assert passed, detail
    assert detail["q_reflectors"] == 3


@pytest.mark.parametrize("side,trans", [("L", "N"), ("L", "C"), ("R", "N"), ("R", "C")])
def test_cunmqr_matches_device_q_for_every_direction(side, trans):
    m, n = (7, 4) if side == "L" else (4, 7)
    nq = m if side == "L" else n
    factors, tau = _complex_factors(nq, 3, seed=23)
    q = _complex_q(factors, tau)
    rng = np.random.default_rng(29)
    c = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))).astype(
        np.complex64
    )
    op1 = compare.apply_householder_reflectors(factors, tau, side, trans, c)
    passed, detail = compare.ormqr_backward_residual(
        op1, factors, tau, c, side, trans, q
    )
    assert passed, detail
    assert detail["multiply_ratio"] == pytest.approx(
        detail["multiply_ratio_cpu"], rel=2e-5, abs=1e-6
    )


def test_cunmqr_rejects_imaginary_only_error():
    factors, tau = _complex_factors(6, 3)
    q = _complex_q(factors, tau)
    c = np.eye(6, dtype=np.complex64)
    actual = compare.apply_householder_reflectors(factors, tau, "L", "N", c)
    actual[0, 0] += 1j
    passed, detail = compare.ormqr_backward_residual(
        actual, factors, tau, c, "L", "N", q
    )
    assert not passed
    assert detail["multiply_ratio"] > detail["multiply_limit"]


def test_cunmqr_rejects_bad_output_and_explicit_q():
    factors, tau = _complex_factors(6, 3)
    q = _complex_q(factors, tau)
    c = np.arange(36, dtype=np.float32).reshape(6, 6).astype(np.complex64) / 20
    op1 = compare.apply_householder_reflectors(factors, tau, "L", "C", c)
    broken = op1.copy()
    broken[0, 0] += np.complex64(0.25 + 0.1j)
    passed, detail = compare.ormqr_backward_residual(
        broken, factors, tau, c, "L", "C", q
    )
    assert not passed and "sqrt03" in detail["reason"]

    bad_q = q.copy()
    bad_q[0, 0] = np.nan
    passed, detail = compare.ormqr_backward_residual(
        op1, factors, tau, c, "L", "C", bad_q
    )
    assert not passed and not detail["finite"]


@pytest.mark.parametrize("shape,kind", [((7, 7), "square"), ((9, 5), "overdetermined")])
def test_ccgels_accepts_cpu_solution_and_rejects_perturbation(shape, kind):
    source, rhs, solution = _gels_system(*shape)
    passed, detail = compare.gels_backward_residual(solution, source, rhs, rhs.copy())
    assert passed, detail
    assert detail["gels_kind"] == kind
    assert detail["b_unchanged"]
    assert detail["gels_ratio"] == pytest.approx(detail["gels_ratio_cpu"])

    broken = solution.copy()
    broken[0, 0] += np.complex64(0.5 + 0.25j)
    passed, detail = compare.gels_backward_residual(broken, source, rhs, rhs.copy())
    assert not passed
    assert detail["gels_ratio"] > detail["gels_limit"]


@pytest.mark.parametrize("exponent", [-600, 0, 600])
def test_ccgels_overdetermined_ratio_is_scale_invariant(exponent):
    source = np.array([[1], [0]], dtype=np.complex128) * 2.0**exponent
    rhs = source.copy()
    solution = np.ones((1, 1), dtype=np.complex128)

    passed, detail = compare.gels_backward_residual(solution, source, rhs, rhs.copy())
    assert passed, detail
    assert detail["gels_ratio"] == detail["gels_ratio_cpu"] == 0.0

    passed, detail = compare.gels_backward_residual(
        np.zeros_like(solution), source, rhs, rhs.copy()
    )
    assert not passed
    assert detail["gels_ratio"] == 2.0**52


def test_ccgels_rejects_nonfinite_reference_ratio():
    # The exact solution is 1e45, outside the complex64 range.
    source = np.eye(2, dtype=np.complex64) * np.float32(1e-30)
    rhs = np.full((2, 1), 1e15, dtype=np.complex64)
    with np.errstate(invalid="ignore"):
        passed, detail = compare.gels_backward_residual(rhs, source, rhs, rhs.copy())
    assert not passed
    assert not np.isfinite(detail["gels_ratio_cpu"])


def test_ccgels_rejects_changed_sign_bit_in_b():
    source = np.eye(2, dtype=np.complex64)
    rhs = np.ones((2, 1), dtype=np.complex64)
    changed = rhs.copy()
    changed.imag[0, 0] = -0.0
    passed, detail = compare.gels_backward_residual(rhs, source, rhs, changed)
    assert not passed and not detail["b_unchanged"]


@pytest.mark.parametrize("shape", [(2,), (2, 1, 1), (1, 1), (3, 1)])
def test_ccgels_rejects_wrong_rhs_dimensions(shape):
    source = np.eye(2, dtype=np.complex64)
    solution = np.ones((2, 1), dtype=np.complex64)
    rhs = np.ones(shape, dtype=np.complex64)
    passed, detail = compare.gels_backward_residual(solution, source, rhs, rhs.copy())
    assert not passed
    assert "shape" in detail["reason"]


def test_ccgels_rejects_modified_or_nonfinite_b_and_solution():
    source, rhs, solution = _gels_system(8, 5)
    changed_b = rhs.copy()
    changed_b[0, 0] += 1
    passed, detail = compare.gels_backward_residual(solution, source, rhs, changed_b)
    assert not passed and not detail["b_unchanged"]
    assert "modified its input B" in detail["reason"]

    nonfinite = solution.copy()
    nonfinite[0, 0] = np.nan
    passed, detail = compare.gels_backward_residual(nonfinite, source, rhs, rhs.copy())
    assert not passed and not detail["finite"]


def _gels_document():
    return {
        "profile": "cli",
        "argv": ["--files", "{m}", "{n}", "{nrhs}", "{device}"],
        "cases": [
            {
                "name": "least_squares",
                "m": 8,
                "n": 5,
                "nrhs": 2,
                "inputs": {
                    "A": {
                        "file": "A_gm.bin",
                        "dtype": "complex64",
                        "shape": ["m", "n"],
                    },
                    "B": {
                        "file": "B_gm.bin",
                        "dtype": "complex64",
                        "shape": ["m", "nrhs"],
                    },
                },
                "outputs": {
                    "X": {
                        "file": "X_gm.bin",
                        "dtype": "complex64",
                        "shape": ["n", "nrhs"],
                        "input": "A",
                        "rhs": "B",
                        "rhs_output": "B_gm.bin",
                        "accuracy": {"strategy": "gels_backward_residual"},
                    }
                },
            }
        ],
    }


def test_ccgels_declaration_requires_distinct_explicit_rhs_readback(tmp_path):
    document = _gels_document()
    for mutate, message in (
        (lambda spec: spec.pop("rhs_output"), "explicit 'rhs_output'"),
        (lambda spec: spec.update(rhs_output="X_gm.bin"), "must differ"),
        (lambda spec: spec.update(rhs="missing"), "needs an 'rhs' input"),
    ):
        broken = copy.deepcopy(document)
        mutate(broken["cases"][0]["outputs"]["X"])
        op_dir = tmp_path / message.replace(" ", "_")
        (op_dir / "st").mkdir(parents=True)
        (op_dir / "st/cases.json").write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            case_decl.load(op_dir)


def test_runner_routes_ccgels_original_and_device_b(tmp_path):
    document = _gels_document()
    op_dir = tmp_path / "ccgels"
    (op_dir / "st").mkdir(parents=True)
    (op_dir / "st/cases.json").write_text(json.dumps(document), encoding="utf-8")
    suite = case_decl.load(op_dir)
    case = suite.cases[0]
    assert runner.build_argv(suite, case, 3) == [
        "--files",
        "8",
        "5",
        "2",
        "3",
    ]
    source, rhs, solution = _gels_system(8, 5)
    for folder in ("input", "output"):
        (tmp_path / folder).mkdir()
    for name, values in (("A_gm.bin", source), ("B_gm.bin", rhs)):
        generator.write_matrix(tmp_path / "input" / name, values, "complex64")
    for name, values in (("X_gm.bin", solution), ("B_gm.bin", rhs)):
        generator.write_matrix(tmp_path / "output" / name, values, "complex64")

    results = runner.compare_cli_case("ccgels", case, tmp_path, case["outputs"])
    assert len(results) == 1 and results[0]["passed"], results

    changed_b = rhs.copy()
    changed_b[0, 0] += 1
    generator.write_matrix(tmp_path / "output/B_gm.bin", changed_b, "complex64")
    results = runner.compare_cli_case("ccgels", case, tmp_path, case["outputs"])
    assert not results[0]["passed"]
    assert "modified its input B" in results[0]["reason"]


def test_complex_declared_accuracy_defaults_use_single_precision_eps():
    for strategy in (
        "q_unitary_residual",
        "ormqr_backward_residual",
        "gels_backward_residual",
    ):
        resolved = case_decl.resolve_accuracy(
            {}, {}, {"accuracy": {"strategy": strategy}}, "complex64", strategy
        )
        assert resolved["eps"] == 2.0**-24
