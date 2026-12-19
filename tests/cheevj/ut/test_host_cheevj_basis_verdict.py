# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Hermitian 特征分解判据回归：直接跑在公共 solver_smoke.compare.eigen_residual 上。

cheevj 已迁入声明式冒烟框架（tests/cheevj/st/cases.json + st/golden.py），旧
``data/verify_result.py`` 随之删除。下面的防护与迁移前逐条对应：损坏基拒绝、
非有限值判负、容差随 golden 量级缩放、升序门、uplo 共轭镜像、结构化乘法核验，
口径见 ``solver_smoke/compare.py`` 的 eigen_residual 段。

迁移中不再保留的旧断言（及其去向）：verify 脚本的 stdout/stderr 路由与异常退出码
（声明框架的 runner/compare 报告回归见 tests/common/test_host_solver_smoke.py）、
.uplo sidecar 错配拒绝（triangle 改由 cases.json 声明，golden 与 input 同源自
st/golden.py 的 keep_requested_triangle，结构上不可能错配）、逐条失配清单打印
（compare 以 detail 的 max_eigenvalue_abs_error / eigen_atol_effective 汇总，缩放
容差判负本身由本文件的量级缩放用例守护）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/common"))
from solver_smoke import cases as smoke_cases  # noqa: E402
from solver_smoke import compare as smoke_compare  # noqa: E402
from solver_smoke import generator as smoke_generator  # noqa: E402

# 声明层默认容差（与 README 容差表同源）：本文件全部判据回归直接复用这张表，
# README 一致性测试据此核对。
EIGEN_ACCURACY = smoke_cases.DEFAULT_ACCURACY["float32"]["eigen_residual"]


def lower_gate(values, reference, matrix, vectors=None, kind=None, **overrides):
    """eigen_residual on a lower-triangle-stored Hermitian input (declaration shape)."""
    accuracy = {"matrix_kind": kind, **EIGEN_ACCURACY, **overrides}
    return smoke_compare.eigen_residual(
        np.asarray(values),
        np.asarray(reference),
        np.asarray(matrix),
        "lower",
        None if vectors is None else np.asarray(vectors),
        accuracy,
    )


@pytest.mark.parametrize(
    "n,damage", [(128, "zero"), (256, "scale"), (256, "duplicate")]
)
def test_rejects_invalid_basis_even_with_zero_eigen_residual(n, damage):
    basis = np.eye(n, dtype=np.complex64)
    if damage == "zero":
        basis[:, 0] = 0.0
    elif damage == "scale":
        basis[:, 0] *= 0.25
    else:
        basis[:, 1] = basis[:, 0]
    # A=I and W=1 make the eigen residual exactly zero even for these invalid
    # columns. A unitary eigenspace basis must still be rejected when damaged.
    passed, detail = lower_gate(
        np.ones(n, dtype=np.float32),
        np.ones(n, dtype=np.float32),
        np.eye(n, dtype=np.complex64),
        basis,
        kind="identity",
    )
    assert not passed, detail
    assert "residual" in detail["reason"] or "orthogonality" in detail["reason"]


@pytest.mark.parametrize("n", [8, 128])
def test_accepts_orthonormal_complex_basis(n):
    basis = np.eye(n, dtype=np.complex64)
    basis[:2, :2] = np.asarray([[0.6j, 0.8j], [-0.8, 0.6]], dtype=np.complex64)
    passed, detail = lower_gate(
        np.ones(n, dtype=np.float32),
        np.ones(n, dtype=np.float32),
        np.eye(n, dtype=np.complex64),
        basis,
        kind="identity",
    )
    assert passed, detail


@pytest.mark.parametrize(
    ("last_output", "last_reference", "reason"),
    [
        (2.0, 2.0, None),
        (float("inf"), 2.0, "non-finite output eigenvalues"),
        (2.0, float("nan"), "non-finite reference eigenvalues"),
    ],
)
def test_values_only_checks_finite_eigenvalues(last_output, last_reference, reason):
    # jobz=N（不声明 aux）：只剩升序与特征值两条判据，非有限的输出或参考直接判负。
    # legacy 的 2e38·I 现算 golden 溢出场景在声明框架下等价呈现为参考数组含非有限值。
    passed, detail = lower_gate(
        np.asarray([0.0, last_output], dtype=np.float32),
        np.asarray([0.0, last_reference], dtype=np.float32),
        np.diag([1.0, 1.0]).astype(np.complex64),
        None,
    )
    if reason is None:
        assert passed, detail
        assert detail["eigenvector_gates"] == "skipped (jobz=N)"
    else:
        assert not passed
        assert reason in detail["reason"], detail


def test_large_probe_branch_accepts_identity_basis():
    basis = np.eye(1025, dtype=np.complex64)
    assert smoke_compare.orthogonality_error(basis) <= EIGEN_ACCURACY["ortho_tol"]


def test_large_probe_branch_rejects_zero_column():
    basis = np.eye(1025, dtype=np.complex64)
    basis[:, 0] = 0.0
    assert smoke_compare.orthogonality_error(basis) > EIGEN_ACCURACY["ortho_tol"]


def test_large_branch_rejects_single_non_orthogonal_pair():
    # n>1024 走列分块精确计算：仅列 0/1 重叠 0.1（列范数仍为 1），旧的 16 探针估计
    # ≈ 0.1·√2/√1025 = 0.0044 < 1e-2 判过；精确 max|VᴴV − I| 口径必须拒绝
    basis = np.eye(1025, dtype=np.complex64)
    basis[:, 1] += 0.1 * basis[:, 0]
    basis[:, 1] /= np.linalg.norm(basis[:, 1])
    assert smoke_compare.orthogonality_error(basis) > EIGEN_ACCURACY["ortho_tol"]


def test_large_branch_rejects_sparse_pair_end_to_end():
    # 端到端：A=I、W=1 使残差恒为 0，判定只剩正交性；QR 正交基打坏一对列后必须判负
    n = 1100
    rng = np.random.default_rng(11)
    random = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    basis, _ = np.linalg.qr(random)
    basis = basis.astype(np.complex64)
    basis[:, 1] += 0.1 * basis[:, 0]
    basis[:, 1] /= np.linalg.norm(basis[:, 1])
    passed, detail = lower_gate(
        np.ones(n, dtype=np.float32),
        np.ones(n, dtype=np.float32),
        np.eye(n, dtype=np.complex64),
        basis,
        kind="identity",
    )
    assert not passed, detail
    assert "orthogonality" in detail["reason"]


def test_large_branch_accepts_qr_basis_end_to_end():
    n = 1100
    rng = np.random.default_rng(12)
    random = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    basis, _ = np.linalg.qr(random)
    passed, detail = lower_gate(
        np.ones(n, dtype=np.float32),
        np.ones(n, dtype=np.float32),
        np.eye(n, dtype=np.complex64),
        basis.astype(np.complex64),
        kind="identity",
    )
    assert passed, detail


def test_large_finite_eigenvalue_mismatch_has_finite_diagnostics():
    golden = np.array([-3e38], dtype=np.float32)
    passed, detail = lower_gate(-golden, golden, np.diag(golden).astype(np.complex64))
    assert not passed, detail
    assert detail["finite"] and not detail["eigenvalues_passed"], detail
    assert detail["max_eigenvalue_abs_error"] == pytest.approx(
        2 * abs(float(golden[0]))
    )
    assert detail["max_eigenvalue_rel_error"] == pytest.approx(2.0)


def test_widely_separated_sorted_eigenvalues_do_not_overflow():
    eigenvalues = np.array([-3e38, 3e38], dtype=np.float32)
    matrix = np.diag(eigenvalues).astype(np.complex64)
    # The adjacent difference exceeds float32 even though both entries are finite.
    with np.errstate(over="raise"):
        passed, detail = lower_gate(eigenvalues, eigenvalues, matrix)
    assert passed and detail["sorted_ascending"], detail
    assert detail["max_eigenvalue_abs_error"] == 0.0


def test_eigenvalue_diagnostics_report_effective_tolerance():
    # |out-gold|=0.5 > eigen_atol 但 <= atol + rtol·|gold|（gold=1000）→ 判过；
    # detail 里的允许上界必须是真实缩放后的值，固定 5e-3 的旧打印与判过矛盾（#852）
    eigenvalues = np.array([1000.0, 2000.0], dtype=np.float32)
    output = eigenvalues + np.float32(0.5)
    passed, detail = lower_gate(
        output,
        eigenvalues,
        np.diag(eigenvalues).astype(np.complex64),
        np.eye(2, dtype=np.complex64),
        kind="diagonal",
    )
    assert passed, detail
    allowed = detail["eigen_atol_effective"] + detail["eigen_rtol"] * float(
        np.max(np.abs(eigenvalues))
    )
    assert 0.0 < detail["max_eigenvalue_abs_error"] <= allowed, detail


def test_small_scale_eigenvalues_are_checked_relative_to_scale():
    # 绝对容差随 golden 量级缩放：特征值整体 1e-6 量级（n=128）、仅最后一个输出特征值
    # 偏大 5%，残差 5e-8/(1e-6·√128) ≈ 4.4e-3 仍在 1e-2 内、基正交、升序不变，判负只能
    # 来自特征值比较。回退成固定 atol=5e-3 后容差比特征值本身大三个数量级，任何输出
    # 都能通过。旧夹具把输出整体放大 100 倍，残差超限而被更早的残差判据拒绝，从未触达
    # 本分支
    n = 128
    golden = np.full(n, 1e-6, dtype=np.float32)
    output = golden.copy()
    output[-1] = np.float32(1.05e-6)
    passed, detail = lower_gate(
        output,
        golden,
        np.diag(golden).astype(np.complex64),
        np.eye(n, dtype=np.complex64),
        kind="diagonal",
    )
    assert not passed, detail
    assert "eigenvalues" in detail["reason"]
    # 夹具自检：残差判据必须放行，证明判负确实来自特征值比较而不是更早的残差判据
    assert detail["residual_passed"], detail
    assert detail["eigenvector_residual"] <= EIGEN_ACCURACY["residual_tol"]


def test_nonfinite_basis_is_still_rejected():
    basis = np.eye(128, dtype=np.complex64)
    basis[0, 0] = np.nan
    passed, detail = lower_gate(
        np.ones(128, dtype=np.float32),
        np.ones(128, dtype=np.float32),
        np.eye(128, dtype=np.complex64),
        basis,
        kind="identity",
    )
    assert not passed, detail
    # 正交性判据自身必须判负并如实报告非有限值，不能只靠残差判据兜底（#1023）
    assert detail["orthogonality_error"] == float("inf")
    assert not detail["orthogonality_passed"]


@pytest.mark.parametrize(
    "n,damage", [(4, "all"), (1025, "first"), (300, "later_block")]
)
def test_orthogonality_error_rejects_non_finite_basis(n, damage):
    # 内建 max 的 NaN 比较恒为 False：max(0.0, nan) == 0.0，含 NaN 的基曾被
    # 本判据判成"完全正交"（返回 0.0，#1023）；非有限值现在统一返回 inf
    basis = np.eye(n, dtype=np.complex64)
    if damage == "all":
        basis[:] = np.nan
    elif damage == "first":
        basis[0, 0] = np.nan
    else:
        basis[0, n - 1] = np.nan  # 只落在第二个 256 列块
    assert smoke_compare.orthogonality_error(basis) == float("inf")


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-20, 1e20])
@pytest.mark.parametrize("angle,expected", [(0.0, True), (0.05, False)])
def test_residual_verdict_is_scale_independent(scale, angle, expected):
    eigenvalues = np.array([scale, 2 * scale], dtype=np.float32)
    basis = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.complex64,
    )
    passed, detail = lower_gate(
        eigenvalues,
        eigenvalues,
        np.diag(eigenvalues).astype(np.complex64),
        basis,
        kind="diagonal",
    )
    assert passed is expected, detail


def test_readme_tolerance_table_lists_every_eigen_tolerance():
    """中英 README 容差表须各自列出 eigen_residual 的全部默认容差键（口径调整时同步更新）。"""
    for readme_path in (
        ROOT / "tests" / "cheevj" / "README.md",
        ROOT / "tests" / "cheevj" / "README_en.md",
    ):
        readme = readme_path.read_text(encoding="utf-8")
        missing = []
        for name in EIGEN_ACCURACY:
            if f"`{name}`" not in readme:
                missing.append(name)
        assert EIGEN_ACCURACY and not missing, (
            f"tests/cheevj/{readme_path.name} 容差表缺少：{missing}"
        )


def test_eigenvalue_mismatch_alone_fails_the_verdict():
    # 判定链末端的 eigen_ok：A=I（n=128）仅最后一个输出特征值偏大 5%，残差 0.05/√128
    # ≈ 4.4e-3 仍在 1e-2 内、基完全正交、升序不变，判负只能来自特征值比较。eigen_ok
    # 被从合取里去掉后本用例会误判通过
    n = 128
    output = np.ones(n, dtype=np.float32)
    output[-1] = np.float32(1.05)
    passed, detail = lower_gate(
        output,
        np.ones(n, dtype=np.float32),
        np.eye(n, dtype=np.complex64),
        np.eye(n, dtype=np.complex64),
        kind="identity",
    )
    assert not passed, detail
    assert "eigenvalues" in detail["reason"]


def test_descending_near_degenerate_pair_fails_the_verdict():
    # 判定链里的 sorted_ok：golden [1.0, 1.0005] 以降序 [1.0005, 1.0] 返回、V 同步交换
    # 两列。A=diag(golden) 下残差恰为 0、两两正交、特征值偏差 5e-4 也在容差内，判负
    # 只能来自升序检查。sorted_ok 被从合取里去掉后本用例会误判通过
    eigenvalues = np.array([1.0, 1.0005], dtype=np.float32)
    swap = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex64)
    passed, detail = lower_gate(
        eigenvalues[::-1],
        eigenvalues,
        np.diag(eigenvalues).astype(np.complex64),
        swap,
        kind="diagonal",
    )
    assert not passed, detail
    assert "ordering" in detail["reason"]
    assert not detail["sorted_ascending"]


def test_uplo_upper_rebuilds_lower_triangle_by_conjugate_mirror():
    # triangle=upper 的共轭镜像（reconstruct_hermitian）：A=[[0, i], [-i, 0]] 的精确
    # 特征对（W=-1/+1，V 的列为 [-i, 1]/√2 与 [i, 1]/√2）只存上三角。镜像若丢了共轭，
    # 还原出的 A'=[[0, i], [i, 0]] 对称但非 Hermitian，精确特征基的残差达 √2，判负
    golden = np.array([-1.0, 1.0], dtype=np.float32)
    basis = np.asarray([[1j, 1j], [-1, 1]], dtype=np.complex64) / np.sqrt(2)
    upper = np.asarray([[0.0, 1j], [0.0, 0.0]], dtype=np.complex64)
    accuracy = {"matrix_kind": "random_hermitian", **EIGEN_ACCURACY}
    passed, detail = smoke_compare.eigen_residual(
        golden, golden, upper, "upper", basis, accuracy
    )
    assert passed, detail


@pytest.mark.parametrize("jobz,uplo", [("N", "U"), ("V", "L")])
def test_large_random_golden_matches_stored_triangle(jobz, uplo):
    golden = smoke_generator.load_golden(ROOT / "tests/cheevj")
    n = golden.EXACT_EIGH_LIMIT + 1
    case = {"n": n, "jobz": jobz, "uplo": uplo, "matrix_kind": "random_hermitian"}
    inputs = golden.gen_inputs(case, None)
    values = golden.golden(case, inputs)[golden.GOLDEN_W_FILE]
    expected = np.linalg.eigvalsh(inputs["A"].astype(np.complex128), UPLO=uplo)
    assert values.dtype == np.float32
    np.testing.assert_allclose(values, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "jobz,uplo,kind,message",
    [
        ("X", "L", "identity", "jobz must be N or V"),
        ("V", "X", "identity", "uplo must be L or U"),
        ("V", "L", "bogus", "matrix kind must be one of"),
    ],
)
def test_declarations_reject_unknown_jobz_uplo_and_matrix_kind(
    tmp_path, jobz, uplo, kind, message
):
    # 参数校验迁移到声明层（#458 防护不丢）：未知 jobz / uplo / matrix kind 必须报错。
    # st/golden.py 的 _case_geometry 拒绝非法 jobz/uplo，resolve_kind 与 cases 的
    # accuracy.matrix_kind 白名单双重拒绝未知矩阵类型。
    golden = smoke_generator.load_golden(ROOT / "tests/cheevj")
    case = {"n": 8, "jobz": jobz, "uplo": uplo, "matrix_kind": kind}
    with pytest.raises(ValueError, match=message):
        golden._case_geometry(case)
    # 声明层的 accuracy.matrix_kind 白名单同样拒绝未知类型
    broken = {
        "profile": "cli",
        "argv": ["{device}"],
        "cases": [
            {
                "name": "x",
                "inputs": {
                    "A": {
                        "file": "A.bin",
                        "dtype": "complex64",
                        "shape": [8, 8],
                    }
                },
                "outputs": {
                    "W": {
                        "file": "W.bin",
                        "dtype": "float32",
                        "shape": [8],
                        "input": "A",
                        "golden": "Wg.bin",
                        "triangle": "lower",
                        "accuracy": {
                            "strategy": "eigen_residual",
                            "matrix_kind": "bogus",
                        },
                    }
                },
            }
        ],
    }
    (tmp_path / "st").mkdir()
    (tmp_path / "st" / "cases.json").write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="matrix_kind"):
        smoke_cases.load(tmp_path)


@pytest.mark.parametrize("angle,expected", [(0.0, True), (0.4, False)])
def test_eigenvector_residual_with_subnormal_scale(angle, expected):
    eigenvalues = np.array(
        [0, np.finfo(np.float32).smallest_subnormal], dtype=np.float32
    )
    c, s = np.cos(angle), np.sin(angle)
    passed, detail = lower_gate(
        eigenvalues,
        eigenvalues,
        np.diag(eigenvalues).astype(np.complex64),
        np.array([[c, -s], [s, c]], dtype=np.complex64),
        kind="diagonal",
    )
    assert passed is expected, detail
