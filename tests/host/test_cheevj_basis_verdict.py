# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the actual verifier on known valid/invalid Host fixture files."""

import importlib.util
import re
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
VERIFIER = ROOT / "test/cheevj/data/verify_result.py"
SPEC = importlib.util.spec_from_file_location("real_cheevj_verifier", VERIFIER)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_fixture(directory, n, basis, eigenvalues=None):
    """Write a diagonal Host fixture and the candidate eigenbasis."""
    if eigenvalues is None:
        eigenvalues = np.ones(n, dtype=np.float32)
    data = directory / "test/cheevj/data"
    for name in ["input", "output", "golden"]:
        (data / name).mkdir(parents=True, exist_ok=True)
    np.diag(eigenvalues).astype(np.complex64).ravel(order="F").tofile(
        data / "input/A_gm.bin"
    )
    eigenvalues.tofile(data / "golden/W_golden.bin")
    eigenvalues.tofile(data / "output/W_gm.bin")
    basis.astype(np.complex64).ravel(order="F").tofile(data / "output/V_gm.bin")


def actual_cli(directory, n, kind="identity"):
    return subprocess.run(
        [sys.executable, str(VERIFIER), str(n), "V", "L", kind],
        cwd=directory,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "n,damage", [(128, "zero"), (256, "scale"), (256, "duplicate")]
)
def test_cli_rejects_invalid_basis_even_with_zero_eigen_residual(n, damage, tmp_path):
    basis = np.eye(n, dtype=np.complex64)
    if damage == "zero":
        basis[:, 0] = 0.0
    elif damage == "scale":
        basis[:, 0] *= 0.25
    else:
        basis[:, 1] = basis[:, 0]
    # A=I and W=1 make the eigen residual exactly zero even for these invalid
    # columns. A unitary eigenspace basis must still be rejected when damaged.
    write_fixture(tmp_path, n, basis)
    result = actual_cli(tmp_path, n)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "[Failed]" in result.stdout + result.stderr


@pytest.mark.parametrize("n", [8, 128])
def test_cli_accepts_orthonormal_complex_basis(n, tmp_path):
    basis = np.eye(n, dtype=np.complex64)
    basis[:2, :2] = np.asarray([[0.6j, 0.8j], [-0.8, 0.6]], dtype=np.complex64)
    write_fixture(tmp_path, n, basis)
    result = actual_cli(tmp_path, n)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[Success]" in result.stdout + result.stderr


def test_cli_report_routes_to_stdout(tmp_path):
    # issue #665：#661 修复后 verify 脚本声明 stream=sys.stdout，判定文本须落在
    # stdout 且 stderr 为空——合并流断言对日志流劫持不敏感，无法防回归。
    basis = np.eye(8, dtype=np.complex64)
    write_fixture(tmp_path, 8, basis)
    accepted = actual_cli(tmp_path, 8)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr
    assert "[Success]" in accepted.stdout
    assert accepted.stderr == ""
    write_fixture(tmp_path, 8, np.zeros((8, 8), dtype=np.complex64))
    rejected = actual_cli(tmp_path, 8)
    assert rejected.returncode == 1, rejected.stdout + rejected.stderr
    assert "[Failed]" in rejected.stdout
    assert rejected.stderr == ""


def test_cli_exception_path_exits_nonzero(tmp_path):
    # 校验脚本抛异常（如算子失败后 V_gm.bin 缺失）必须以非零退出：build.sh --run 以
    # 退出码判定 PASS，异常路径若退出 0 会被记成"精度校验通过"
    write_fixture(tmp_path, 8, np.eye(8, dtype=np.complex64))
    (tmp_path / "test/cheevj/data/output/V_gm.bin").unlink()
    result = actual_cli(tmp_path, 8)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "[Success]" not in result.stdout + result.stderr


def test_large_probe_branch_accepts_identity_basis():
    basis = np.eye(1025, dtype=np.complex64)
    assert MODULE.orthogonality_error(basis) <= MODULE.ORTHOGONAL_TOL


def test_large_probe_branch_rejects_zero_column():
    basis = np.eye(1025, dtype=np.complex64)
    basis[:, 0] = 0.0
    assert MODULE.orthogonality_error(basis) > MODULE.ORTHOGONAL_TOL


def test_large_branch_rejects_single_non_orthogonal_pair():
    # n>1024 走大阶数分支：仅列 0/1 重叠 0.1（列范数仍为 1），旧的 16 探针估计
    # ≈ 0.1·√2/√1025 = 0.0044 < 1e-2 判过；精确 max|VᴴV − I| 口径必须拒绝
    basis = np.eye(1025, dtype=np.complex64)
    basis[:, 1] += 0.1 * basis[:, 0]
    basis[:, 1] /= np.linalg.norm(basis[:, 1])
    assert MODULE.orthogonality_error(basis) > MODULE.ORTHOGONAL_TOL


def test_large_branch_rejects_sparse_pair_end_to_end(tmp_path):
    # 端到端：A=I、W=1 使残差恒为 0，判定只剩正交性；QR 正交基打坏一对列后必须 rc=1
    n = 1100
    rng = np.random.default_rng(11)
    random = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    basis, _ = np.linalg.qr(random)
    basis = basis.astype(np.complex64)
    basis[:, 1] += 0.1 * basis[:, 0]
    basis[:, 1] /= np.linalg.norm(basis[:, 1])
    write_fixture(tmp_path, n, basis)
    result = actual_cli(tmp_path, n)
    assert result.returncode == 1, result.stdout + result.stderr


def test_large_branch_accepts_qr_basis_end_to_end(tmp_path):
    n = 1100
    rng = np.random.default_rng(12)
    random = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    basis, _ = np.linalg.qr(random)
    write_fixture(tmp_path, n, basis.astype(np.complex64))
    result = actual_cli(tmp_path, n)
    assert result.returncode == 0, result.stdout + result.stderr


def test_eigenvalue_diagnostics_report_effective_tolerance(tmp_path):
    # |out-gold|=0.5 > EIGEN_ATOL 但 <= atol + rtol·|gold|（gold=1000）→ 判 Success；
    # 日志里的允许值必须是真实上界，旧版固定打印 tolerance 5e-3，与 [Success] 矛盾
    n = 2
    eigenvalues = np.array([1000.0, 2000.0], dtype=np.float32)
    write_fixture(tmp_path, n, np.eye(n, dtype=np.complex64), eigenvalues)
    output = tmp_path / "test/cheevj/data/output/W_gm.bin"
    shifted = np.fromfile(output, np.float32) + 0.5
    output.write_bytes(shifted.astype(np.float32).tobytes())
    result = actual_cli(tmp_path, n, "diagonal")
    assert result.returncode == 0, result.stdout + result.stderr
    pattern = r"max eigenvalue abs error: ([-\d.e+]+), allowed: ([-\d.e+]+)"
    match = re.search(pattern, result.stdout)
    assert match, result.stdout
    assert float(match.group(1)) <= float(match.group(2))


def test_small_scale_eigenvalues_are_checked_relative_to_scale(tmp_path):
    # 特征值整体 1e-6 量级、输出整体放大 100 倍：固定 atol=5e-3 下判过（红），
    # 绝对容差随 golden 量级缩放后必须拒绝
    scale = 1e-6
    eigenvalues = np.array([scale, 2 * scale], dtype=np.float32)
    write_fixture(tmp_path, 2, np.eye(2, dtype=np.complex64), eigenvalues)
    output = tmp_path / "test/cheevj/data/output/W_gm.bin"
    output.write_bytes((eigenvalues * 100).astype(np.float32).tobytes())
    result = actual_cli(tmp_path, 2, "diagonal")
    assert result.returncode == 1, result.stdout + result.stderr


def test_nonfinite_basis_is_still_rejected(tmp_path):
    basis = np.eye(128, dtype=np.complex64)
    basis[0, 0] = np.nan
    write_fixture(tmp_path, 128, basis)
    result = actual_cli(tmp_path, 128)
    assert result.returncode == 1, result.stdout + result.stderr
    # 正交性判据自身必须判负并如实打印非有限值，不能只靠残差判据兜底（#1023）
    assert "orthogonality norm: inf" in result.stdout, result.stdout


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
    assert MODULE.orthogonality_error(basis) == float("inf")


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-20, 1e20])
@pytest.mark.parametrize("angle,expected", [(0.0, 0), (0.05, 1)])
def test_residual_verdict_is_scale_independent(tmp_path, scale, angle, expected):
    eigenvalues = np.array([scale, 2 * scale], dtype=np.float32)
    basis = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.complex64,
    )
    write_fixture(tmp_path, 2, basis, eigenvalues)
    result = actual_cli(tmp_path, 2, "diagonal")
    assert result.returncode == expected, result.stdout + result.stderr


def test_readme_tolerance_table_lists_every_tolerance_constant():
    """README 容差表须列出 verify_result.py 定义的全部容差常量（口径调整时同步更新）。"""
    readme = (ROOT / "test" / "cheevj" / "README.md").read_text(encoding="utf-8")
    constants = re.findall(
        r"^([A-Z_]+_(?:TOL|ATOL|RTOL)) = ", VERIFIER.read_text(encoding="utf-8"), re.M
    )
    missing = []
    for name in constants:
        if f"`{name}`" not in readme:
            missing.append(name)
    assert constants and not missing, f"test/cheevj/README.md 容差表缺少：{missing}"
