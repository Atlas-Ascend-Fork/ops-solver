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
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
VERIFIER = ROOT / "tests/cheevj/data/verify_result.py"
SPEC = importlib.util.spec_from_file_location("real_cheevj_verifier", VERIFIER)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_fixture(directory, n, basis, eigenvalues=None):
    """Write a diagonal Host fixture and the candidate eigenbasis."""
    if eigenvalues is None:
        eigenvalues = np.ones(n, dtype=np.float32)
    data = directory / "tests/cheevj/data"
    for name in ["input", "output", "golden"]:
        (data / name).mkdir(parents=True, exist_ok=True)
    np.diag(eigenvalues).astype(np.complex64).ravel(order="F").tofile(
        data / "input/A_gm.bin"
    )
    eigenvalues.tofile(data / "golden/W_golden.bin")
    eigenvalues.tofile(data / "output/W_gm.bin")
    basis.astype(np.complex64).ravel(order="F").tofile(data / "output/V_gm.bin")


def actual_cli(directory, n, kind="identity", jobz="V", uplo="L"):
    return subprocess.run(
        [sys.executable, str(VERIFIER), str(n), jobz, uplo, kind],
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


@pytest.mark.parametrize(
    ("scale", "last_eigenvalue", "diagnostic"),
    [
        (1.0, 2.0, "[Success]"),
        (2e38, np.inf, "Non-finite output eigenvalues"),
        (2e38, 2.0, "Non-finite reference eigenvalues"),
    ],
)
def test_values_only_checks_finite_eigenvalues(
    tmp_path, scale, last_eigenvalue, diagnostic
):
    write_fixture(tmp_path, 2, np.eye(2, dtype=np.complex64))
    data = tmp_path / "tests/cheevj/data"
    (data / "golden/W_golden.bin").unlink()
    np.full((2, 2), scale, dtype=np.complex64).ravel(order="F").tofile(
        data / "input/A_gm.bin"
    )
    np.asarray([0, last_eigenvalue], dtype=np.float32).tofile(data / "output/W_gm.bin")

    result = actual_cli(tmp_path, 2, kind="random_hermitian", jobz="N")
    assert result.returncode == (0 if diagnostic == "[Success]" else 1)
    assert diagnostic in result.stdout, result.stdout + result.stderr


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
    (tmp_path / "tests/cheevj/data/output/V_gm.bin").unlink()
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
    output = tmp_path / "tests/cheevj/data/output/W_gm.bin"
    shifted = np.fromfile(output, np.float32) + 0.5
    output.write_bytes(shifted.astype(np.float32).tobytes())
    result = actual_cli(tmp_path, n, "diagonal")
    assert result.returncode == 0, result.stdout + result.stderr
    pattern = r"max eigenvalue abs error: ([-\d.e+]+), allowed: ([-\d.e+]+)"
    match = re.search(pattern, result.stdout)
    assert match, result.stdout
    assert float(match.group(1)) <= float(match.group(2))


def test_small_scale_eigenvalues_are_checked_relative_to_scale(tmp_path):
    # 绝对容差随 golden 量级缩放：特征值整体 1e-6 量级（n=128）、仅最后一个输出特征值
    # 偏大 5%，残差 5e-8/(1e-6·√128) ≈ 4.4e-3 仍在 1e-2 内、基正交、升序不变，判负只能
    # 来自特征值比较。回退成固定 atol=5e-3 后容差比特征值本身大三个数量级，任何输出
    # 都能通过（打印 [Success] 退出 0）。旧夹具把输出整体放大 100 倍，残差超限而被
    # 更早的残差判据拒绝，从未触达本分支
    n = 128
    golden = np.full(n, 1e-6, dtype=np.float32)
    output = golden.copy()
    output[-1] = np.float32(1.05e-6)
    write_fixture(tmp_path, n, np.eye(n, dtype=np.complex64), golden)
    (tmp_path / "tests/cheevj/data/output/W_gm.bin").write_bytes(output.tobytes())
    result = actual_cli(tmp_path, n, "diagonal")
    assert result.returncode == 1, result.stdout + result.stderr
    # 夹具自检：残差判据必须放行，证明判负确实来自特征值比较而不是更早的残差判据
    residual = float(re.search(r"residual norm: (\S+), tolerance", result.stdout)[1])
    assert residual <= MODULE.RESIDUAL_TOL, result.stdout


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
    readme = (ROOT / "tests" / "cheevj" / "README.md").read_text(encoding="utf-8")
    constants = re.findall(
        r"^([A-Z_]+_(?:TOL|ATOL|RTOL)) = ", VERIFIER.read_text(encoding="utf-8"), re.M
    )
    missing = []
    for name in constants:
        if f"`{name}`" not in readme:
            missing.append(name)
    assert constants and not missing, f"tests/cheevj/README.md 容差表缺少：{missing}"


def test_eigenvalue_mismatch_alone_fails_the_verdict(tmp_path):
    # 判定链末端的 eigen_ok：A=I（n=128）仅最后一个输出特征值偏大 5%，残差 0.05/√128
    # ≈ 4.4e-3 仍在 1e-2 内、基完全正交、升序不变，判负只能来自特征值比较。eigen_ok
    # 被从合取里去掉后本用例打印 [Success] 并退出 0
    n = 128
    output = np.ones(n, dtype=np.float32)
    output[-1] = np.float32(1.05)
    write_fixture(tmp_path, n, np.eye(n, dtype=np.complex64))
    (tmp_path / "tests/cheevj/data/output/W_gm.bin").write_bytes(output.tobytes())
    result = actual_cli(tmp_path, n, "identity")
    assert result.returncode == 1, result.stdout + result.stderr


def test_descending_near_degenerate_pair_fails_the_verdict(tmp_path):
    # 判定链里的 sorted_ok：golden [1.0, 1.0005] 以降序 [1.0005, 1.0] 返回、V 同步交换
    # 两列。A=diag(golden) 下残差恰为 0、两两正交、特征值偏差 5e-4 也在容差内，判负
    # 只能来自升序检查。sorted_ok 被从合取里去掉后本用例打印 [Success] 并退出 0
    eigenvalues = np.array([1.0, 1.0005], dtype=np.float32)
    swap = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex64)
    write_fixture(tmp_path, 2, swap, eigenvalues)
    (tmp_path / "tests/cheevj/data/output/W_gm.bin").write_bytes(
        eigenvalues[::-1].tobytes()
    )
    result = actual_cli(tmp_path, 2, "diagonal")
    assert result.returncode == 1, result.stdout + result.stderr


def test_uplo_upper_rebuilds_lower_triangle_by_conjugate_mirror(tmp_path):
    # uplo=U 的共轭镜像（reconstruct_hermitian_from_uplo）：A=[[0, i], [-i, 0]] 的精确
    # 特征对（W=-1/+1，V 的列为 [i, -1]/√2 与 [i, 1]/√2）只存上三角。镜像若丢了共轭，
    # 还原出的 A'=[[0, i], [i, 0]] 对称但非 Hermitian，精确特征基的残差达 √2，
    # 被判 [Failed] 退出 1
    basis = np.asarray([[1j, 1j], [-1, 1]], dtype=np.complex64) / np.sqrt(2)
    write_fixture(tmp_path, 2, basis, np.array([-1.0, 1.0], dtype=np.float32))
    upper = np.asarray([[0, 1j], [0, 0]], dtype=np.complex64)
    (tmp_path / "tests/cheevj/data/input/A_gm.bin").write_bytes(
        upper.ravel(order="F").tobytes()
    )
    result = actual_cli(tmp_path, 2, "random_hermitian", uplo="U")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "jobz,uplo,kind,message",
    [
        ("X", "L", "identity", "jobz must be N or V"),
        ("V", "X", "identity", "uplo must be L or U"),
        ("V", "L", "bogus", "matrix kind must be one of"),
    ],
)
def test_cli_rejects_unknown_jobz_uplo_and_matrix_kind(
    tmp_path, jobz, uplo, kind, message
):
    # CLI 参数校验：未知 jobz / uplo / matrix kind 必须以非零退出并点名合法取值（#458）。
    # 校验被回退后，在合法的 identity 夹具上未知 jobz 被当作 N（跳过特征向量检查）、
    # 未知 uplo 被当作 L、未知 kind 静默回落到 random_hermitian，均打印 [Success] 退出 0
    write_fixture(tmp_path, 8, np.eye(8, dtype=np.complex64))
    result = actual_cli(tmp_path, 8, kind, jobz, uplo)
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stdout, result.stdout + result.stderr
    assert "[Success]" not in result.stdout


@pytest.mark.parametrize(
    "scale,damaged",
    [(1.0, [127]), (1e-6, [0]), (1.0, "all")],
)
def test_eigenvalue_mismatch_listing_uses_the_verdict_tolerance(
    tmp_path, scale, damaged
):
    # 失配清单 print_eigenvalue_mismatches 必须与判定共用缩放后的 eigen_atol：特征值整体 1e-6 量级时判定
    # atol = 5e-3·1e-6，唯一一个偏大 5% 的输出判负；清单若仍按固定 EIGEN_ATOL=5e-3 做 isclose，会把它
    # 当成"在容差内"而不列出——判负报告里一行失配明细都没有。清单须恰好列出越限的下标（最多 32 个）
    n = 128
    golden = np.full(n, scale, dtype=np.float32)
    output = golden.copy()
    for index in range(n) if damaged == "all" else damaged:
        output[index] = np.float32(scale * 1.05)
    write_fixture(tmp_path, n, np.eye(n, dtype=np.complex64), golden)
    (tmp_path / "tests/cheevj/data/output/W_gm.bin").write_bytes(output.tobytes())
    result = actual_cli(tmp_path, n, "diagonal")
    assert result.returncode == 1, result.stdout + result.stderr
    listed = re.findall(r"eigenvalue index: (\d{8})", result.stdout)
    expected = range(32) if damaged == "all" else damaged
    assert listed == [f"{index:08d}" for index in expected], result.stdout


@pytest.mark.parametrize("generated_uplo", ["L", "U"])
def test_cli_rejects_golden_from_the_other_triangle(generated_uplo, tmp_path):
    data = tmp_path / "tests/cheevj/data"
    data.mkdir(parents=True)
    generator = data / "gen_data.py"
    shutil.copyfile(VERIFIER.with_name("gen_data.py"), generator)
    subprocess.run(
        [sys.executable, str(generator), "8", "N", generated_uplo],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    output = data / "output"
    output.mkdir()
    shutil.copyfile(data / "golden/W_golden.bin", output / "W_gm.bin")
    correct = actual_cli(tmp_path, 8, jobz="N", uplo=generated_uplo)
    assert correct.returncode == 0, correct.stdout + correct.stderr

    other_uplo = "U" if generated_uplo == "L" else "L"
    wrong = actual_cli(tmp_path, 8, jobz="N", uplo=other_uplo)
    assert wrong.returncode == 1
    assert "does not match requested UPLO" in wrong.stdout


@pytest.mark.parametrize("angle,expected", [(0.0, 0), (0.4, 1)])
def test_eigenvector_residual_with_subnormal_scale(tmp_path, angle, expected):
    eigenvalues = np.array(
        [0, np.finfo(np.float32).smallest_subnormal], dtype=np.float32
    )
    c, s = np.cos(angle), np.sin(angle)
    write_fixture(tmp_path, 2, np.array([[c, -s], [s, c]]), eigenvalues)
    result = actual_cli(tmp_path, 2, "diagonal")
    assert result.returncode == expected, result.stdout + result.stderr
