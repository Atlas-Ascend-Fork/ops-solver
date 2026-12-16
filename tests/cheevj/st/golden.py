# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-side data construction for the declared cheevj smoke suite.

逐字节复现旧 ``data/gen_data.py`` 的输入构造与参考谱：九种 ``matrix_kind`` 构造器
（random_hermitian / diagonal / identity / circulant / sparse_2x2 / repeated /
clustered / tiny / cross_scale）原样移植，固定种子 ``42`` 与 ``np.random.default_rng``
的消费次序保持一致，保证设备侧行为与存量文件用例可直接对照。输入 ``A`` 只保留声明
三角（另一侧置零），由框架按行主序落盘；``cheevj_test.cpp`` 读入后做存储序置换，
接口仍以列主序消费同一 Hermitian 三角。

参考只产特征值谱 ``W_golden.bin``（CPU ``eigh``/``eigvalsh``，与 legacy 的
``EXACT_EIGH_LIMIT`` 口径一致：声明用例 n ≤ 32 恒走该分支）；特征向量不产 golden
——复数特征向量在简并子空间内不唯一，改由 ``compare.eigen_residual`` 的后向判据
（残差 + 正交性）覆盖，见 cases.json 的 accuracy 声明。
"""

import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

STORAGE_DTYPE = "complex64"
# 旧 gen_data.py 的固定种子：设备侧行为对齐的前提，勿随意改动。
LEGACY_SEED = 42
# 旧 gen_data.py 的精确参考阈值：n 超过该值时改用构造器解析谱；声明用例全部 n <= 32，
# 保留常量以便未来扩量大 n 用例时口径不漂移。
EXACT_EIGH_LIMIT = 128
GOLDEN_W_FILE = "W_golden.bin"


def keep_requested_triangle(matrix, uplo):
    input_matrix = matrix.copy()
    for column in range(matrix.shape[0]):
        if uplo == "U":
            input_matrix[slice(column + 1, None), column] = np.complex64(0.0 + 0.0j)
        else:
            input_matrix[:column, column] = np.complex64(0.0 + 0.0j)
    return input_matrix


def force_hermitian(matrix):
    matrix = ((matrix + matrix.conj().T) * 0.5).astype(np.complex64)
    diag = np.diag_indices(matrix.shape[0])
    matrix[diag] = matrix[diag].real.astype(np.float32)
    return matrix


def make_random_hermitian_matrix(n, seed):
    rng = np.random.default_rng(seed)
    real = rng.standard_normal((n, n), dtype=np.float32)
    imag = rng.standard_normal((n, n), dtype=np.float32)
    random_matrix = real + 1j * imag

    q, _ = np.linalg.qr(random_matrix.astype(np.complex64))
    eigenvalues = np.linspace(-float(n), float(n), n, dtype=np.float32)
    if n > 1:
        eigenvalues += rng.uniform(-0.05, 0.05, n).astype(np.float32)
        eigenvalues.sort()

    matrix = q @ np.diag(eigenvalues.astype(np.float32)) @ q.conj().T
    return force_hermitian(matrix), None


def make_diagonal_matrix(n, seed):
    del seed
    if n == 1:
        eigenvalues = np.array([-0.75], dtype=np.float32)
    else:
        eigenvalues = np.linspace(
            -float(n) * 0.25, float(n) * 0.25, n, dtype=np.float32
        )
    return np.diag(eigenvalues).astype(np.complex64), eigenvalues


def make_identity_matrix(n, seed):
    del seed
    eigenvalues = np.ones(n, dtype=np.float32)
    return np.eye(n, dtype=np.complex64), eigenvalues


def make_circulant_matrix(n, seed):
    rng = np.random.default_rng(seed)
    eigenvalues = np.linspace(-float(n), float(n), n, dtype=np.float32)
    if n > 1:
        eigenvalues += rng.uniform(-0.125, 0.125, n).astype(np.float32)
        eigenvalues.sort()

    first_column = np.fft.ifft(eigenvalues).astype(np.complex64)
    matrix = np.empty((n, n), dtype=np.complex64)
    rows = np.arange(n)
    for column in range(n):
        matrix[:, column] = first_column[(rows - column) % n]
    diagonal = np.diag_indices(n)
    matrix[diagonal] = matrix[diagonal].real.astype(np.float32)
    return matrix, eigenvalues


def make_2x2_hermitian_block(lambda0, lambda1, theta, phase_angle):
    c = np.float32(np.cos(theta))
    s = np.float32(np.sin(theta))
    phase = np.complex64(np.cos(phase_angle) + 1j * np.sin(phase_angle))
    unitary = np.array(
        [[c, s * phase], [-s * np.conj(phase), c]],
        dtype=np.complex64,
    )
    spectrum = np.diag(np.array([lambda0, lambda1], dtype=np.float32)).astype(
        np.complex64
    )
    return unitary @ spectrum @ unitary.conj().T


def make_block_hermitian_matrix(eigenvalues, seed):
    rng = np.random.default_rng(seed)
    n = eigenvalues.size
    matrix = np.zeros((n, n), dtype=np.complex64)
    block_order = np.arange(n)
    if n > 2:
        rng.shuffle(block_order)

    for out_index in range(0, n - 1, 2):
        eig0 = eigenvalues[block_order[out_index]]
        eig1 = eigenvalues[block_order[out_index + 1]]
        theta = rng.uniform(0.25, 0.95)
        phase_angle = rng.uniform(-np.pi, np.pi)
        block_slice = slice(out_index, out_index + 2)
        matrix[block_slice, block_slice] = make_2x2_hermitian_block(
            eig0,
            eig1,
            theta,
            phase_angle,
        )

    if n % 2 == 1:
        matrix[-1, -1] = np.complex64(eigenvalues[block_order[-1]])

    return force_hermitian(matrix), np.sort(eigenvalues.astype(np.float32))


def make_sparse_2x2_matrix(n, seed):
    rng = np.random.default_rng(seed)
    eigenvalues = np.arange(n, dtype=np.float32) - np.float32(n // 2)
    matrix = np.diag(eigenvalues).astype(np.complex64)
    if n > 1:
        lambda0 = np.float32(-(n // 2) - 2)
        lambda1 = np.float32(-(n // 2) - 1)
        theta = rng.uniform(0.25, 0.95)
        phase_angle = rng.uniform(-np.pi, np.pi)
        matrix[:2, :2] = make_2x2_hermitian_block(lambda0, lambda1, theta, phase_angle)
        eigenvalues[:2] = (lambda0, lambda1)
    return force_hermitian(matrix), np.sort(eigenvalues)


def make_repeated_eigenvalue_matrix(n, seed):
    base = np.array([-3.0, -0.5, 1.25, 2.75], dtype=np.float32)
    eigenvalues = np.resize(base, n).astype(np.float32)
    return make_block_hermitian_matrix(eigenvalues, seed)


def make_clustered_matrix(n, seed):
    indexes = np.arange(n, dtype=np.float32)
    cluster_ids = np.floor(indexes / 4.0)
    offsets = np.mod(indexes, 4.0) * np.float32(1.0e-3)
    if n == 1:
        eigenvalues = np.array([0.0], dtype=np.float32)
    else:
        cluster_center = (float(cluster_ids[0]) + float(cluster_ids[-1])) * 0.5
        eigenvalues = (
            (cluster_ids - cluster_center) * np.float32(1.5) + offsets
        ).astype(np.float32)
    return make_block_hermitian_matrix(eigenvalues, seed)


def make_tiny_matrix(n, seed):
    del seed
    if n == 1:
        eigenvalues = np.array([-1.25], dtype=np.float32)
        return np.array([[-1.25 + 0.0j]], dtype=np.complex64), eigenvalues
    if n == 2:
        matrix = np.array(
            [[2.0 + 0.0j, -0.75 + 0.5j], [-0.75 - 0.5j, -1.0 + 0.0j]],
            dtype=np.complex64,
        )
        return force_hermitian(matrix), None
    raise ValueError("tiny matrix kind is only valid for n=1 or n=2")


def make_cross_scale_matrix(n, seed):
    base = np.array([1e-8, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e8], dtype=np.float32)
    eigenvalues = np.resize(base, n).astype(np.float32)
    eigenvalues.sort()
    rng = np.random.default_rng(seed)
    real = rng.standard_normal((n, n), dtype=np.float32)
    imag = rng.standard_normal((n, n), dtype=np.float32)
    unitary, _ = np.linalg.qr((real + 1j * imag).astype(np.complex64))
    matrix = unitary @ np.diag(eigenvalues) @ unitary.conj().T
    return force_hermitian(matrix), eigenvalues


MATRIX_KIND_BUILDERS = {
    "random_hermitian": make_random_hermitian_matrix,
    "diagonal": make_diagonal_matrix,
    "identity": make_identity_matrix,
    "circulant": make_circulant_matrix,
    "sparse_2x2": make_sparse_2x2_matrix,
    "repeated": make_repeated_eigenvalue_matrix,
    "clustered": make_clustered_matrix,
    "tiny": make_tiny_matrix,
    "cross_scale": make_cross_scale_matrix,
}


def resolve_kind(value):
    """Validate the declared canonical matrix_kind name."""
    kind = (value or "random_hermitian").strip().lower()
    if kind not in MATRIX_KIND_BUILDERS:
        raise ValueError(
            f"matrix kind must be one of {sorted(MATRIX_KIND_BUILDERS)}, got {value}"
        )
    return kind


def make_matrix(n, seed, kind):
    return MATRIX_KIND_BUILDERS[kind](n, seed)


def reconstruct_full_hermitian(kept, uplo):
    """Rebuild the stored triangle into the full Hermitian matrix (conj mirror).

    与 ``compare.reconstruct_hermitian`` 同一口径：对角强制实数，声明侧的镜像
    复制回另一侧。keep_requested_triangle 只清零非声明侧，重建结果与构造器
    原始矩阵逐字节一致。
    """
    matrix = np.array(kept, copy=True)
    order = int(matrix.shape[0])
    diagonal = np.diag_indices(order)
    matrix[diagonal] = matrix[diagonal].real
    if uplo == "U":
        rows, columns = np.triu_indices(order, 1)
        matrix[columns, rows] = np.conj(matrix[rows, columns])
    else:
        rows, columns = np.tril_indices(order, -1)
        matrix[columns, rows] = np.conj(matrix[rows, columns])
    return matrix


def _case_geometry(case):
    n = int(case["n"])
    if n <= 0:
        raise ValueError("n must be greater than 0")
    jobz = str(case.get("jobz", "V")).upper()
    uplo = str(case.get("uplo", "L")).upper()
    if jobz not in {"N", "V"}:
        raise ValueError(f"jobz must be N or V, got {case.get('jobz')!r}")
    if uplo not in {"L", "U"}:
        raise ValueError(f"uplo must be L or U, got {case.get('uplo')!r}")
    return n, jobz, uplo, resolve_kind(case.get("matrix_kind"))


def gen_inputs(case, rng):
    """Reproduce the legacy Hermitian input byte for byte (declared triangle only).

    ``rng`` 由框架按用例 seed 构造；本算子的历史数据固定使用 ``default_rng(42)``
    的独立实例，构造器内部按 LEGACY_SEED（可被用例 ``seed`` 键覆盖）自建实例，故
    忽略入参，与 cgeqrf/cgetrf 等声明式套件保持同一「复现存量构造」口径。
    """
    del rng
    n, _, uplo, kind = _case_geometry(case)
    seed = int(case.get("seed", LEGACY_SEED))
    matrix, _ = make_matrix(n, seed, kind)
    return {"A": np.ascontiguousarray(keep_requested_triangle(matrix, uplo))}


def golden(case, inputs):
    """CPU eigenvalue spectrum of the declared triangle's Hermitian matrix."""
    n, jobz, uplo, kind = _case_geometry(case)
    matrix = reconstruct_full_hermitian(inputs["A"], uplo)
    seed = int(case.get("seed", LEGACY_SEED))
    exact_eigenvalues = None
    if kind == "cross_scale" or (kind == "random_hermitian" and n > EXACT_EIGH_LIMIT):
        # Random Hermitian inputs have no analytic spectrum from the builder.
        # Use the spectrum of the complex64 matrix passed to the operator.
        eigenvalues = np.linalg.eigvalsh(matrix.astype(np.complex128))
    elif n <= EXACT_EIGH_LIMIT:
        if jobz == "N":
            eigenvalues = np.linalg.eigvalsh(matrix)
        else:
            eigenvalues = np.linalg.eigh(matrix)[0]
    else:
        _, exact_eigenvalues = make_matrix(n, seed, kind)
        eigenvalues = np.sort(exact_eigenvalues.astype(np.float32))
    return {GOLDEN_W_FILE: np.asarray(eigenvalues, dtype=np.float32)}


def write_golden_binding(data_dir, inputs, references):
    """Bind the reference spectrum to the stored triangle, including jobz=N."""
    matrix = np.ascontiguousarray(inputs["A"], dtype=np.complex64)
    spectrum = np.ascontiguousarray(references[GOLDEN_W_FILE], dtype=np.float32)
    (data_dir / "golden" / GOLDEN_W_FILE).with_suffix(".sha256").write_text(
        f"{sha256(matrix).hexdigest()} {sha256(spectrum).hexdigest()}\n",
        encoding="ascii",
    )


def _manual_main(argv):
    """手动准备单组输入/参考（性能门等任意规模场景），复现旧 gen_data.py 的命令行。

    ``golden.py [n] [jobz] [uplo] [seed] [matrix_kind]``：seed 是脚本名后的第 4 个
    参数，默认 42；矩阵类型是第 5 个参数。产物写入 ``assets/data``（行主序，
    cheevj_test / cheevj_benchmark 以仓库根相对路径 ``./tests/cheevj/assets/data/``
    消费）。声明式冒烟套件本身经 solver_smoke.runner 调用 gen_inputs/golden，不走本入口。
    """
    if len(argv) > 6:
        raise ValueError("usage: golden.py [n] [jobz] [uplo] [seed] [matrix_kind]")
    n = int(argv[1]) if len(argv) > 1 else 8
    jobz = argv[2].upper() if len(argv) > 2 else "V"
    uplo = argv[3].upper() if len(argv) > 3 else "L"
    seed = LEGACY_SEED
    kind = "random_hermitian"
    if len(argv) == 5:
        try:
            seed = int(argv[4])
        except ValueError:
            kind = argv[4]
    elif len(argv) == 6:
        try:
            seed = int(argv[4])
        except ValueError as exc:
            raise ValueError(f"seed must be an integer, got: {argv[4]}") from exc
        kind = argv[5]
    case = {"n": n, "jobz": jobz, "uplo": uplo, "seed": seed, "matrix_kind": kind}
    if jobz not in {"N", "V"}:
        raise ValueError(f"jobz must be N or V, got {jobz}")
    if uplo not in {"L", "U"}:
        raise ValueError(f"uplo must be L or U, got {uplo}")
    if n <= 0:
        raise ValueError("n must be greater than 0")
    inputs = gen_inputs(case, None)
    references = golden(case, inputs)
    data_dir = Path(__file__).resolve().parents[1] / "assets" / "data"
    (data_dir / "input").mkdir(parents=True, exist_ok=True)
    (data_dir / "golden").mkdir(parents=True, exist_ok=True)
    # 行主序落盘：二进制读入后做存储序置换，与 runner 的 write_matrix 口径一致。
    np.ascontiguousarray(inputs["A"].astype(np.complex64)).tofile(
        data_dir / "input" / "A_gm.bin"
    )
    references[GOLDEN_W_FILE].tofile(data_dir / "golden" / GOLDEN_W_FILE)
    write_golden_binding(data_dir, inputs, references)
    print(
        f"Generated cheevj data: n={n}, jobz={jobz}, uplo={uplo}, seed={seed}, kind={kind}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(_manual_main(sys.argv))
