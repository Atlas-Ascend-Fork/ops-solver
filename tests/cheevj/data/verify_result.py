#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import logging
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils")
)
# 日志流由本脚本自身声明（stream=sys.stdout）：#662 起 verify_utils 不再做导入期
# basicConfig，输出流与导入顺序无关（历史劫持事故见 #661）。
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
from verify_utils import read_binary_strict  # noqa: E402


INPUT_A_PATH = "./tests/cheevj/data/input/A_gm.bin"
OUTPUT_W_PATH = "./tests/cheevj/data/output/W_gm.bin"
OUTPUT_V_PATH = "./tests/cheevj/data/output/V_gm.bin"
GOLDEN_W_PATH = "./tests/cheevj/data/golden/W_golden.bin"

EIGEN_RTOL = 5e-3
EIGEN_ATOL = 5e-3
SORT_ATOL = 1e-5
RESIDUAL_TOL = 1e-2
ORTHOGONAL_TOL = 1e-2
# 正交性偏差 max|VᴴV − I| 全阶数精确计算（分块控内存）；此前的 16 探针估计的是
# RMS（‖E‖_F/√n），n>1024 时单个坏列对被 √n 稀释，与 n≤1024 的 max 口径相差 n 倍
ORTHOGONAL_BLOCK = 256

# 与 gen_data.py 的 MATRIX_KIND_ALIASES 保持同构（issue #458）：verify 侧此前
# 只认 5 个规范名、任何其它字符串（含别名 wide_spectrum/dense_circulant 与误传的
# seed 数字）静默落入默认 A@V 分支。别名归一化 + 未知值显式拒绝后，别名与规范名
# 命中同一路径，契约两端对齐（表值与 gen_data.py 逐项一致，漂移由该注释锚定）。
MATRIX_KIND_ALIASES = {
    "random_hermitian": "random_hermitian",
    "random": "random_hermitian",
    "eigenspectrum": "random_hermitian",
    "circulant": "circulant",
    "dense_circulant": "circulant",
    "sparse_2x2": "sparse_2x2",
    "sparse_block": "sparse_2x2",
    "diagonal": "diagonal",
    "identity": "identity",
    "repeated": "repeated",
    "repeated_eigenvalues": "repeated",
    "clustered": "clustered",
    "near_degenerate": "clustered",
    "near-degenerate": "clustered",
    "clustered_near_degenerate": "clustered",
    "tiny": "tiny",
    "tiny_edge": "tiny",
    "cross_scale": "cross_scale",
    "wide_spectrum": "cross_scale",
}


def normalize_kind(value):
    kind = (value or "random_hermitian").strip().lower()
    if kind not in MATRIX_KIND_ALIASES:
        raise ValueError(
            f"matrix kind must be one of {sorted(set(MATRIX_KIND_ALIASES.values()))}, got {value}"
        )
    return MATRIX_KIND_ALIASES[kind]


LOGGER = logging.getLogger(__name__)


def normalize_jobz(value):
    jobz = value.upper() if value else "V"
    if jobz not in {"N", "V"}:
        raise ValueError(f"jobz must be N or V, got {value}")
    return jobz


def normalize_uplo(value):
    uplo = value.upper() if value else "L"
    if uplo not in {"L", "U"}:
        raise ValueError(f"uplo must be L or U, got {value}")
    return uplo


def read_complex64_column_major(path, n):
    # 尾部不完整元素直接报错（issue #202）：fromfile 会静默丢弃末尾脏字节
    data = read_binary_strict(path, np.complex64, n * n)
    return data.reshape((n, n), order="F")


def read_float32(path, n):
    data = read_binary_strict(path, np.float32, n)
    return data


def load_golden_eigenvalues(matrix, n, uplo):
    if os.path.exists(GOLDEN_W_PATH):
        golden_uplo_path = Path(GOLDEN_W_PATH).with_suffix(".uplo")
        if golden_uplo_path.is_file():
            golden_uplo = golden_uplo_path.read_text(encoding="ascii").strip()
            if golden_uplo != uplo:
                raise ValueError(
                    f"Golden UPLO {golden_uplo!r} does not match requested UPLO {uplo!r}; "
                    "regenerate matching input and golden files."
                )
        return read_float32(GOLDEN_W_PATH, n)
    eigenvalues, _ = np.linalg.eigh(matrix)
    return eigenvalues.astype(np.float32)


def reconstruct_hermitian_from_uplo(matrix, uplo):
    full = matrix.copy()
    n = matrix.shape[0]
    diag = np.diag_indices(n)
    full[diag] = full[diag].real.astype(np.float32)
    if uplo == "U":
        rows, cols = np.triu_indices(n, 1)
        full[cols, rows] = np.conj(full[rows, cols])
    else:
        rows, cols = np.tril_indices(n, -1)
        full[cols, rows] = np.conj(full[rows, cols])
    return full


def apply_hermitian(matrix, vectors, matrix_kind):
    if matrix_kind in {"diagonal", "identity"}:
        diagonal = np.diag(matrix)
        if np.count_nonzero(matrix) == np.count_nonzero(diagonal):
            return diagonal.reshape(-1, 1) * vectors
    if matrix_kind in {"repeated", "clustered", "sparse_2x2"}:
        result = np.empty_like(vectors)
        block_nonzeros = 0
        for first in range(0, matrix.shape[0], 2):
            end = min(first + 2, matrix.shape[0])
            block = matrix[first:end, first:end]
            block_nonzeros += np.count_nonzero(block)
            result[first:end, :] = block @ vectors[first:end, :]
        if block_nonzeros == np.count_nonzero(matrix):
            return result
    if matrix_kind == "circulant":
        first_column = matrix[:, 0]
        if all(
            np.array_equal(matrix[:, column], np.roll(first_column, column))
            for column in range(1, matrix.shape[1])
        ):
            spectrum = np.fft.fft(first_column)
            return np.fft.ifft(
                spectrum.reshape(-1, 1) * np.fft.fft(vectors, axis=0), axis=0
            ).astype(vectors.dtype, copy=False)
    return matrix @ vectors


def orthogonality_error(vectors):
    """Compute max|VᴴV − I| in row blocks with O(n·ORTHOGONAL_BLOCK) workspace."""
    n = vectors.shape[0]
    for start in range(0, n, ORTHOGONAL_BLOCK):
        end = start + ORTHOGONAL_BLOCK
        if not np.isfinite(vectors[:, start:end]).all():
            return float("inf")
    # Check each unit-norm/orthogonal Gram entry; averaging over n*n
    # entries can hide an entirely zero or duplicated vector column.
    worst = 0.0
    for start in range(0, n, ORTHOGONAL_BLOCK):
        end = min(start + ORTHOGONAL_BLOCK, n)
        block = vectors[:, start:end]
        column_energy = np.sum(np.abs(block) ** 2, axis=0)
        column_error = float(np.max(np.abs(column_energy - 1.0)))
        gram = block.conj().T @ vectors
        gram[np.arange(end - start), np.arange(start, end)] -= 1.0
        block_error = float(np.max(np.abs(gram)))
        if not np.isfinite(block_error) or not np.isfinite(column_error):
            return float("inf")
        worst = max(worst, block_error, column_error)
        del gram
    return worst


def print_eigenvalue_mismatches(output, golden, eigen_atol):
    is_close = np.isclose(
        output, golden, rtol=EIGEN_RTOL, atol=eigen_atol, equal_nan=False
    )
    mismatch_indexes = np.where(~is_close)[0]
    for index, real_index in enumerate(mismatch_indexes[:32]):
        golden_data = golden[real_index]
        output_data = output[real_index]
        denom = max(abs(float(golden_data)), 1.0)
        LOGGER.info(
            "eigenvalue index: %08d, expected: %.9f, actual: %.9f, rdiff: %.6f"
            % (
                real_index,
                golden_data,
                output_data,
                abs(float(output_data - golden_data)) / denom,
            )
        )
        if index == 31:
            break


def verify_result(n, jobz, uplo, matrix_kind):
    matrix = reconstruct_hermitian_from_uplo(
        read_complex64_column_major(INPUT_A_PATH, n), uplo
    )
    output_w = read_float32(OUTPUT_W_PATH, n)
    if not np.isfinite(output_w).all():
        LOGGER.info("Non-finite output eigenvalues cannot pass verification.")
        return False

    golden_w = load_golden_eigenvalues(matrix, n, uplo)
    if not np.isfinite(golden_w).all():
        LOGGER.info("Non-finite reference eigenvalues cannot pass verification.")
        return False

    sorted_ok = bool(np.all(np.diff(output_w) >= -SORT_ATOL))
    abs_error = np.abs(output_w - golden_w)
    rel_error = abs_error / np.maximum(np.abs(golden_w), 1.0)
    max_abs_error = float(np.max(abs_error))
    max_rel_error = float(np.max(rel_error))
    # 绝对容差随 golden 的整体量级缩放（min(1, scale)）：特征值整体为 1e-6 量级时固定的
    # atol=5e-3 比特征值本身大三个数量级，任何输出都能通过
    golden_scale = float(np.max(np.abs(golden_w)))
    eigen_atol = EIGEN_ATOL * min(1.0, golden_scale)
    eigen_ok = bool(
        np.allclose(
            output_w, golden_w, rtol=EIGEN_RTOL, atol=eigen_atol, equal_nan=False
        )
    )

    LOGGER.info(f"eigenvalues sorted ascending: {sorted_ok}")
    # 判据是逐元素 |out-gold| <= EIGEN_ATOL + EIGEN_RTOL*|gold|，打印的「允许值」是
    # 对应的整体上界；旧版固定打印 tolerance 5e-03，与 [Success] 并列自相矛盾
    abs_allowed = eigen_atol + EIGEN_RTOL * golden_scale
    LOGGER.info(
        "max eigenvalue abs error: %.9e, allowed: %.9e" % (max_abs_error, abs_allowed)
    )
    LOGGER.info(
        "max eigenvalue rel error (abs / max(|golden|, 1)): %.9e" % max_rel_error
    )
    if not eigen_ok:
        print_eigenvalue_mismatches(output_w, golden_w, eigen_atol)

    basis_ok = jobz != "V" or verify_eigenvectors(matrix, output_w, matrix_kind)
    return sorted_ok and eigen_ok and basis_ok


def verify_eigenvectors(matrix, output_w, matrix_kind):
    n = matrix.shape[0]
    output_v = read_complex64_column_major(OUTPUT_V_PATH, n)
    matrix_wide = matrix.astype(np.complex128)
    vectors_wide = output_v.astype(np.complex128)
    residual = apply_hermitian(
        matrix_wide, vectors_wide, matrix_kind
    ) - vectors_wide * output_w.reshape(1, n)
    # 残差按 ‖A‖_F 归一，仅零矩阵回落到 1：此前 max(‖A‖_F, 1.0) 在 ‖A‖_F<1 时把
    # 容差放大 1/‖A‖_F（1e-6 量级的矩阵旋转 1.2 rad 的错误特征向量也能通过）
    matrix_norm = float(np.linalg.norm(matrix_wide, ord="fro"))
    residual_norm = float(
        np.linalg.norm(residual, ord="fro") / (matrix_norm if matrix_norm > 0 else 1.0)
    )
    orthogonal_norm = orthogonality_error(output_v)
    LOGGER.info("residual norm: %.9e, tolerance: %.9e" % (residual_norm, RESIDUAL_TOL))
    LOGGER.info(
        "orthogonality norm: %.9e, tolerance: %.9e" % (orthogonal_norm, ORTHOGONAL_TOL)
    )
    return residual_norm <= RESIDUAL_TOL and orthogonal_norm <= ORTHOGONAL_TOL


if __name__ == "__main__":
    try:
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        jobz = normalize_jobz(sys.argv[2] if len(sys.argv) > 2 else "V")
        uplo = normalize_uplo(sys.argv[3] if len(sys.argv) > 3 else "L")
        matrix_kind = normalize_kind(
            sys.argv[4] if len(sys.argv) > 4 else "random_hermitian"
        )
        if n <= 0:
            raise ValueError("n must be greater than 0")

        if not verify_result(n, jobz, uplo, matrix_kind):
            LOGGER.info("[Failed] Case accuracy verification failed.")
            sys.exit(1)

        LOGGER.info("[Success] Case accuracy verification passed.")
        sys.exit(0)
    except Exception as err:
        LOGGER.info(err)
        sys.exit(1)
