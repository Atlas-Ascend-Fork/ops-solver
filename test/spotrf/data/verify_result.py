# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify the default spotrf sample by reconstructing its input from the Cholesky factor."""

import argparse
import logging
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))
from verify_utils import read_binary_strict  # noqa: E402


def read_matrix(path, n):
    return read_binary_strict(path, np.float32, n * n).reshape(n, n)


def main():
    parser = argparse.ArgumentParser(description="Verify a spotrf result")
    parser.add_argument(
        "--n", type=int, default=255, help="matrix dimension (default: 255)"
    )
    parser.add_argument(
        "--uplo",
        choices=("L", "U"),
        default="L",
        help="triangle of A that holds the factor, matching the operator's uplo (default: L)",
    )
    args = parser.parse_args()
    if not 1 <= args.n <= 8192:
        parser.error("--n must be between 1 and 8192")
    root = Path(__file__).resolve().parent
    n = args.n
    matrix = read_matrix(root / "input" / "A_gm.bin", n)
    result = read_matrix(root / "output" / "A_gm.bin", n)
    # Same layout as LAPACK spotrf: uplo=L leaves L in the lower triangle of A (A = L @ L.T),
    # uplo=U leaves U in the upper triangle (A = U.T @ U). The other triangle is not part of
    # the result and is ignored.
    if args.uplo == "L":
        factor = np.tril(result)
        matrix = np.tril(matrix)
        reconstructed = np.tril(factor @ factor.T)
    else:
        factor = np.triu(result)
        matrix = np.triu(matrix)
        reconstructed = np.triu(factor.T @ factor)
    residual = np.abs(reconstructed - matrix)
    max_residual = (
        float(np.max(residual)) if np.isfinite(residual).all() else float("inf")
    )
    if (
        not np.isfinite(residual).all()
        or np.any(np.diag(factor) <= 0)
        or not np.allclose(reconstructed, matrix, rtol=5e-3, atol=5e-3)
    ):
        logging.error(
            "[Failed] Cholesky reconstruction does not match the input (max abs residual %.3e, rtol=atol=5e-3)",
            max_residual,
        )
        return 1
    logging.info("[Success] Cholesky reconstruction matches the input")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        logging.error("[Failed] %s", error)
        sys.exit(1)
