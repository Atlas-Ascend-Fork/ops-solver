# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-only regression for the sample data and verifier."""

import itertools
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

DEFAULT_N = 255


def triangle_masks(n):
    lower = np.tril(np.ones((n, n), dtype=bool))
    upper = ~np.tril(np.ones((n, n), dtype=bool), -1)
    return lower, upper


def operator_output(matrix, uplo, other_triangle="zeros"):
    lower, upper = triangle_masks(len(matrix))
    factor = np.linalg.cholesky(matrix).astype(np.float32)
    mask, factor = (lower, factor) if uplo == "L" else (upper, factor.T)
    result = np.zeros_like(matrix)
    if other_triangle == "untouched input":
        result[~mask] = matrix[~mask]
    result[mask] = factor[mask]
    return result


class SpotrfSampleVerificationTest(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parent
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Mirror the repository layout: verify_result.py imports test/utils/verify_utils.py
        # relative to its own location.
        self.root = Path(tmp.name) / "test" / "spotrf" / "data"
        self.root.mkdir(parents=True)
        utils = self.root.parents[1] / "utils"
        utils.mkdir()
        for name in ("gen_data.py", "verify_result.py"):
            shutil.copyfile(source / name, self.root / name)
        source_utils = source.parents[1] / "utils" / "verify_utils.py"
        shutil.copyfile(source_utils, utils / "verify_utils.py")
        self.output = self.root / "output/A_gm.bin"

    def generate(self, n=None):
        command = [sys.executable, str(self.root / "gen_data.py")]
        if n is not None:
            command += ["--n", str(n)]
        subprocess.run(command, check=True)
        size = DEFAULT_N if n is None else n
        return np.fromfile(self.root / "input/A_gm.bin", dtype=np.float32).reshape(
            size, size
        )

    def verify(self, n, uplo=None):
        command = [sys.executable, str(self.root / "verify_result.py"), "--n", str(n)]
        if uplo is not None:
            command += ["--uplo", uplo]
        return subprocess.run(command).returncode

    def test_factor_in_matching_triangle_passes(self):
        # LAPACK layout: uplo=L keeps L in the lower triangle, uplo=U keeps U in the upper
        # triangle. The other triangle is not part of the result; the operator leaves the
        # untouched input there, so both that and zeros must verify.
        for n, uplo, other_triangle in itertools.product(
            (7, DEFAULT_N), ("L", "U"), ("zeros", "untouched input")
        ):
            with self.subTest(n=n, uplo=uplo, other_triangle=other_triangle):
                matrix = self.generate(n)
                operator_output(matrix, uplo, other_triangle).tofile(self.output)
                self.assertEqual(self.verify(n, uplo), 0)

    def test_factor_in_other_triangle_is_rejected(self):
        # The verifier must not accept the factor read from the triangle that uplo does not
        # select (the former "L^T in the upper triangle for uplo=L" assumption).
        n = 7
        matrix = self.generate(n)
        for uplo, factor_uplo in (("L", "U"), ("U", "L")):
            with self.subTest(uplo=uplo):
                operator_output(matrix, factor_uplo).tofile(self.output)
                self.assertNotEqual(self.verify(n, uplo), 0)

    def test_only_selected_triangle_is_required(self):
        n = 7
        for uplo in ("L", "U"):
            matrix = self.generate(n)
            result = operator_output(matrix, uplo)
            unused = np.triu_indices(n, 1) if uplo == "L" else np.tril_indices(n, -1)
            matrix[unused] = np.nan
            result[unused] = np.nan
            matrix.tofile(self.root / "input/A_gm.bin")
            result.tofile(self.output)
            self.assertEqual(self.verify(n, uplo), 0)

    def test_residual_norm_counts_both_symmetric_entries(self):
        self.generate(3)
        matrix = np.eye(3, dtype=np.float32)
        matrix.tofile(self.root / "input/A_gm.bin")
        factor = matrix.copy()
        factor[1, 0] = factor[2, 1] = 4e-6

        for uplo, output in (("L", factor), ("U", factor.T)):
            with self.subTest(uplo=uplo):
                output.tofile(self.output)
                self.assertEqual(self.verify(3, uplo), 1)

    def test_large_finite_factor_passes(self):
        diagonal = np.finfo(np.float32).max
        matrix = np.array(
            [[diagonal, diagonal / 100], [diagonal / 100, diagonal]], dtype=np.float32
        )
        self.generate(2)
        matrix.tofile(self.root / "input/A_gm.bin")
        for uplo in ("L", "U"):
            with self.subTest(uplo=uplo):
                operator_output(matrix, uplo).tofile(self.output)
                self.assertEqual(self.verify(2, uplo), 0)

    def test_corrupt_results_are_rejected(self):
        matrix = self.generate()
        correct = operator_output(matrix, "L")
        modified = correct.copy()
        modified[0, 0] += 0.5  # still finite and positive, but no longer reconstructs A
        small_zeroed = correct.copy()
        small_zeroed[np.abs(small_zeroed) < 0.002] = (
            0  # half of the default factor's entries
        )
        off_diagonal = np.diag(np.diag(correct)) + 1.1 * np.tril(correct, -1)
        for label, value in (
            ("modified diagonal", modified),
            ("off-diagonal scaled", off_diagonal),
            ("small entries zeroed", small_zeroed),
            ("zeros", np.zeros_like(correct)),
            ("negative diagonal", -correct),
            ("nonfinite", np.full_like(correct, np.nan)),
        ):
            with self.subTest(case=label):
                value.tofile(self.output)
                self.assertNotEqual(self.verify(DEFAULT_N), 0)
        self.output.write_bytes(b"bad")
        self.assertNotEqual(self.verify(DEFAULT_N), 0)


if __name__ == "__main__":
    unittest.main()
