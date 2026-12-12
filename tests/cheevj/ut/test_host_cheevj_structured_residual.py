# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check that structured fixtures use the actual matrix in the residual."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

VERIFIER = Path(__file__).resolve().parents[1] / "data" / "verify_result.py"


class StructuredResidualTest(unittest.TestCase):
    def test_matrix_kind_cannot_hide_incorrect_eigenvectors(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "tests/cheevj/data"
            for name in ("input", "output"):
                (data / name).mkdir(parents=True)
            matrix = np.array([[1, 0.05], [0.05, 3]], dtype=np.complex64)
            matrix.ravel(order="F").tofile(data / "input/A_gm.bin")
            eigenvalues, eigenvectors = np.linalg.eigh(matrix)
            eigenvalues.astype(np.float32).tofile(data / "output/W_gm.bin")
            for name, vectors, expected in (
                ("identity", np.eye(2, dtype=np.complex64), 1),
                ("actual eigenvectors", eigenvectors, 0),
            ):
                with self.subTest(basis=name):
                    vectors.ravel(order="F").tofile(data / "output/V_gm.bin")
                    result = subprocess.run(
                        [sys.executable, str(VERIFIER), "2", "V", "L", "diagonal"],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        check=False,
                    )
                    self.assertEqual(
                        result.returncode, expected, result.stdout + result.stderr
                    )


if __name__ == "__main__":
    unittest.main()
