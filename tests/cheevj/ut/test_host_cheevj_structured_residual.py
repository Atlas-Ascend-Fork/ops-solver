# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""结构化 matrix_kind 声明不得掩盖错误特征向量（compare.apply_hermitian 回归）。

cheevj 已迁入声明式冒烟框架：判据回归直接跑在公共
``solver_smoke.compare.eigen_residual`` / ``compare.apply_hermitian`` 上。声明的
``matrix_kind`` 只是残差计算的加速提示，apply_hermitian 逐条核验结构后才走快速
路径——把非对角矩阵声明成 diagonal/identity 时必须回落到真实矩阵乘法，让错误的
特征向量仍然判负。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/common"))
from solver_smoke import cases as smoke_cases  # noqa: E402
from solver_smoke import compare as smoke_compare  # noqa: E402

EIGEN_ACCURACY = smoke_cases.DEFAULT_ACCURACY["float32"]["eigen_residual"]


def test_matrix_kind_cannot_hide_incorrect_eigenvectors():
    # 非对角 Hermitian 声明成 diagonal：核验发现非零非对角元后回落直乘，
    # 单位基（错误特征向量）判负；换真实特征基判过。
    matrix = np.array([[1, 0.05], [0.05, 3]], dtype=np.complex64)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    accuracy = {"matrix_kind": "diagonal", **EIGEN_ACCURACY}
    passed, detail = smoke_compare.eigen_residual(
        eigenvalues.astype(np.float32),
        eigenvalues.astype(np.float32),
        np.tril(matrix),
        "lower",
        np.eye(2, dtype=np.complex64),
        accuracy,
    )
    assert not passed, detail
    assert "residual" in detail["reason"]

    passed, detail = smoke_compare.eigen_residual(
        eigenvalues.astype(np.float32),
        eigenvalues.astype(np.float32),
        np.tril(matrix),
        "lower",
        eigenvectors.astype(np.complex64),
        accuracy,
    )
    assert passed, detail


@pytest.mark.parametrize(
    "kind,declared,matrix",
    [
        ("identity", True, np.eye(4, dtype=np.complex64)),
        # 下双对角：对角核验式 count_nonzero(A) == count_nonzero(diag(A)) 不成立
        ("identity", False, np.tril(np.eye(4) + np.eye(4, k=-1)).astype(np.complex64)),
        ("diagonal", True, np.diag([1, 2, 3, 4]).astype(np.complex64)),
        ("diagonal", False, np.tril(np.ones((4, 4), dtype=np.complex64))),
    ],
)
def test_apply_hermitian_validates_the_declared_structure(kind, declared, matrix):
    # 核验通过时快速路径与直乘逐元素一致；核验失败时回落直乘（结果仍精确），
    # 不会因为声明了错误的 kind 而返回错误的 A@V。
    vectors = np.linalg.qr(np.eye(4, dtype=np.complex64) + 0.1)[0].astype(np.complex64)
    product = smoke_compare.apply_hermitian(matrix, vectors, kind)
    assert np.allclose(product, matrix @ vectors, atol=1e-5, rtol=1e-5)
    structure_ok = bool(np.count_nonzero(matrix) == np.count_nonzero(np.diag(matrix)))
    assert structure_ok is declared, (kind, matrix)
