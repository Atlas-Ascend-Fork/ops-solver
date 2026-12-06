# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：verify_utils.verify_inverse 的精度判定（issue #634）。"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "utils"))
from verify_utils import verify_inverse


def _mismatch(index, expected, actual):
    return f"index {index}: expected {expected}, actual {actual}"


def _verify_pair(directory, a, inv):
    """把 A 与候选逆写入目录后交给 verify_inverse。"""
    a.tofile(directory / "input.bin")
    inv.tofile(directory / "inv.bin")
    return verify_inverse(
        directory / "input.bin", directory / "inv.bin", a.shape[0], a.dtype, _mismatch
    )


def test_identity_inverse_passes():
    n = 8
    a = np.eye(n, dtype=np.float32)
    inv = np.eye(n, dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        input_path = str(Path(tmp) / "input.bin")
        inv_path = str(Path(tmp) / "inv.bin")
        a.tofile(input_path)
        inv.tofile(inv_path)
        result = verify_inverse(input_path, inv_path, n, np.float32, _mismatch)
        assert result is True, "identity inverse should pass"


def test_wrong_inverse_fails():
    n = 8
    rng = np.random.RandomState(42)
    a = rng.rand(n, n).astype(np.float32) + np.eye(n, dtype=np.float32) * n
    wrong_inv = rng.rand(n, n).astype(np.float32)  # not the inverse
    with tempfile.TemporaryDirectory() as tmp:
        input_path = str(Path(tmp) / "input.bin")
        inv_path = str(Path(tmp) / "wrong.bin")
        a.tofile(input_path)
        wrong_inv.tofile(inv_path)
        result = verify_inverse(input_path, inv_path, n, np.float32, _mismatch)
        assert result is False, "wrong inverse should fail"


def test_exact_inverse_with_canceling_products(tmp_path):
    n = 8192
    a = np.array([[n, n - 1], [n + 1, n]], dtype=np.float32)
    inv = np.array([[n, 1 - n], [-1 - n, n]], dtype=np.float32)
    a.tofile(tmp_path / "input.bin")
    inv.tofile(tmp_path / "inv.bin")
    assert verify_inverse(
        tmp_path / "input.bin", tmp_path / "inv.bin", 2, a.dtype, _mismatch
    )


def test_inverse_scaled_by_three_percent_fails(tmp_path):
    """逆矩阵整体偏 3% 必须判失败：相对容差 RELATIVE_TOL 放宽 10 倍后会被判过。"""
    order = 8
    a = np.eye(order, dtype=np.float32)
    inv = a * np.float32(1.03)
    assert _verify_pair(tmp_path, a, inv) is False


def test_small_off_diagonal_leak_fails(tmp_path):
    """非对角元泄漏 0.008（参考值为 0，只受绝对容差约束）必须判失败：ABSOLUTE_TOL 放宽 10 倍后会被判过。"""
    order = 8
    a = np.eye(order, dtype=np.float32)
    inv = np.full((order, order), 0.008, dtype=np.float32)
    np.fill_diagonal(inv, 1.0)
    assert _verify_pair(tmp_path, a, inv) is False


def test_single_mismatch_in_2500_elements_fails(tmp_path):
    """2500 个元素中 1 个超差（占比 4e-4）必须判失败：失配占比上限 ERROR_TOL 放宽 10 倍后会被判过。"""
    order = 50
    a = np.eye(order, dtype=np.float32)
    inv = a.copy()
    inv[0, 1] = 0.008
    assert _verify_pair(tmp_path, a, inv) is False
