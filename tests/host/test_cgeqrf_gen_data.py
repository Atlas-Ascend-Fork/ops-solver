# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cgeqrf gen_data 的零列注入至少保留一列非零，避免生成全零矩阵（#854）。"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "test" / "cgeqrf" / "data" / "gen_data.py"


def generate(tmp_path, m, n, *extra):
    """把 gen_data 复制到临时 data/ 目录运行（按 __file__ 定位输出），返回输入矩阵。"""
    data = tmp_path / "data"
    data.mkdir()
    shutil.copyfile(SOURCE, data / "gen_data.py")
    run = subprocess.run(
        [sys.executable, str(data / "gen_data.py"), str(m), str(n), *extra],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    values = np.fromfile(data / "input" / "A_gm.bin", dtype=np.complex64)
    return values.reshape((n, m)).T


def zero_column_indexes(matrix):
    """返回全零列的下标列表。"""
    indexes = []
    for j in range(matrix.shape[1]):
        if not np.abs(matrix[:, j]).any():
            indexes.append(j)
    return indexes


def test_single_column_input_is_not_all_zero(tmp_path):
    """n=1 时默认 zero_ratio=0.001 曾把唯一一列置零，A≡0 使校验短路为 0.0。"""
    matrix = generate(tmp_path, 8, 1)
    assert matrix.shape == (8, 1)
    assert np.abs(matrix).max() > 0


def test_full_zero_ratio_keeps_one_nonzero_column(tmp_path):
    """zero_ratio=1 仍保留一列非零，其余列全零。"""
    matrix = generate(tmp_path, 4, 4, "1.0")
    assert len(zero_column_indexes(matrix)) == 3


def test_default_zero_ratio_still_injects_one_zero_column(tmp_path):
    """常规形状行为不变：默认 zero_ratio=0.001 恰注入一列零列。"""
    matrix = generate(tmp_path, 16, 8)
    assert len(zero_column_indexes(matrix)) == 1
