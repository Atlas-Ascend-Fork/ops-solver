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
import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests" / "cgeqrf" / "data" / "gen_data.py"


def generate(tmp_path, m, n, *extra):
    """把 gen_data 复制到临时 data/ 目录运行（按 __file__ 定位输出），返回输入矩阵。"""
    result = run_gen_data(tmp_path, [str(m), str(n), *extra])
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "data" / "input" / "A_gm.bin"
    values = np.fromfile(output, dtype=np.complex64)
    return values.reshape((n, m)).T


def run_gen_data(tmp_path, args):
    """在临时 data/ 目录里按给定的命令行参数运行 gen_data 的副本，返回进程结果。"""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    shutil.copyfile(SOURCE, data / "gen_data.py")
    return subprocess.run(
        [sys.executable, str(data / "gen_data.py"), *args],
        capture_output=True,
        text=True,
        check=False,
    )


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


# 参数域校验（issue #485）：非法参数在写盘前以 ValueError 拒绝，不落任何夹具
INVALID_ARGUMENTS = [
    ("m-zero", ["0", "4"], "m 必须是正整数, got 0"),
    ("m-negative", ["-1", "4"], "m 必须是正整数, got -1"),
    ("n-zero", ["8", "0"], "n 必须是正整数, got 0"),
    ("n-negative", ["8", "-1"], "n 必须是正整数, got -1"),
    ("ratio-above-one", ["8", "4", "1.5"], "zero_ratio 必须在 [0, 1] 区间, got 1.5"),
    ("ratio-negative", ["8", "4", "-0.1"], "zero_ratio 必须在 [0, 1] 区间, got -0.1"),
]


@pytest.mark.parametrize(
    "case", INVALID_ARGUMENTS, ids=[case[0] for case in INVALID_ARGUMENTS]
)
def test_argument_domain_is_rejected_before_writing(tmp_path, case):
    """m/n 非正数、zero_ratio 越界：退出码 1、报错指明参数，且不创建 input/ 目录。"""
    _, args, message = case

    result = run_gen_data(tmp_path, args)

    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stderr, result.stdout + result.stderr
    # 写盘前拒绝：data/ 下除脚本副本外不产生任何文件或目录
    produced = sorted(entry.name for entry in (tmp_path / "data").iterdir())
    assert produced == ["gen_data.py"], produced
