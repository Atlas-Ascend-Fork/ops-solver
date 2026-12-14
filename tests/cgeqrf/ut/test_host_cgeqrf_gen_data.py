# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cgeqrf 声明式套件的零列注入至少保留一列非零，避免生成全零矩阵（#854）。

legacy ``data/gen_data.py`` 已随声明式迁移删除；构造逻辑住在 ``st/golden.py`` 的
``gen_inputs``，零列保留规则与固定种子（RandomState(42)）不变，本用例直接调用模块函数。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests" / "cgeqrf" / "st" / "golden.py"

sys.path.insert(0, str(ROOT / "tests" / "common"))
from solver_smoke import cases as case_decl  # noqa: E402

sys.path.insert(0, str(SOURCE.parent))


def load_golden():
    """Import the declared golden module from tests/cgeqrf/st/golden.py."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("cgeqrf_suite_golden", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate(m, n, zero_ratio=0.0):
    """Return the declared-suite input matrix for one (m, n, zero_ratio) triple."""
    golden = load_golden()
    case = {"name": "probe", "m": m, "n": n, "zero_ratio": zero_ratio}
    return golden.gen_inputs(case, None)["A"]


def zero_column_indexes(matrix):
    """返回全零列的下标列表。"""
    indexes = []
    for j in range(matrix.shape[1]):
        if not np.abs(matrix[:, j]).any():
            indexes.append(j)
    return indexes


def test_single_column_input_is_not_all_zero():
    """n=1 时默认 zero_ratio=0.001 曾把唯一一列置零，A≡0 使校验短路为 0.0。"""
    matrix = generate(8, 1, 0.001)
    assert matrix.shape == (8, 1)
    assert np.abs(matrix).max() > 0


def test_full_zero_ratio_keeps_one_nonzero_column():
    """zero_ratio=1 仍保留一列非零，其余列全零。"""
    matrix = generate(4, 4, 1.0)
    assert len(zero_column_indexes(matrix)) == 3


def test_default_zero_ratio_still_injects_one_zero_column():
    """常规形状行为不变：默认 zero_ratio=0.001 恰注入一列零列。"""
    matrix = generate(16, 8, 0.001)
    assert len(zero_column_indexes(matrix)) == 1


def test_declared_cases_keep_the_legacy_default_shape():
    """套件首个用例复现 legacy 默认尺寸 1024x256 与默认 zero_ratio=0.001。"""
    suite = case_decl.load(ROOT / "tests" / "cgeqrf")
    first = suite.cases[0]
    assert (first["m"], first["n"], first["zero_ratio"]) == (1024, 256, 0.001)


def test_dense_case_injects_no_zero_columns():
    """zero_ratio=0 的声明用例不注入零列（legacy 行为一致）。"""
    suite = case_decl.load(ROOT / "tests" / "cgeqrf")
    case = next(item for item in suite.cases if item["zero_ratio"] == 0)
    assert zero_column_indexes(generate(case["m"], case["n"], 0)) == []


# 构造域守卫（legacy gen_data 的 #485 参数域校验在声明式框架里由契约层承担）：
# 非正维度、越界 zero_ratio 与空白注入都在 load/渲染阶段被拒绝。
INVALID_DECLARATIONS = [
    ("zero-dimension", lambda case: case.__setitem__("m", 0), "dimension"),
    ("negative-dimension", lambda case: case.__setitem__("n", -1), "dimension"),
]


@pytest.mark.parametrize(
    "case", INVALID_DECLARATIONS, ids=[item[0] for item in INVALID_DECLARATIONS]
)
def test_nonpositive_dimensions_are_rejected_by_the_contract(case):
    """cases.json 里非正的矩阵维度在 shape 解析阶段报错，不进入执行。"""
    _, mutate, message = case
    suite = case_decl.load(ROOT / "tests" / "cgeqrf")
    broken = dict(suite.cases[0])
    mutate(broken)
    with pytest.raises(ValueError, match=message):
        from solver_smoke import operands

        operands.operand_shape({**broken["inputs"]["A"], "name": "A"}, broken)
