# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cholesky fixtures 防回归（issue #744）：README 用例计数与 case_specs 同步、zip 配对长度一致。"""

import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = ROOT / "test" / "utils" / "cholesky"
README = FIXTURES_DIR / "README.md"
sys.path.insert(0, str(FIXTURES_DIR))
import fixtures  # noqa: E402

FIVE_INTERFACES = ("cpotrf", "cpotrs", "cpotri", "cpotrfBatched", "cpotrsBatched")


def test_readme_case_count_matches_case_specs():
    """README「五个接口共 N 条」必须等于 case_specs 实际总数（#651 事故）。"""
    match = re.search(r"五个接口共 (\d+) 条测试", README.read_text(encoding="utf-8"))
    assert match, "README 缺少「五个接口共 N 条测试」计数句"
    actual = {op: len(list(fixtures.case_specs(op))) for op in FIVE_INTERFACES}
    assert int(match.group(1)) == sum(actual.values()), (
        f"README 声称 {match.group(1)} 条，实际 {sum(actual.values())} 条：{actual}"
    )


def _length(node, module):
    if isinstance(node, ast.Name):
        value = getattr(module, node.id)
    elif isinstance(node, ast.Tuple):
        value = node.elts
    else:
        return None
    return len(value)


def _zip_calls():
    """fixtures.py 中全部 zip(...) 调用的 (行号, 节点) 列表。"""
    tree = ast.parse((FIXTURES_DIR / "fixtures.py").read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "zip":
                calls.append((node.lineno, node))
    return calls


@pytest.mark.parametrize("pair", _zip_calls(), ids=lambda pair: f"line{pair[0]}")
def test_zip_pairing_lengths_match(pair):
    """zip(X, Y) 配对迭代两侧长度必须相等，否则 zip 会静默丢弃用例。"""
    line, call = pair
    # 用 ast 枚举 fixtures.py 的全部 zip 调用（当前仅 BATCH_BOUNDARY_ORDERS 与
    # (True, False) 一处），任一侧长度被改即红；不依赖 Python 3.10 的
    # zip(strict=)，仓内声明支持 3.7。
    lengths = [_length(arg, fixtures) for arg in call.args]
    assert all(length is not None for length in lengths), (
        f"line {line}: zip 参数需为模块常量名或字面元组"
    )
    assert len(set(lengths)) == 1, (
        f"line {line}: zip 配对长度不一致 {lengths}，会静默丢弃用例"
    )
