# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""测试 README 的 build.sh --run 示例 --soc 须与该测试目录的 SoC 门控一致。"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "tests"
GATE_950 = re.compile(r"require Ascend950, skipping")
GATE_A2A3 = re.compile(r"require Atlas A2/A3, skipping")
OPS_IN_COMMAND = re.compile(r"--ops=([A-Za-z0-9_,]+)")
SOC_IN_COMMAND = re.compile(r"--soc=([A-Za-z0-9_]+)")


def gate_of(op):
    """返回测试目录的 SoC 门控：950、a2a3 或 None（无门控）。"""
    text = (TEST_DIR / op / "CMakeLists.txt").read_text(encoding="utf-8")
    if GATE_950.search(text):
        return "950"
    if GATE_A2A3.search(text):
        return "a2a3"
    return None


def soc_matches_gate(gate, soc):
    """判断 --soc 取值对应的构建是否会生成该门控下的测试二进制。"""
    lowered = soc.lower()
    if gate == "950":
        return lowered.startswith("ascend950")
    return lowered.startswith("ascend910")


def mismatched_run_examples(readme_name):
    """收集带 --run 且 --soc 与门控不一致的 build.sh 示例，返回 README:行号 说明列表。

    中英两份 README 的示例集受同一门控约束，按文件名参数化后两侧分别核验。
    """
    mismatches = []
    for cmake in sorted(TEST_DIR.glob("*/CMakeLists.txt")):
        op = cmake.parent.name
        readme = TEST_DIR / op / readme_name
        gate = gate_of(op)
        # --run 经 run_tests.sh 转到自带流程的目录不依赖 tests/<op>/<op>_test，不在此校验
        if gate is None or not readme.exists():
            continue
        if (TEST_DIR / op / "run_tests.sh").exists():
            continue
        lines = readme.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            ops = OPS_IN_COMMAND.search(line)
            soc = SOC_IN_COMMAND.search(line)
            if "--run" not in line or ops is None or soc is None:
                continue
            soc_value = soc.group(1)
            if op not in ops.group(1).split(",") or soc_matches_gate(gate, soc_value):
                continue
            mismatches.append(
                f"tests/{op}/{readme_name}:{number} 门控 {gate} 但示例 --soc={soc_value}"
            )
    return mismatches


def test_readme_run_examples_match_soc_gates():
    """README（中英）的 build.sh --run 示例须使用能生成该测试二进制的 SoC。"""
    for readme_name in ("README.md", "README_en.md"):
        assert mismatched_run_examples(readme_name) == []
