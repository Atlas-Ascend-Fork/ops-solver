# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""tests/cholesky/README.md 与 README_en.md 用例计数守卫（issue #760）。"""

import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
README = ROOT / "tests" / "cholesky" / "README.md"
# 中英两份 README 的用例计数同受参数推导约束：只钉 zh 侧会放走 en 镜像的漂移
README_EN = ROOT / "tests" / "cholesky" / "README_en.md"
CMAKE = ROOT / "tests" / "cholesky" / "CMakeLists.txt"
RUNNER = ROOT / "tests" / "cholesky" / "runner.py"
# runner.py：每个 --sizes × (LOWER, UPPER) × 默认 5 个接口
UPLO_COUNT = 2


def _default_ops_count():
    match = re.search(r'"--ops", default="([^"]+)"', RUNNER.read_text(encoding="utf-8"))
    assert match, "runner.py 缺少 --ops 默认值"
    return len(match.group(1).split(","))


def _cmake_sizes(target):
    match = re.search(
        rf"add_test\(NAME {target}\b.*?--sizes ([0-9,]+)",
        CMAKE.read_text(encoding="utf-8"),
        re.S,
    )
    assert match, f"CMakeLists 缺少 {target} 的 --sizes"
    return len(match.group(1).split(","))


def _readme_count(target):
    row = re.search(
        rf"^\| `{target}` \|(.*)$", README.read_text(encoding="utf-8"), re.M
    )
    assert row, f"README 缺少 {target} 行"
    count = re.search(r"共 (\d+) 条", row.group(1))
    assert count, f"README {target} 行缺少「共 N 条」"
    return int(count.group(1))


def _readme_en_count(target):
    """en 镜像行「N cases in total」的计数，与 zh 侧同受参数推导约束。"""
    row = re.search(
        rf"^\| `{target}` \|(.*)$", README_EN.read_text(encoding="utf-8"), re.M
    )
    assert row, f"README_en.md 缺少 {target} 行"
    count = re.search(r"(\d+) cases in total", row.group(1))
    assert count, f"README_en.md {target} 行缺少用例计数"
    return int(count.group(1))


@pytest.mark.parametrize(
    "target", ["cholesky_numerical_boundaries", "cholesky_numerical_large"]
)
def test_runner_case_count_matches_readme(target):
    """runner 用例数 = --sizes 个数 × LOWER/UPPER × 默认接口数，须与 README「共 N 条」一致。"""
    expected = _cmake_sizes(target) * UPLO_COUNT * _default_ops_count()
    assert _readme_count(target) == expected, (
        f"{target}: README 与 CMake/runner 参数推导不一致"
    )
    assert _readme_en_count(target) == expected, (
        f"{target}: README_en.md 与 CMake/runner 参数推导不一致"
    )


def _ctest_test_function_count(target):
    """CMake add_test(<target>) 命令行引用的 pytest 文件中 def test_ 的个数。"""
    text = CMAKE.read_text(encoding="utf-8")
    block = re.search(rf"add_test\(NAME {target}\b.*?COMMAND(.*?)\)", text, re.S)
    assert block, f"CMakeLists 缺少 {target} 的 add_test 命令"
    total = 0
    for name in re.findall(r"(\w+\.py)", block.group(1)):
        source = (CMAKE.parent / name).read_text(encoding="utf-8")
        total += len(re.findall(r"^\s*def test_\w+\(", source, re.M))
    return total


def test_lapack_residual_count_matches_readme():
    """cholesky_lapack_residual 的 pytest 用例数须与 README「N 项残差计算回归」一致。"""
    total = _ctest_test_function_count("cholesky_lapack_residual")
    row = re.search(
        r"^\| `cholesky_lapack_residual` \|(.*)$",
        README.read_text(encoding="utf-8"),
        re.M,
    )
    assert row, "README 缺少 cholesky_lapack_residual 行"
    assert f"{_chinese_numeral(total)}项" in row.group(1), (
        f"lapack residual 回归实际 {total} 项，README 行：「{row.group(1)[:60]}」"
    )
    row_en = re.search(
        r"^\| `cholesky_lapack_residual` \|(.*)$",
        README_EN.read_text(encoding="utf-8"),
        re.M,
    )
    assert row_en, "README_en.md 缺少 cholesky_lapack_residual 行"
    assert _english_numeral(total) in row_en.group(1), (
        f"lapack residual 回归实际 {total} 项，README_en.md 行：「{row_en.group(1)[:60]}」"
    )


def _chinese_numeral(count):
    digits = "零一二三四五六七八九"
    if count < 10:
        return digits[count]
    tens, ones = divmod(count, 10)
    head = "" if tens == 1 else digits[tens]
    return head + "十" + (digits[ones] if ones else "")


def _english_numeral(count):
    """README_en 使用的英文数词（Nine / Twenty-three），与 _chinese_numeral 对称。"""
    words = (
        "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve "
        "Thirteen Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen "
        "Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety"
    ).split()
    if count < 20:
        return words[count]
    tens, ones = divmod(count, 10)
    head = words[18 + tens]
    return head if ones == 0 else f"{head}-{words[ones].lower()}"


def test_destroy_regression_count_matches_readme(
    tmp_path, acl_include, compile_and_run
):
    """按 README 的 g++ 命令编译运行 destroy 回归，其「N cases PASS」须与 README「N 项」一致。

    需要 CANN 头文件（acl/acl.h）；探测不到以 skip 结束，显式配置但路径无效仍失败。
    """
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host C++17 compiler required")
    if acl_include is None:
        pytest.skip("CANN acl/acl.h not found; set ACL_INCLUDE_PATH to run")
    output = compile_and_run(
        tmp_path / "cholesky-destroy-test",
        compiler,
        "-std=c++17",
        "-O0",
        "-pthread",
        "-I",
        str(ROOT / "include"),
        "-I",
        acl_include,
        # This standalone destroy test does not query the library version.
        "-DOPS_SOLVER_VERSION_MAJOR=0",
        "-DOPS_SOLVER_VERSION_MINOR=0",
        "-DOPS_SOLVER_VERSION_PATCH=0",
        str(ROOT / "src/utils/aclsolver_auxiliary.cpp"),
        str(ROOT / "tests/cholesky/destroy_test.cpp"),
    )
    passed = re.search(r"(\d+) cases PASS", output)
    assert passed, output
    row = re.search(
        r"^\| `cholesky_destroy_ownership` \|(.*)$",
        README.read_text(encoding="utf-8"),
        re.M,
    )
    assert row, "README 缺少 cholesky_destroy_ownership 行"
    assert f"{_chinese_numeral(int(passed.group(1)))}项" in row.group(1), (
        f"destroy 回归实际 {passed.group(1)} 项，README 行：「{row.group(1)[:60]}」"
    )
    row_en = re.search(
        r"^\| `cholesky_destroy_ownership` \|(.*)$",
        README_EN.read_text(encoding="utf-8"),
        re.M,
    )
    assert row_en, "README_en.md 缺少 cholesky_destroy_ownership 行"
    assert _english_numeral(int(passed.group(1))) in row_en.group(1), (
        f"destroy 回归实际 {passed.group(1)} 项，README_en.md 行：「{row_en.group(1)[:60]}」"
    )
