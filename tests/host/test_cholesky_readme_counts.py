# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""test/cholesky/README.md 用例计数守卫（issue #760）。"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "test" / "cholesky" / "README.md"
CMAKE = ROOT / "test" / "cholesky" / "CMakeLists.txt"
RUNNER = ROOT / "test" / "cholesky" / "runner.py"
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


@pytest.mark.parametrize(
    "target", ["cholesky_numerical_boundaries", "cholesky_numerical_large"]
)
def test_runner_case_count_matches_readme(target):
    """runner 用例数 = --sizes 个数 × LOWER/UPPER × 默认接口数，须与 README「共 N 条」一致。"""
    expected = _cmake_sizes(target) * UPLO_COUNT * _default_ops_count()
    assert _readme_count(target) == expected, (
        f"{target}: README 与 CMake/runner 参数推导不一致"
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


def _chinese_numeral(count):
    digits = "零一二三四五六七八九"
    if count < 10:
        return digits[count]
    tens, ones = divmod(count, 10)
    head = "" if tens == 1 else digits[tens]
    return head + "十" + (digits[ones] if ones else "")


def test_destroy_regression_count_matches_readme(tmp_path, toolkit_roots):
    """按 README 的 g++ 命令编译运行 destroy 回归，其「N cases PASS」须与 README「N 项」一致。

    需要 CANN 头文件（acl/acl.h）；探测不到以 skip 结束，显式配置但路径无效仍失败。
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_complex_divide_range import _acl_include

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host C++17 compiler required")
    include = _acl_include(toolkit_roots)
    if include is None:
        pytest.skip("CANN acl/acl.h not found; set ACL_INCLUDE_PATH to run")
    binary = tmp_path / "cholesky-destroy-test"
    built = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-pthread",
            "-I",
            str(ROOT / "include"),
            "-I",
            include,
            str(ROOT / "src/utils/aclsolver_auxiliary.cpp"),
            str(ROOT / "test/cholesky/destroy_test.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert built.returncode == 0, built.stderr[-2000:]
    ran = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=120, check=False
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    passed = re.search(r"(\d+) cases PASS", ran.stdout)
    assert passed, ran.stdout
    row = re.search(
        r"^\| `cholesky_destroy_ownership` \|(.*)$",
        README.read_text(encoding="utf-8"),
        re.M,
    )
    assert row, "README 缺少 cholesky_destroy_ownership 行"
    assert f"{_chinese_numeral(int(passed.group(1)))}项" in row.group(1), (
        f"destroy 回归实际 {passed.group(1)} 项，README 行：「{row.group(1)[:60]}」"
    )


# ---------------------------------------------------------------------------
# aclsolverSetStream 的空流注入守卫（#811）：逐字抽取生产函数在 Host 编译执行。该函数是全仓
# 入口流语义的源点，与各入口的消费点守卫构成双层口径；同文件的 destroy 回归需要 CANN 头文件，
# 本用例只依赖标准库桩，无 CANN 环境也执行。
# ---------------------------------------------------------------------------
AUXILIARY_SOURCE = ROOT / "src" / "utils" / "aclsolver_auxiliary.cpp"

SETSTREAM_PREAMBLE = r"""
#include <cstdio>
using aclrtStream = void*;
using aclsolverHandle_t = void*;
using aclsolverStatus_t = int;
constexpr int ACLSOLVER_STATUS_SUCCESS = 0, ACLSOLVER_STATUS_INVALID_VALUE = 3,
              ACLSOLVER_STATUS_HANDLE_IS_NULLPTR = 9;
struct _aclsolver_handle { aclrtStream stream; };
inline _aclsolver_handle* ToInternal(aclsolverHandle_t handle) {
    return reinterpret_cast<_aclsolver_handle*>(handle);
}
namespace Cholesky {
inline aclsolverStatus_t ReportError(aclsolverStatus_t status, const char*) { return status; }
}
"""

SETSTREAM_DRIVER = r"""
int main() {
    _aclsolver_handle handle{};
    int token = 0;
    int bound = aclsolverSetStream(&handle, &token);
    int nullStream = aclsolverSetStream(&handle, nullptr);
    int nullHandle = aclsolverSetStream(nullptr, &token);
    std::printf("RESULT %d %d %d %d\n", bound, nullStream, nullHandle, handle.stream == &token);
    return 0;
}
"""


def extract_set_stream():
    """Return the aclsolverSetStream text taken verbatim from the production source."""
    text = AUXILIARY_SOURCE.read_text(encoding="utf-8")
    start = text.index("aclsolverStatus_t aclsolverSetStream(")
    end = text.index("\n    }\n", start) + len("\n    }\n")
    return text[start:end]


def test_set_stream_rejects_null_stream(tmp_path):
    """SetStream(handle, nullptr) 返回 INVALID_VALUE 且不改写已有绑定；空句柄返回 HANDLE_IS_NULLPTR。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted aclsolverSetStream")
    source = tmp_path / "set_stream.cpp"
    source.write_text(
        SETSTREAM_PREAMBLE + extract_set_stream() + SETSTREAM_DRIVER, encoding="utf-8"
    )
    binary = tmp_path / "set_stream"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True
    )
    # RESULT <正常绑定> <空流> <空句柄> <空流调用后原绑定是否保持>
    assert completed.stdout.split() == ["RESULT", "0", "3", "9", "1"], (
        completed.stdout + completed.stderr
    )
