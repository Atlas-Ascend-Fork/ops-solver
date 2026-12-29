# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""C++ 一致性测试基础库的主机自检。

在没有 NPU 的环境下编译并运行 tests/common/framework/selfcheck.cpp。
- LAPACK 参考实现对四种数据类型都给出正确的 xGETRF 结果，奇异矩阵的 info 与 LAPACK 语义一致。
- LU 残差检查能接受正确的分解结果，并能拒绝被人为破坏的结果。
- DSYEV 读取下三角，支持空矩阵并拒绝尺寸不匹配的输入。
- 实对称特征值检查接受已知谱分解，拒绝错误的特征值、特征向量和非有限值。

本机没有 g++ 或系统 LAPACK 时自动 skip。
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK = ROOT / "tests" / "common" / "framework"
SELFCHECK_PASSED = "failures=0"
EXPECTED_VERSION_ENV = "SOLVER_TEST_EXPECT_LAPACK_VERSION"

# 只调用 LAPACK 自带的版本查询例程，用来确认系统 LAPACK 可以链接。
LAPACK_PROBE = r"""
extern "C" void ilaver_(int* major, int* minor, int* patch);
int main()
{
    int major = 0;
    int minor = 0;
    int patch = 0;
    ilaver_(&major, &minor, &patch);
    return 0;
}
"""


def can_link_lapack(compiler, workdir):
    """Return True when a program calling LAPACK links and runs on this host."""
    source = workdir / "lapack_probe.cpp"
    binary = workdir / "lapack_probe"
    source.write_text(LAPACK_PROBE, encoding="utf-8")
    compiled = subprocess.run(
        [compiler, str(source), "-llapack", "-lblas", "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    if compiled.returncode != 0:
        return False
    return subprocess.run([str(binary)], check=False, timeout=60).returncode == 0


@pytest.fixture(scope="module")
def selfcheck(tmp_path_factory):
    """Build the self-check once; the caller decides how to run it."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to build the framework self-check")
    workdir = tmp_path_factory.mktemp("framework_selfcheck")
    if not can_link_lapack(compiler, workdir):
        pytest.skip(
            "System LAPACK is required: apt-get install -y libblas-dev liblapack-dev"
        )
    binary = workdir / "framework_selfcheck"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            # 残差检查依赖主机浮点计算的结果，编译条件与使用基础库的 gtest 目标保持一致。
            "-fno-fast-math",
            "-ffp-contract=off",
            "-I" + str(FRAMEWORK / "include"),
            str(FRAMEWORK / "selfcheck.cpp"),
            str(FRAMEWORK / "src" / "lapack_reference.cpp"),
            "-llapack",
            "-lblas",
            "-ldl",
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def run_selfcheck(binary, extra_env=None):
    env = dict(os.environ)
    # 其余场景不受外部设置的预期版本影响
    env.pop(EXPECTED_VERSION_ENV, None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [str(binary)], capture_output=True, text=True, check=False, timeout=120, env=env
    )


def test_lapack_reference_and_lu_checks_pass(selfcheck):
    """验证 xGETRF、DSYEV 参考结果及对应的归一化残差检查。"""
    completed = run_selfcheck(selfcheck)
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    summary = [
        line for line in completed.stdout.splitlines() if line.startswith("SELFCHECK ")
    ]
    assert len(summary) == 1 and summary[0].endswith(SELFCHECK_PASSED), output
    assert "[FAIL]" not in completed.stdout, output
    for dtype in ("float32", "float64", "complex64", "complex128"):
        assert f"[PASS] {dtype} zero column 5 of 16x16 info" in completed.stdout, output
        assert f"[PASS] corrupted factors are rejected {dtype}" in completed.stdout, (
            output
        )
        assert f"[PASS] NaN factors are rejected {dtype}" in completed.stdout, output
    assert "[PASS] zero column index out of range is rejected" in completed.stdout, (
        output
    )
    assert "[PASS] DSYEV lower triangle" in completed.stdout, output
    assert "[PASS] DSYEV empty matrix" in completed.stdout, output
    assert "[PASS] DSYEV mismatched dimensions are rejected" in completed.stdout, output
    for check in (
        "symmetric eigen decomposition",
        "symmetric eigen zero matrix",
        "wrong eigenbasis is rejected",
        "non-orthogonal eigenvectors are rejected",
        "inconsistent eigenvalues are rejected",
        "wrong reference eigenvalues are rejected",
        "NaN eigenvectors are rejected",
        "infinite eigenvalues are rejected",
    ):
        assert f"[PASS] {check}" in completed.stdout, output


def test_lapack_version_is_reported_and_mismatch_is_rejected(selfcheck):
    """自检输出实际链接的 LAPACK 版本；设置预期版本且不一致时判定失败。"""
    completed = run_selfcheck(selfcheck)
    lines = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith("LAPACK version: ")
    ]
    assert len(lines) == 1, completed.stdout
    version = lines[0].removeprefix("LAPACK version: ").strip()
    assert version.count(".") == 2, version

    mismatch = run_selfcheck(selfcheck, {EXPECTED_VERSION_ENV: "99.0.0"})
    assert mismatch.returncode != 0, mismatch.stdout
    assert "[FAIL] LAPACK version matches the expected one" in mismatch.stdout, (
        mismatch.stdout
    )

    matched = run_selfcheck(selfcheck, {EXPECTED_VERSION_ENV: version})
    assert matched.returncode == 0, matched.stdout
