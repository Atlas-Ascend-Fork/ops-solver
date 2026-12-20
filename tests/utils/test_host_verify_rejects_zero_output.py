# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""verify 链对全零输出的拒绝回归（含 golden 正向对照，issue #747）。

getrs 族（sgetrs/cgetrs）已迁入声明式冒烟框架，其"全零输出必判失败"的回归由
tests/common/test_host_solver_smoke.py 与 tests/utils/test_host_nonfinite_accuracy_verdict.py 覆盖。
"""

import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
# op -> (gen_data 参数, [(零输出文件, 同尺寸来源)], verify 参数, 正向对照 golden→output 拷贝)
# 正向对照：gen_data 产出可直接作为输出的 golden（批量求逆的 Ainv、cheevj 的 V/W）的算子，先断言 verify 通过，
# 再置零断言失败——确保失败来自判定逻辑而非脚本异常；其余算子的 golden 与设备输出命名不
# 一一对应（cgetri/sgetri 的 gen 不产出 golden，getrs 的参考由 verify 自行计算），只做反向断言
# （非零退出 + 无 Traceback + 判定失败标记）。
# 含 "/" 的来源为 input/ 下的同尺寸文件；"<dtype>:<索引表达式>"（如 uint32:min(0,1)、complex64:1）
# 按 gen_data 的整数参数推导字节数，避免主元/tau 的尺寸硬编码随参数漂移。
# 已迁入声明式冒烟框架的算子（spotrf/cpotrf/cpotrs/cpotri/cpotrf_batched/sgetrs/cgetrs/
# cgetrf/cgetri/cgetri_batched/cmatinv_batched/sgetri/cgeqrf/cheevj）不在本表：其判定逻辑回归见
# tests/common/test_host_solver_smoke.py 与 tests/utils/test_host_nonfinite_accuracy_verdict.py
# （求逆族的整块全零输出硬失败由 solver_smoke.compare.inverse_residual 守护，QR 的全零
# 因子拒绝由 compare.qr_residual 的 DQRT01 判据守护，cheevj 的全零特征值/特征向量拒绝由
# compare.eigen_residual 守护，见 tests/cheevj/ut/test_host_cheevj_basis_verdict.py）。
CASES = {
    "sgetrf": (
        ["16", "16"],
        [("output/A_gm.bin", "input/A_gm.bin"), ("output/W_gm.bin", "uint32:min(0,1)")],
        ["16", "16"],
        [],
    ),
}


_DTYPE_BYTES = {"uint32": 4, "float32": 4, "complex64": 8}


def _size_bytes(spec, gen_args):
    """把 "<dtype>:<索引表达式>" 尺寸描述换算为字节数（索引指向 gen_data 的整数参数）。"""
    dtype, expression = spec.split(":")
    integers = [int(value) for value in gen_args if value.lstrip("-").isdigit()]
    if expression.startswith("min("):
        indexes = [int(value) for value in expression[4:-1].split(",")]
        count = min(integers[index] for index in indexes)
    else:
        count = integers[int(expression)]
    return _DTYPE_BYTES[dtype] * count


def _env():
    env = {key: value for key, value in os.environ.items() if key != "LD_LIBRARY_PATH"}
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), env.get("PYTHONPATH", "")])
    )
    return env


def _run(script, args, cwd):
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _prepare(tmp_path, op):
    data = tmp_path / "tests" / op / "data"
    data.parent.mkdir(parents=True)
    shutil.copytree(
        ROOT / "tests" / op / "data",
        data,
        ignore=shutil.ignore_patterns("__pycache__", "input", "output", "golden"),
    )
    shutil.copytree(
        ROOT / "tests" / "utils",
        tmp_path / "tests" / "utils",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # tests/utils 之外的共享模块（如 tests/common/complex_qr 的 require()）同样复制，
    # 并把仓库根加入 PYTHONPATH 兜底，避免副本脚本以 __file__ 推导根后 import 失败
    common = ROOT / "tests" / "common"
    if common.is_dir():
        shutil.copytree(
            common,
            tmp_path / "tests" / "common",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    for name in ("input", "output", "golden"):
        (data / name).mkdir(exist_ok=True)
    return data


@pytest.mark.parametrize("op", sorted(CASES))
def test_verify_rejects_all_zero_outputs(tmp_path, op):
    gen_args, zero_targets, verify_args, positive = CASES[op]
    data = _prepare(tmp_path, op)
    generated = _run(data / "gen_data.py", gen_args, tmp_path)
    assert generated.returncode == 0, generated.stdout + generated.stderr
    if positive:
        # 正向对照：golden 作为输出时 verify 必须通过，证明链路本身能判对
        for source, target in positive:
            shutil.copyfile(data / source, data / target)
        control = _run(data / "verify_result.py", verify_args, tmp_path)
        control_out = control.stdout + control.stderr
        assert control.returncode == 0, (
            f"{op}: golden 作为输出时 verify 未通过\n{control_out}"
        )
    for target, source in zero_targets:
        size = (
            (data / source).stat().st_size
            if "/" in source
            else _size_bytes(source, gen_args)
        )
        (data / target).write_bytes(b"\0" * size)
    verified = _run(data / "verify_result.py", verify_args, tmp_path)
    combined = verified.stdout + verified.stderr
    assert verified.returncode != 0, f"{op}: verify 对全零输出判通过\n{combined}"
    assert "[Success]" not in combined, f"{op}: 全零输出不应出现 [Success]\n{combined}"
    # 失败须来自判定逻辑而非脚本异常（ImportError/numpy 栈回溯同样非零退出）
    assert "Traceback" not in combined, (
        f"{op}: verify 以异常退出而非判定失败\n{combined}"
    )
    assert re.search(r"\[Failed\]|invalid", combined, re.IGNORECASE), (
        f"{op}: 输出缺少判定失败标记\n{combined}"
    )


# ---------------------------------------------------------------------------
# gen_data 的参数域校验（#466）：非正尺寸必须在写出任何文件之前以非零退出。
# build.sh --run 不带参数依次调用 gen_data / 测试程序 / verify，三者的默认尺寸必须一致。
# ---------------------------------------------------------------------------
INVALID_SIZE_ARGS = [
    ("sgetrf", ["0", "16"]),
]

# sys.argv[k] if len(sys.argv) > k else <默认值>；默认值是整数字面量或同文件定义的整常量名
_DEFAULT_PATTERN = re.compile(
    r"sys\.argv\[(\d+)\]\)? if len\(sys\.argv\) > \d else (\w+)(?![\w.])"
)
# argparse 形态：add_argument("m"/"n", ..., default=32 / default="32")
_ARG_DEFAULT_PATTERN = re.compile(
    r'add_argument\(\s*"(m|n)".*?default\s*=\s*(?:"(\d+)"|(\w+))', re.S
)
_ARG_INDEX = {"m": 0, "n": 1}


def _int_constant(text, token):
    """把默认值记号解析成整数：数字字面量直接转换，否则查找同文件顶格定义的整常量。"""
    if token.isdigit():
        return int(token)
    constant = re.search(rf"^{token} = (\d+)$", text, re.M)
    return int(constant.group(1)) if constant else None


def _default_sizes(path):
    """收集脚本里 argv 下标 → 默认尺寸，兼容 sys.argv 三元式与 argparse default。"""
    text = path.read_text(encoding="utf-8")
    sizes = {}
    for index, token in _DEFAULT_PATTERN.findall(text):
        value = _int_constant(text, token)
        if value is not None:
            sizes.update({int(index): value})
    for name, quoted, token in _ARG_DEFAULT_PATTERN.findall(text):
        value = _int_constant(text, quoted or token)
        if value is not None:
            sizes[_ARG_INDEX[name]] = value
    return sizes


@pytest.mark.parametrize("op,args", INVALID_SIZE_ARGS)
def test_gen_data_rejects_invalid_size_before_writing(tmp_path, op, args):
    data = _prepare(tmp_path, op)
    for name in ("input", "output", "golden"):
        shutil.rmtree(data / name)
    before = set(data.rglob("*"))
    rejected = _run(data / "gen_data.py", args, tmp_path)
    assert rejected.returncode != 0, rejected.stdout + rejected.stderr
    produced = sorted(
        str(path.relative_to(data)) for path in set(data.rglob("*")) - before
    )
    assert produced == [], (
        f"tests/{op}/data/gen_data.py {args} 被拒绝前已写出 {produced}"
    )


@pytest.mark.parametrize(
    "op",
    [
        "sgetrf",
    ],
)
def test_gen_data_and_verify_default_sizes_agree(op):
    data = ROOT / "tests" / op / "data"
    gen_sizes = _default_sizes(data / "gen_data.py")
    verify_sizes = _default_sizes(data / "verify_result.py")
    assert gen_sizes, f"{op}: gen_data.py default sizes not recognized"
    assert verify_sizes, f"{op}: verify_result.py default sizes not recognized"
    assert gen_sizes == verify_sizes, op


# ---------------------------------------------------------------------------
# cholesky 族交给 fixtures.generate()/verify() 的算子名。按目录名推导对多数目录成立，但
# cpotrf_950 必须显式用 "cpotrf"——推导会得到 "cpotrf_950"，case_specs 里两条 nonpositive
# （负对角元）回归用例被换成 singular，判据分支（cpu_reference/lapack_ratio/read_case 的
# `op == "cpotrf"`）也整体落空；cpotrs_batched 必须归一化成驼峰 "cpotrsBatched"，否则
# UB launch 边界与 partial warp 的专属分支静默漏 14 条用例（issue #658）。
# 已迁入声明式框架的算子由 tests/<op>/st/golden.py 的 OP 常量固定该名字，runner 的
# generate/verify 都以它为准；本用例逐个校验这些声明。tests/cholesky 的样例
# （n/lda、3I + 0.1J、b = 1、填充值）是 cholesky_test.cpp 的硬编码契约：SampleInput 在 fileIo 模式读入
# 这两份文件，VerifySolution / VerifyInverse 按 3I + 0.1J 推出的闭式 golden 校验。回退后：950 构建不再
# 产出负对角元回归数据，样例与测试程序的闭式 golden 漂移，而 Host 回归 全量仍为绿。
# ---------------------------------------------------------------------------
# (目录名, 声明式套件最终交给 fixtures 的算子名)。只列 fixture profile 的套件：
# spotrf 走 cli profile，数据与判据都在 cases.json 声明，不经 fixtures.generate。
CHOLESKY_DECLARED = (
    ("cpotrs", "cpotrs"),
    ("cpotri", "cpotri"),
    ("cpotrf_batched", "cpotrfBatched"),
    ("cpotrs_batched", "cpotrsBatched"),
    ("cpotrf_950", "cpotrf"),
)
SAMPLE_CONSTANT = re.compile(r"constexpr int SAMPLE_N = (\d+), SAMPLE_LD = (\d+);")
SAMPLE_PADDING = re.compile(r"constexpr float SAMPLE_PADDING = (-?[\d.]+)f;")
SAMPLE_TEST_SOURCE = ROOT / "tests" / "cholesky" / "cholesky_test.cpp"


def test_cholesky_family_gen_data_hooks_pass_the_expected_operator():
    """声明式套件的 st/golden.py 必须把 fixtures 判据用的算子名逐个固定。"""
    for name, operator in CHOLESKY_DECLARED:
        module = runpy.run_path(str(ROOT / "tests" / name / "st" / "golden.py"))
        assert module["OP"] == operator, name


def test_cholesky_sample_fixture_matches_the_test_binary_constants(tmp_path):
    """tests/cholesky/data/gen_data.py 的样例矩阵、右端与填充值须等于 cholesky_test.cpp 的硬编码常量。"""
    data = tmp_path / "tests" / "cholesky" / "data"
    data.mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/cholesky/data/gen_data.py", data / "gen_data.py")
    assert _run(data / "gen_data.py", [], tmp_path).returncode == 0
    source = SAMPLE_TEST_SOURCE.read_text(encoding="utf-8")
    n, ld = map(int, SAMPLE_CONSTANT.search(source).groups())
    padding = float(SAMPLE_PADDING.search(source).group(1))
    a = np.fromfile(data / "input" / "a.bin", np.float32)
    b = np.fromfile(data / "input" / "b.bin", np.float32)
    expected = np.full((n, ld), padding, dtype=np.float32)
    expected[:, :n] = np.eye(n) * 3 + 0.1
    rhs = np.full(ld, padding, dtype=np.float32)
    rhs[:n] = 1
    assert np.array_equal(a, expected.ravel()) and np.array_equal(b, rhs)
