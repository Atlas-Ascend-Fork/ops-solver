# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""verify 链对全零输出的拒绝回归（含 golden 正向对照，issue #747）。"""

import os
import re
import runpy
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
# op -> (gen_data 参数, [(零输出文件, 同尺寸来源)], verify 参数, 正向对照 golden→output 拷贝)
# 正向对照：gen_data 产出可直接作为输出的 golden（批量求逆的 Ainv、cheevj 的 V/W）的算子，先断言 verify 通过，
# 再置零断言失败——确保失败来自判定逻辑而非脚本异常；其余算子的 golden 与设备输出命名不
# 一一对应（cgetri/sgetri 的 gen 不产出 golden，getrs 的参考由 verify 自行计算），只做反向断言
# （非零退出 + 无 Traceback + 判定失败标记）。
# cpotrf 的 *_std.bin 为 NumPy 参考而非设备输出，不置零。
# 含 "/" 的来源为 input/ 下的同尺寸文件；"<dtype>:<索引表达式>"（如 uint32:min(0,1)、complex64:1）
# 按 gen_data 的整数参数推导字节数，避免主元/tau 的尺寸硬编码随参数漂移。
CASES = {
    "cgetri": (
        ["3"],
        [("output/A_gm.bin", "input/A_gm.bin")],
        ["3"],
        [],
    ),
    "cgetri_batched": (
        ["48", "2"],
        [("output/Ainv_gm.bin", "input/A_gm.bin")],
        ["48", "2"],
        [("golden/Ainv_gm.bin", "output/Ainv_gm.bin")],
    ),
    "cmatinv_batched": (
        ["3", "2"],
        [("output/Ainv_gm.bin", "input/A_gm.bin")],
        ["3", "2"],
        [("golden/Ainv_gm.bin", "output/Ainv_gm.bin")],
    ),
    "sgetri": (["4"], [("output/A_gm.bin", "input/A_gm.bin")], ["4"], []),
    "cgetrf": (
        ["16", "16"],
        [("output/A_gm.bin", "input/A_gm.bin"), ("output/W_gm.bin", "uint32:min(0,1)")],
        ["16", "16"],
        [],
    ),
    "sgetrf": (
        ["16", "16"],
        [("output/A_gm.bin", "input/A_gm.bin"), ("output/W_gm.bin", "uint32:min(0,1)")],
        ["16", "16"],
        [],
    ),
    "cgetrs": (
        ["16", "4"],
        [("output/X_gm.bin", "input/B_gm.bin")],
        ["16", "4"],
        [],
    ),
    "sgetrs": (
        ["16", "4"],
        [("output/X_gm.bin", "input/B_gm.bin")],
        ["16", "4"],
        [],
    ),
    "cgeqrf": (
        ["16", "8"],
        [("output/R_gm.bin", "input/A_gm.bin"), ("output/tau.bin", "complex64:1")],
        ["16", "8"],
        [],
    ),
    "cheevj": (
        ["8", "V", "L"],
        [("output/V_gm.bin", "input/A_gm.bin"), ("output/W_gm.bin", "float32:0")],
        ["8", "V", "L"],
        [
            ("golden/V_golden.bin", "output/V_gm.bin"),
            ("golden/W_golden.bin", "output/W_gm.bin"),
        ],
    ),
    "cpotrf": (
        ["128"],
        [("output/U_gm.bin", "input/A_gm.bin"), ("output/L_gm.bin", "input/A_gm.bin")],
        ["128"],
        [],
    ),
    "spotrf": (
        ["--n", "16"],
        [("output/A_gm.bin", "input/A_gm.bin")],
        ["--n", "16"],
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
    data = tmp_path / "test" / op / "data"
    data.parent.mkdir(parents=True)
    shutil.copytree(
        ROOT / "test" / op / "data",
        data,
        ignore=shutil.ignore_patterns("__pycache__", "input", "output", "golden"),
    )
    shutil.copytree(
        ROOT / "test" / "utils",
        tmp_path / "test" / "utils",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # test/utils 之外的共享模块（如 test/common/complex_qr 的 require()）同样复制，
    # 并把仓库根加入 PYTHONPATH 兜底，避免副本脚本以 __file__ 推导根后 import 失败
    common = ROOT / "test" / "common"
    if common.is_dir():
        shutil.copytree(
            common,
            tmp_path / "test" / "common",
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
    ("cgetrf", ["0", "16"]),
    ("cgetri", ["0"]),
    ("cgetri_batched", ["0", "2"]),
    ("cgetrs", ["16", "0"]),
    ("cmatinv_batched", ["3", "0"]),
    ("sgetrf", ["0", "16"]),
    ("sgetri", ["0"]),
    ("sgetrs", ["16", "0"]),
    ("cheevj", ["0"]),
    ("spotrf", ["--n", "0"]),
    ("spotrf", ["--n", "8193"]),
]

# sys.argv[k] if len(sys.argv) > k else <默认值>；默认值是整数字面量或同文件定义的整常量名
_DEFAULT_PATTERN = re.compile(
    r"sys\.argv\[(\d+)\]\)? if len\(sys\.argv\) > \d else (\w+)(?![\w.])"
)


def _int_constant(text, token):
    """把默认值记号解析成整数：数字字面量直接转换，否则查找同文件顶格定义的整常量。"""
    if token.isdigit():
        return int(token)
    constant = re.search(rf"^{token} = (\d+)$", text, re.M)
    return int(constant.group(1)) if constant else None


def _default_sizes(path):
    """收集脚本里 "sys.argv[k] if len(sys.argv) > k else <默认值>" 的默认尺寸（argv 下标 → 整数）。"""
    text = path.read_text(encoding="utf-8")
    sizes = {}
    for index, token in _DEFAULT_PATTERN.findall(text):
        value = _int_constant(text, token)
        if value is not None:
            sizes.update({int(index): value})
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
        f"test/{op}/data/gen_data.py {args} 被拒绝前已写出 {produced}"
    )


@pytest.mark.parametrize(
    "op",
    [
        "cgetrf",
        "sgetrf",
        "cgetrs",
        "sgetrs",
        "cgetri_batched",
        "cmatinv_batched",
        "cheevj",
        "cgeqrf",
    ],
)
def test_gen_data_and_verify_default_sizes_agree(op):
    data = ROOT / "test" / op / "data"
    assert _default_sizes(data / "gen_data.py") == _default_sizes(
        data / "verify_result.py"
    ), op


# ---------------------------------------------------------------------------
# cholesky 族的数据钩子。5 个薄封装 test/<op>/data/gen_data.py 只做一件事：调用
# test/utils/cholesky/fixtures.py 的 generate()，其中只有 cpotrf_950 显式传算子名 "cpotrf"——按目录名
# 推导会得到 "cpotrf_950"，case_specs 里两条 nonpositive（负对角元）回归用例被换成 singular；其余四个
# 不传，由 generate 按目录名推导。test/cholesky 的样例（n/lda、3I + 0.1J、b = 1、填充值）是
# cholesky_test.cpp 的硬编码契约：SampleInput 在 fileIo 模式读入这两份文件，VerifySolution /
# VerifyInverse 按 3I + 0.1J 推出的闭式 golden 校验。回退后：950 构建不再产出负对角元回归数据，
# 样例与测试程序的闭式 golden 漂移，而 Host 回归 全量仍为绿。
# ---------------------------------------------------------------------------
# (目录名, generate 最终使用的算子名；未显式传入时按目录名推导)
CHOLESKY_FAMILY = (
    ("cpotrf_950", "cpotrf"),
    ("cpotrf_batched", "cpotrfBatched"),
    ("cpotri", "cpotri"),
    ("cpotrs", "cpotrs"),
    ("cpotrs_batched", "cpotrsBatched"),
)
SAMPLE_CONSTANT = re.compile(r"constexpr int SAMPLE_N = (\d+), SAMPLE_LD = (\d+);")
SAMPLE_PADDING = re.compile(r"constexpr float SAMPLE_PADDING = (-?[\d.]+)f;")
SAMPLE_TEST_SOURCE = ROOT / "test" / "cholesky" / "cholesky_test.cpp"


def test_cholesky_family_gen_data_hooks_pass_the_expected_operator(monkeypatch):
    """cpotrf_950 必须显式传 "cpotrf"，5 个薄封装最终交给 generate 的算子名逐个固定。"""
    recorded = []

    def fake_generate(_root, op=None):
        recorded.append(op)

    stub = types.ModuleType("fixtures")
    stub.generate = fake_generate
    # 薄封装会往 sys.path 前插 test/utils/cholesky：换成副本，用例结束后不留全局状态
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "fixtures", stub)
    for name, _ in CHOLESKY_FAMILY:
        gen_data = ROOT / "test" / name / "data" / "gen_data.py"
        # runpy.run_path 会把 sys.argv[0] 换成脚本路径但保留 pytest 的其余参数。
        # 薄封装以 argv[0] == __file__ 判定“作为脚本执行”后调用 argparse，pytest 的
        # `-q <file>` 会被当成脚本参数而失败；按真实脚本调用方式只保留脚本路径。
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", [str(gen_data)])
            runpy.run_path(str(gen_data), run_name="__main__")
    assert len(recorded) == len(CHOLESKY_FAMILY)
    for (name, operator), passed in zip(CHOLESKY_FAMILY, recorded):
        assert (passed or name.replace("_batched", "Batched")) == operator, name


def test_cholesky_sample_fixture_matches_the_test_binary_constants(tmp_path):
    """test/cholesky/data/gen_data.py 的样例矩阵、右端与填充值须等于 cholesky_test.cpp 的硬编码常量。"""
    data = tmp_path / "test" / "cholesky" / "data"
    data.mkdir(parents=True)
    shutil.copyfile(ROOT / "test/cholesky/data/gen_data.py", data / "gen_data.py")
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


# ---------------------------------------------------------------------------
# GETRS 校验脚本的非正尺寸拒绝：nrhs=-1 曾被 numpy 的 reshape(n, -1) 当作"待推断的未知维"，按输入文件的
# 实际长度补齐后照常求解并打印 [Success] 退出 0；n / nrhs 为 0 与 n=-1 虽因 reshape 报错退出非 0，报的
# 却是 numpy 的形状错误而不是参数错误。gen_data 侧的同一条契约见上面的 INVALID_SIZE_ARGS。
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("op", ["cgetrs", "sgetrs"])
def test_getrs_verify_rejects_nonpositive_dimensions(tmp_path, op):
    data = _prepare(tmp_path, op)
    args = ["16", "4"]  # 与 CASES[op] 的 gen / verify 参数一致（16×4）
    assert _run(data / "gen_data.py", args, tmp_path).returncode == 0
    # 夹具自检：数据与 verify 参数一致时，正常调用不以参数错误退出
    baseline = _run(data / "verify_result.py", args, tmp_path)
    assert "must be positive" not in baseline.stdout + baseline.stderr
    for n, nrhs in ((16, 0), (0, 4), (16, -1), (-1, 4)):
        rejected = _run(data / "verify_result.py", [str(n), str(nrhs)], tmp_path)
        combined = rejected.stdout + rejected.stderr
        assert rejected.returncode != 0, f"{op}: n={n} nrhs={nrhs} 判通过\n{combined}"
        assert "[Success]" not in combined, (
            f"{op}: n={n} nrhs={nrhs} 出现 [Success]\n{combined}"
        )
        assert "must be positive" in combined, (
            f"{op}: n={n} nrhs={nrhs} 未点名参数错误\n{combined}"
        )
