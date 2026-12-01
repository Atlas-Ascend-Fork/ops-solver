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
import shutil
import subprocess
import sys
from pathlib import Path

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
