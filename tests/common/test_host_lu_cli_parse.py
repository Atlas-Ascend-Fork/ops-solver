# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""复数 LU 家族四个测试程序与 sgetrf_subnormal_pivot_test 的命令行整数严格解析：程序在 Host 编译，运行时与算子打桩。"""

from pathlib import Path
import subprocess

import pytest

from common.lu_cli_program import PROGRAMS, ROOT, build_program


def run_binary(binary, argv):
    """运行测试程序，返回 CompletedProcess（断言时把 stdout 与 stderr 合并后再看）。"""
    return subprocess.run(
        [str(binary), *argv], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    ("size", "error"), [(7, "short input"), (8, ""), (9, "extra input")]
)
def test_complex_lu_reader_requires_exact_matrix_size(tmp_path, size, error):
    source = tmp_path / "read_matrix.cpp"
    header = (ROOT / "tests/utils/complex_solver_test.h").as_posix()
    source.write_text(
        f'#include "{header}"\n'
        "int main(int, char** argv) {\n"
        "    try { ComplexSolverTest::ReadMatrix(argv[1], 1, 1, 1); }\n"
        "    catch (const std::runtime_error& error) {\n"
        "        std::cerr << error.what() << '\\n';\n"
        "        return 1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    binary = build_program(tmp_path, "read_matrix", source)
    fixture = tmp_path / "A_gm.bin"
    fixture.write_bytes(bytes(size))
    result = run_binary(binary, [str(fixture)])
    assert result.returncode == (1 if error else 0), result.stdout + result.stderr
    assert result.stderr.startswith(error) if error else result.stderr == ""


def test_complex_lu_writer_reports_flush_failure(tmp_path):
    full_device = Path("/dev/full")
    if not full_device.is_char_device():
        pytest.skip("/dev/full is required to reproduce a buffered write failure")

    source = tmp_path / "write_matrix.cpp"
    header = (ROOT / "tests/utils/complex_solver_test.h").as_posix()
    source.write_text(
        f'#include "{header}"\n'
        "int main(int, char** argv) {\n"
        "    try { ComplexSolverTest::WriteMatrix(argv[1], {{1, 0}}, 1, 1, 1); }\n"
        "    catch (const std::runtime_error& error) {\n"
        "        std::cerr << error.what() << '\\n';\n"
        "        return 1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    binary = build_program(tmp_path, "write_matrix", source)
    target = tmp_path / "A_gm.bin"
    normal = run_binary(binary, [str(target)])
    assert normal.returncode == 0, normal.stdout + normal.stderr
    assert target.stat().st_size == 8

    failure = run_binary(binary, [str(full_device)])
    assert failure.returncode == 1, failure.stdout + failure.stderr
    assert "write /dev/full" in failure.stderr


def with_value_at(accepted, position, value):
    """把整数参数元组中第 position 个位置换成 value，其余位置保持不变。"""
    argv = list(accepted)
    argv[position] = value
    return argv


@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_non_integer_argument_is_rejected(tmp_path, program):
    """命令行里每个参数位置上的非整数参数（如 32x、0x）都须被拒绝并以非 0 退出，不能像 std::atoi 那样截成前缀数字继续执行。"""
    binary = build_program(tmp_path, program)
    _, rejected, accepted = PROGRAMS[program]

    for argv, message in rejected:
        outcome = run_binary(binary, argv)
        output = outcome.stdout + outcome.stderr
        assert outcome.returncode != 0, " ".join(argv) + output
        assert message in output, " ".join(argv) + output
    # 每个参数位置（device_id、m、n 或 batch）依次换成 32x：都须在解析阶段被拒绝并报告原因
    for position in range(len(accepted)):
        argv = with_value_at(accepted, position, "32x")
        outcome = run_binary(binary, argv)
        output = outcome.stdout + outcome.stderr
        assert outcome.returncode != 0, " ".join(argv) + output
        rejected_message = (
            "invalid integer argument for" in output or "must be an integer" in output
        )
        assert rejected_message, " ".join(argv) + output
    # 对照：整数参数能通过解析（之后的数值校验依赖设备，这里只看解析阶段）
    outcome = run_binary(binary, accepted)
    assert "invalid integer argument" not in outcome.stdout + outcome.stderr
    assert "must be an integer" not in outcome.stdout + outcome.stderr


@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_out_of_range_argument_is_rejected(tmp_path, program):
    """每个参数位置上超出 int32 表示范围的整数（std::stoi 抛 std::out_of_range）都以非 0 退出，不能截断或回绕后继续执行。"""
    binary = build_program(tmp_path, program)
    accepted = PROGRAMS[program][2]
    for position in range(len(accepted)):
        for value in ("2147483648", "99999999999999999999"):
            argv = with_value_at(accepted, position, value)
            outcome = run_binary(binary, argv)
            output = outcome.stdout + outcome.stderr
            assert outcome.returncode != 0, " ".join(argv) + output
            assert "stoi" in output, " ".join(argv) + output


@pytest.mark.parametrize(
    "program", ["cgetrf", "cgetri", "cgetri_batched", "cmatinv_batched"]
)
def test_parse_perf_args_rejects_extra_trailing_arguments(tmp_path, program):
    """常规与 perf 模式下超出支持位置参数个数的多余尾参必须报错并拒绝执行。"""
    binary = build_program(tmp_path, program)
    accepted = PROGRAMS[program][2]
    for argv in ((*accepted, "extra"), ("perf", *accepted, "extra")):
        outcome = run_binary(binary, argv)
        output = outcome.stdout + outcome.stderr
        assert outcome.returncode != 0, " ".join(argv) + output
        assert "too many CLI arguments" in output, " ".join(argv) + output
