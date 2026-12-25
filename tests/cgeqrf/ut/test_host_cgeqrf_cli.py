# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cgeqrf CLI argument and devInfo regressions."""

import os
import subprocess

from common.cli_test_program import CASES, build_program


def test_cgeqrf_cli_arguments_are_parsed_strictly(tmp_path):
    """cgeqrf_test 的命令行整数须完整解析，非法 deviceId 与字节数溢出的 M·N 在读取输入之前即被拒绝。"""
    binary, _ = build_program(tmp_path, "cgeqrf")
    rejected = {
        ("0", "8x", "4"): "Invalid integer argument for M or N.",
        ("-1", "8", "4"): "Invalid deviceId.",
        ("0", "2147483647", "2147483647"): "Invalid or overflowing M, N",
        ("0", "8", "4", "extra"): "Too many arguments.",
        ("0", "8", "neg", "extra"): "Too many arguments.",
    }
    for arguments, message in rejected.items():
        run = subprocess.run(
            [str(binary), *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        output = run.stdout + run.stderr
        assert run.returncode != 0, " ".join(arguments) + "\n" + output
        assert message in output, " ".join(arguments) + "\n" + output
        assert "ReadFile" not in output, " ".join(arguments) + "\n" + output


def test_cgeqrf_reports_nonzero_device_info(tmp_path):
    """接口返回成功但 devInfo 非零（设备侧报告的参数错误）时，cgeqrf_test 须以非 0 退出并打印 info。"""
    binary, arguments = build_program(tmp_path, "cgeqrf")
    _, _, relative, size, _ = CASES["cgeqrf"]
    data = tmp_path / relative
    data.parent.mkdir(parents=True)
    data.write_bytes(bytes(size))
    run = subprocess.run(
        [str(binary), *arguments],
        cwd=tmp_path,
        env={**os.environ, "CGEQRF_STUB_INFO": "-4"},
        capture_output=True,
        text=True,
        check=False,
    )
    output = run.stdout + run.stderr
    assert run.returncode != 0, output
    assert "info: -4" in output, output
