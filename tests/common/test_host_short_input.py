# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cheevj_test / cgeqrf_test / cpotrf_test 读取输入矩阵后校验实际读取字节数：测试程序在 Host 编译，算子与运行时打桩。"""

import subprocess

import pytest

from common.cli_test_program import CASES, build_program


@pytest.mark.parametrize("operator", sorted(CASES))
def test_truncated_input_matrix_is_rejected(tmp_path, operator):
    """输入文件短于矩阵应有字节数时以非 0 退出并报告读取失败；完整输入仍返回 0。"""
    binary, arguments = build_program(tmp_path, operator)
    _, _, relative, size, failure = CASES[operator]
    data = tmp_path / relative
    data.parent.mkdir(parents=True)

    def run():
        return subprocess.run(
            [str(binary), *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )

    data.write_bytes(bytes(size))
    complete = run()
    assert complete.returncode == 0, complete.stdout + complete.stderr
    data.write_bytes(bytes(8))
    truncated = run()
    assert truncated.returncode != 0, truncated.stdout + truncated.stderr
    assert failure in truncated.stdout + truncated.stderr
