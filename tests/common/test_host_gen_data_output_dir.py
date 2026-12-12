# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""cgetrf / cgetri_batched / cmatinv_batched 的 gen_data.py 须预建 output/ 目录。"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# 测试二进制经 std::ofstream（RunSingle / RunBatched）写 data/output/*.bin 的算子；ofstream 不自建目录
OUTPUT_WRITERS = ("cgetrf", "cgetri_batched", "cmatinv_batched")


@pytest.mark.parametrize("op", OUTPUT_WRITERS)
def test_gen_data_pre_creates_output_directory(tmp_path, op):
    # gen_data.py 按 __file__ 定位数据目录：拷到空目录里运行，模拟新克隆（或 build.sh --run
    # 清理过 data/output 之后）的状态
    data = tmp_path / "tests" / op / "data"
    data.mkdir(parents=True)
    script = data / "gen_data.py"
    shutil.copyfile(ROOT / "tests" / op / "data" / "gen_data.py", script)
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (data / "output").is_dir(), (
        f"tests/{op}/data/gen_data.py 未预建 output/ 目录：测试二进制写 output/*.bin 会失败"
    )
