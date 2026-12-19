# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""QUICKSTART 常见错误码表与 cann_ops_solver_common.h 的状态码枚举一致（#866）。"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADER = ROOT / "include" / "cann_ops_solver_common.h"
QUICKSTART = ROOT / "docs" / "QUICKSTART.md"
# 中英两份 QUICKSTART 的错误码表同源：只钉 zh 侧会放走 en 镜像的漂移
QUICKSTART_EN = ROOT / "docs" / "QUICKSTART_en.md"


def header_status_codes():
    """头文件枚举：ACLSOLVER_STATUS_<NAME> = <value>。"""
    codes = {}
    for name, value in re.findall(
        r"ACLSOLVER_STATUS_([A-Z_]+) = (\d+)", HEADER.read_text(encoding="utf-8")
    ):
        codes[name] = int(value)
    return codes


def quickstart_status_codes(path):
    """QUICKSTART「常见错误码」表的行：`ACLSOLVER_STATUS_<NAME>` | <value>。"""
    codes = {}
    pattern = r"^\| `ACLSOLVER_STATUS_([A-Z_]+)` \| (\d+) \|"
    for name, value in re.findall(pattern, path.read_text(encoding="utf-8"), re.M):
        codes[name] = int(value)
    return codes


def test_quickstart_lists_every_status_code_with_header_value():
    header = header_status_codes()
    for quickstart in (QUICKSTART, QUICKSTART_EN):
        documented = quickstart_status_codes(quickstart)
        assert documented, f"{quickstart.name} 缺少常见错误码表"
        assert documented == header, f"{quickstart.name} 错误码表与头文件枚举不一致"
