# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared smoke-test framework: declared cases, generation, execution and comparison.

模块之间使用 ``from solver_smoke import ...`` 的绝对导入，因此本包既可以直接以脚本
方式运行（runner.py 自己引导 sys.path），也可以作为 ``common.solver_smoke`` 包导入
（算子 golden.py 的引用方式）。这里的引导保证两种入口下包内导入都成立。

__all__ 声明包内模块名（延迟属性，非即时导入）。
"""

import sys
from pathlib import Path

_COMMON_DIR = str(Path(__file__).resolve().parents[1])
if _COMMON_DIR not in sys.path:
    sys.path.insert(0, _COMMON_DIR)

__all__ = ["cases", "compare", "generator", "matrices", "operands", "runner"]
