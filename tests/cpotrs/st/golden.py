# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Golden mapping for the cpotrs declared smoke suite.

cpotrs 属于 fixture profile：输入与 CPU 参考由公共 Cholesky fixtures 生成，本模块只
把 cases.json 的声明字段翻译成公共 CaseSpec（见 tests/utils/cholesky/fixtures.py）。
判据同样是 LAPACK 后向残差比（fixtures.verify），迁移不改变严格度。
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils" / "cholesky"))
from fixtures import STATUS_INVALID_VALUE, CaseSpec  # noqa: E402

OP = "cpotrs"


def case_spec(case):
    """Map one declared case onto the shared CaseSpec contract."""
    n = case["n"]
    padding = case.get("padding", 0)
    expected_status = case.get("expected_status", 0)
    if expected_status not in (0, STATUS_INVALID_VALUE):
        raise ValueError(
            f"{case['name']}: unsupported expected_status {expected_status}"
        )
    return CaseSpec(
        index=0,
        n=n,
        nrhs=case.get("nrhs", 1),
        batch=case.get("batch", 1),
        upper=bool(case.get("upper", False)),
        lda=case.get("lda", max(1, n + padding)),
        ldb=case.get("ldb", max(1, n + 2 * padding)),
        expected_status=expected_status,
        kind=case.get("kind", "positive"),
        expected_info=case.get("expected_info", 0),
    )
