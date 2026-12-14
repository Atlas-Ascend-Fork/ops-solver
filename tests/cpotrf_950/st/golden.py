# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Golden mapping for the cpotrf_950 declared smoke suite (fixture profile).

cpotrf_950 是 Ascend950 上 aclsolverCpotrf C API 的独立测试目录，但数据与判据与
cpotrf 完全同源，因此 OP 显式声明为 "cpotrf"（与迁移前 data/gen_data.py 的传参一致）：
按目录名 "cpotrf_950" 推导会让 case_specs 的 cpotrf 专属分支（nonpositive 负对角元回归
用例）落空并被换成 singular，属严格度回退。判据为 LAPACK 后向残差比（fixtures.verify），
迁移不改变严格度。
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils" / "cholesky"))
from fixtures import INVALID_FACTOR_KINDS, STATUS_INVALID_VALUE, CaseSpec  # noqa: E402

OP = "cpotrf"


def case_spec(case):
    """Map one declared case onto the shared CaseSpec contract.

    与 cpotrf_batched/st/golden.py 同口径：非法因子族（``nonpositive``）走**正常** API
    路径，LAPACK 返回正的 info（首个非正对角元的 1-based 序号）并写入期望 info 文件，
    expected_status 仍为 0；只有参数非法（lda<n）才声明 expected_status=3。
    """
    n = case["n"]
    padding = case.get("padding", 0)
    kind = case.get("kind", "positive")
    if kind not in INVALID_FACTOR_KINDS and kind != "positive":
        raise ValueError(f"{case['name']}: unsupported kind {kind!r}")
    expected_status = case.get("expected_status", 0)
    if expected_status not in (0, STATUS_INVALID_VALUE):
        raise ValueError(
            f"{case['name']}: unsupported expected_status {expected_status}"
        )
    return CaseSpec(
        index=0,
        n=n,
        nrhs=0,
        batch=1,
        upper=bool(case.get("upper", False)),
        lda=case.get("lda", max(1, n + padding)),
        # fixtures.pack 要求 ldb >= n（空 rhs 也按 (batch, n, ldb) 打包），与 ST make_spec 同式。
        ldb=case.get("ldb", max(1, n + 2 * padding)),
        expected_status=expected_status,
        kind=kind,
        expected_info=case.get("expected_info", 0),
    )
