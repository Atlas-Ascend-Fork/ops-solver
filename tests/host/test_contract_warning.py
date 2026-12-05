# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：lu_verify_utils.contract_warning 与 resolve_data_dir（issue #640）。"""

import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "utils"))
from lu_verify_utils import contract_warning, resolve_data_dir


def test_contract_warning_within_limit_no_log(caplog):
    with caplog.at_level("WARNING"):
        contract_warning(32, 32, 8192, "docs/zh/sgetrs.md")
    assert len(caplog.records) == 0, "within limit should not warn"


# 入参必须真正越过上限（docs/zh/sgetrs.md 规定 n、nrhs 取值范围为 [1, 8192]），
# 否则告警分支不会进入，用例对 contract_warning 的判定逻辑没有区分力。
@pytest.mark.parametrize(
    "n,nrhs",
    [
        (8193, 2),
        (2, 8193),
        (8193, 8193),
    ],
)
def test_contract_warning_over_limit_warns(caplog, n, nrhs):
    with caplog.at_level(logging.WARNING):
        contract_warning(n, nrhs, 8192, "docs/zh/sgetrs.md")
    warnings = []
    for record in caplog.records:
        if record.levelno == logging.WARNING:
            warnings.append(record)
    assert len(warnings) == 1, "over-limit call must emit exactly one warning"
    message = warnings[0].getMessage()
    assert "n=%d, nrhs=%d" % (n, nrhs) in message
    assert "exceed the interface contract limit 8192" in message
    assert "docs/zh/sgetrs.md" in message


def test_resolve_data_dir_fallback(tmp_path, monkeypatch):
    # cwd 无 test/sgetrs/data → 回退 caller 所在目录
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    caller = str(tmp_path / "test/sgetrs/data/verify_result.py")
    result = resolve_data_dir("test/sgetrs/data", caller)
    assert result.endswith("test/sgetrs/data/")


def test_resolve_data_dir_cwd_layout(tmp_path, monkeypatch):
    # cwd 有 test/sgetrs/data → 用 cwd 布局
    layout = tmp_path / "test/sgetrs/data"
    layout.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    result = resolve_data_dir("test/sgetrs/data", "/anywhere/verify.py")
    assert result.endswith("test/sgetrs/data/")
