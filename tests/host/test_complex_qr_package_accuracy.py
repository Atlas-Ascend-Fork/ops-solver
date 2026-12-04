# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host checks for complex QR package case selection."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "test" / "complex_qr" / "package_accuracy.py"

# 官方验收包的 gen_data.py 不在本仓；桩只需提供 load_cases 实际调用的派生接口
STUB_GEN_DATA = """def derive_info_cases(original, require_s1=False):
    return []
"""


def load_module():
    spec = importlib.util.spec_from_file_location("package_accuracy_under_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_package(tmp_path, cases):
    package = tmp_path / "package"
    package.mkdir()
    (package / "gen_data.py").write_text(STUB_GEN_DATA, encoding="utf-8")
    canonical = json.dumps({"cases": cases})
    (package / "canonical_cases.json").write_text(canonical, encoding="utf-8")
    return package


def test_empty_canonical_cases_is_rejected(tmp_path):
    module = load_module()
    args = SimpleNamespace(package=make_package(tmp_path, []), case_id=None)
    with pytest.raises(AssertionError, match="zero cases"):
        module.load_cases(args)


def test_non_empty_canonical_cases_loads(tmp_path):
    module = load_module()
    case = {"case_id": "c0", "m": 4, "n": 4}
    args = SimpleNamespace(package=make_package(tmp_path, [case]), case_id=None)
    _, by_id, cases = module.load_cases(args)
    assert [c["case_id"] for c in cases] == ["c0"]
    assert by_id["c0"] == case


@pytest.mark.parametrize("derived", [False, True])
def test_duplicate_case_id_is_rejected(tmp_path, derived):
    first = {"case_id": "c0", "m": 4, "n": 4}
    second = {"case_id": "c0", "m": 8, "n": 4}
    package = make_package(tmp_path, [first] if derived else [first, second])
    if derived:
        (package / "gen_data.py").write_text(
            f"def derive_info_cases(original, require_s1=False):\n    return [{second!r}]\n",
            encoding="utf-8",
        )
    with pytest.raises(AssertionError, match="duplicate package case_id: c0"):
        load_module().load_cases(SimpleNamespace(package=package, case_id=["c0"]))
