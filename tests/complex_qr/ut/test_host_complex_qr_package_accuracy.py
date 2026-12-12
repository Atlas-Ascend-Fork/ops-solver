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
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests" / "complex_qr" / "package_accuracy.py"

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


@pytest.mark.parametrize(
    "scope, expected", [("full", False), ("basic", True), (None, True)]
)
def test_derive_info_cases_require_s1_follows_package_scope(tmp_path, scope, expected):
    # 守卫：load_cases 传给验收包 derive_info_cases 的 require_s1 = package_scope != "full"。回退成恒为
    # False 后，非全量包（package_scope 非 full，或未声明）也按"不要求 S1"派生用例，与全量包无差别
    module = load_module()
    package = make_package(tmp_path, [{"case_id": "c0", "m": 4, "n": 4}])
    (package / "gen_data.py").write_text(
        "CALLS = []\n\n\ndef derive_info_cases(original, require_s1=False):\n"
        "    CALLS.append(require_s1)\n    return []\n",
        encoding="utf-8",
    )
    canonical = {"cases": [{"case_id": "c0", "m": 4, "n": 4}]}
    if scope is not None:
        canonical["package_scope"] = scope
    (package / "canonical_cases.json").write_text(
        json.dumps(canonical), encoding="utf-8"
    )

    gen, _, _ = module.load_cases(SimpleNamespace(package=package, case_id=None))

    assert gen.CALLS == [expected], scope


@pytest.mark.parametrize("preflight", ["unknown_case", "missing_library"])
def test_failed_rerun_clears_previous_completion(tmp_path, preflight):
    case = {"case_id": "c0", "m": 4, "n": 4}
    package = make_package(tmp_path, [case])
    output = tmp_path / "dut"
    output.mkdir()
    metadata = tmp_path / "execution-metadata.json"
    metadata.write_text(json.dumps({"completed": True, "total": 1, "failed": []}))
    command = [
        sys.executable,
        str(SOURCE),
        "--package",
        str(package),
        "--out",
        str(output),
        "--device",
        "0",
        "--library",
        str(tmp_path / "missing.so"),
    ]
    if preflight == "unknown_case":
        command.extend(["--case-id", "unknown"])
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode != 0
    assert (
        "requested case_id missing" if preflight == "unknown_case" else "missing.so"
    ) in result.stderr
    assert not metadata.exists() or not json.loads(metadata.read_text())["completed"]


@pytest.mark.parametrize(
    "options", [[], ["--library", "unused", "--device", "invalid"]]
)
def test_argument_error_clears_previous_completion(tmp_path, options):
    metadata = tmp_path / "execution-metadata.json"
    metadata.write_text(json.dumps({"completed": True}))
    result = subprocess.run(
        [
            sys.executable,
            str(SOURCE),
            "--package",
            ".",
            "--device",
            "0",
            "--out",
            str(tmp_path / "dut"),
            *options,
        ],
        capture_output=True,
    )
    assert result.returncode == 2
    assert not metadata.exists()
