# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host tests for the declared smoke framework (tests/common/solver_smoke).

覆盖三层：声明契约校验（cases.load 的负例：requires_arch / accuracy 策略）、比对
判据（relative/absolute/residual/lu_residual/pivot/inverse_residual/qr_residual 七策略的正/负
样本）、以及端到端 runner（桩二进制 + ``--simulate`` 走完整 生成→执行→比对 链路，
数据落 ``assets/data``），外加对仓库内 21 个真实声明套件的一致性检查（与 CMake
``SOLVER_TEST_ARCH`` 门控对齐）。
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK = ROOT / "tests/common/solver_smoke"
for _path in (str(FRAMEWORK), str(ROOT / "tests"), str(ROOT / "tests/utils")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from solver_smoke import cases as case_decl  # noqa: E402
from solver_smoke import compare, runner  # noqa: E402

DECLARED_OPS = (
    "spotrf",
    "cpotrf",
    "cpotrs",
    "cpotri",
    "cpotrf_batched",
    "cpotrs_batched",
    "cpotrf_950",
    "sgetrs",
    "cgetrs",
    "cgetrf",
    "cgetri",
    "cgetri_batched",
    "cmatinv_batched",
    "sgetri",
    "sgetri_batched",
    "smatinv_batched",
    "cgeqrf",
    "cungqr",
    "cunmqr",
    "ccgels",
    "ccgesv",
    "sgeqrf",
    "sorgqr",
    "sormqr",
    "cheevj",
)


def _case_io(n):
    """A single declared input/output pair parameterised by n.

    双用例套件按用例展开两个 size，cli_document 复用同一份声明（避免两处逐行副本）。
    """
    return {
        "inputs": {"A": {"file": "A_gm.bin", "dtype": "float32", "shape": ["n", "n"]}},
        "outputs": {
            "A": {
                "file": "A_gm.bin",
                "dtype": "float32",
                "shape": ["n", "n"],
                "golden": "A_std.bin",
                "accuracy": {"strategy": "relative", "rtol": 0.1},
            }
        },
    }


def cli_document(**overrides):
    """One minimal valid CLI suite document; tests override individual parts."""
    document = {
        "profile": "cli",
        "cases": [{"name": "tiny", "n": 4, **_case_io(4)}],
    }
    document.update(overrides)
    return document


def lu_document(**overrides):
    """One minimal valid LU-decomposition suite document (lu_residual + pivot)."""
    document = {
        "profile": "cli",
        "cases": [
            {
                "name": "lu",
                "m": 3,
                "n": 3,
                "inputs": {
                    "A": {
                        "file": "A_gm.bin",
                        "dtype": "complex64",
                        "shape": ["m", "n"],
                    }
                },
                "outputs": {
                    "LU": {
                        "file": "A_gm.bin",
                        "dtype": "complex64",
                        "shape": ["m", "n"],
                        "input": "A",
                        "pivots": "W",
                        "accuracy": {
                            "strategy": "lu_residual",
                            "rtol": 1e-3,
                            "mismatch_rate": 1e-4,
                        },
                    },
                    "W": {
                        "file": "W_gm.bin",
                        "dtype": "int32",
                        "shape": [1, "m"],
                        "input": "A",
                        "accuracy": {"strategy": "pivot"},
                    },
                },
            }
        ],
    }
    document.update(overrides)
    return document


def write_suite(directory, document, golden_source):
    """Materialise one declared operator: st/{cases.json,golden.py} + assets/data."""
    (directory / "st").mkdir(parents=True, exist_ok=True)
    (directory / "st" / "cases.json").write_text(json.dumps(document), encoding="utf-8")
    (directory / "st" / "golden.py").write_text(golden_source, encoding="utf-8")
    return directory


GOLDEN_STUB = """
import numpy as np


def gen_inputs(case, rng):
    return {"A": np.eye(case["n"], dtype=np.float32) * 2.0}


def golden(case, inputs):
    # A deliberately different reference so an "echo the input" stub cannot pass.
    return {"A_std.bin": np.eye(case["n"], dtype=np.float32) * 3.0}
"""


@pytest.mark.parametrize(
    "key", ["rtol", "atol", "residual_limit", "eigen_rtol", "ortho_tol"]
)
def test_load_rejects_overflowing_threshold(tmp_path, key):
    document = cli_document()
    document["cases"][0]["outputs"]["A"]["accuracy"][key] = "threshold"
    op_dir = write_suite(tmp_path, document, GOLDEN_STUB)
    path = op_dir / "st/cases.json"
    path.write_text(path.read_text().replace('"threshold"', "1e309"))
    with pytest.raises(ValueError, match=key):
        case_decl.load(op_dir)


@pytest.mark.parametrize(
    "key", ["rtol", "atol", "residual_limit", "eigen_rtol", "ortho_tol"]
)
def test_load_rejects_unrepresentable_integer_threshold(tmp_path, key):
    document = cli_document()
    document["cases"][0]["outputs"]["A"]["accuracy"][key] = 10**400
    op_dir = write_suite(tmp_path, document, GOLDEN_STUB)
    with pytest.raises(ValueError, match=key):
        case_decl.load(op_dir)


@pytest.mark.parametrize("layer", ["suite", "case", "operand"])
def test_load_rejects_unknown_accuracy_keys(tmp_path, layer):
    document = cli_document()
    accuracy = {"strategy": "relative", "rttol": 1e-6}
    if layer == "suite":
        document["accuracy"] = accuracy
    elif layer == "case":
        document["cases"][0]["accuracy"] = accuracy
    else:
        document["cases"][0]["outputs"]["A"]["accuracy"] = accuracy
    op_dir = write_suite(tmp_path, document, GOLDEN_STUB)
    with pytest.raises(ValueError, match=r"unknown accuracy key.*rttol"):
        case_decl.load(op_dir)


@pytest.mark.parametrize("value", [False, 0, "", None, []])
@pytest.mark.parametrize("layer", ["case", "operand"])
def test_malformed_accuracy_layer(tmp_path, layer, value):
    document = cli_document(accuracy={"strategy": "relative"})
    case = document["cases"][0]
    target = case if layer == "case" else case["outputs"]["A"]
    target["accuracy"] = value
    with pytest.raises(ValueError, match="accuracy must be an object"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_resolve_accuracy_rejects_unknown_keys_directly():
    with pytest.raises(ValueError, match=r"unknown accuracy key.*rttol"):
        case_decl.resolve_accuracy(
            {}, {"strategy": "relative", "rttol": 1e-6}, {}, "float32", "x"
        )


def test_duplicate_parameters_ignore_explicit_default_smoke(tmp_path):
    document = cli_document()
    cases = document["cases"]
    cases.append(dict(cases[0], name="copy", smoke=True))
    with pytest.raises(ValueError, match="identical parameters"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
    cases[-1]["smoke"] = False
    case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("field", ["profile", "name", "rtol"])
def test_load_rejects_duplicate_fields(tmp_path, field):
    document = cli_document(accuracy={"strategy": "allclose", "rtol": 0.01})
    write_suite(tmp_path, document, GOLDEN_STUB)
    path = tmp_path / "st" / "cases.json"
    marker = f'"{field}":'
    raw = path.read_text(encoding="utf-8")
    assert marker in raw
    path.write_text(
        raw.replace(marker, f"{marker} null, {marker}", 1), encoding="utf-8"
    )
    with pytest.raises(
        ValueError, match=rf"cases.json: duplicate JSON field '{field}'"
    ):
        case_decl.load(tmp_path)


@pytest.mark.parametrize(
    "seed", [None, -1, "42", 2.5, True, [1, -1], [], [1, "2"], [True]]
)
def test_invalid_cli_random_seed(tmp_path, seed):
    document = cli_document()
    document["cases"][0]["seed"] = seed
    with pytest.raises(ValueError, match="tiny.*seed"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("seed", [0, 42, [42, 7]])
def test_valid_cli_random_seed(tmp_path, seed):
    document = cli_document()
    document["cases"][0]["seed"] = seed
    suite = case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
    assert suite.cases[0]["seed"] == seed


def test_load_accepts_minimal_cli_suite(tmp_path):
    suite = case_decl.load(write_suite(tmp_path, cli_document(), GOLDEN_STUB))
    assert suite.profile == "cli"
    assert suite.binary == "{op}_test"
    assert suite.argv == ("{device}",)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(profile="unknown"), "profile must be one of"),
        (lambda d: d.update(cases=[]), "non-empty list"),
        (
            lambda d: d["cases"].append(dict(d["cases"][0])),
            "duplicate case name",
        ),
        (
            lambda d: d["cases"].append({**d["cases"][0], "name": "same-params"}),
            "identical parameters",
        ),
        (
            lambda d: d["cases"][0]["inputs"]["A"].update(dtype="complex128"),
            "dtype must be one of",
        ),
        (
            lambda d: d["cases"][0]["inputs"]["A"].update(file="../evil.bin"),
            "plain",
        ),
        (
            lambda d: d["cases"][0]["outputs"]["A"].pop("golden"),
            "needs a golden file",
        ),
        (
            lambda d: d["cases"][0]["outputs"]["A"].update(
                accuracy={"strategy": "residual"}, input="missing"
            ),
            "needs an existing input name",
        ),
        (
            lambda d: d["cases"][0]["outputs"]["A"]["accuracy"].pop("strategy"),
            "accuracy.strategy must be one of",
        ),
        (
            lambda d: d["cases"][0]["outputs"]["A"]["accuracy"].update(
                strategy="relative", rtol=-1
            ),
            "non-negative number",
        ),
        (
            lambda d: d["cases"][0]["outputs"]["A"]["accuracy"].update(
                strategy="relative", mismatch_rate=1.5
            ),
            "mismatch_rate must be within",
        ),
        (
            lambda d: d["cases"][0]["outputs"]["A"].update(
                accuracy={"strategy": "residual"}, input="A"
            ),
            "needs triangle",
        ),
        (
            lambda d: d["cases"][0]["outputs"]["A"]["accuracy"].update(side="X"),
            "accuracy.side",
        ),
        (
            lambda d: d["cases"][0]["outputs"]["A"]["accuracy"].update(trans="Z"),
            "accuracy.trans",
        ),
        (lambda d: d.update(deadline=0), "positive integer"),
        (lambda d: d.update(binary=123), "binary must be a non-empty string"),
        (lambda d: d.update(binary=""), "binary must be a non-empty string"),
        (lambda d: d.update(binary="../{op}_test"), "plain file name"),
        (lambda d: d.update(binary="{unknown}"), "binary template"),
        (lambda d: d.update(requires_arch="arch22"), "must be a list"),
        (lambda d: d.update(requires_arch=["ascend910"]), "must be a list"),
    ],
)
def test_load_rejects_broken_declarations(tmp_path, mutate, message):
    document = cli_document()
    # triangle=None 场景需要显式补回键（residual 策略必须声明 triangle）。
    mutate(document)
    directory = write_suite(tmp_path, document, GOLDEN_STUB)
    with pytest.raises(ValueError, match=message):
        case_decl.load(directory)


@pytest.mark.parametrize("key", ["max_mere", "max_mare"])
@pytest.mark.parametrize("value", [None, True, "0.1", -1, float("inf"), 10**400])
def test_load_rejects_invalid_element_error_bound(tmp_path, key, value):
    document = cli_document()
    document["cases"][0]["outputs"]["A"][key] = value
    directory = write_suite(tmp_path, document, GOLDEN_STUB)
    with pytest.raises(ValueError, match=key):
        case_decl.load(directory)


def test_load_accepts_zero_and_positive_element_error_bounds(tmp_path):
    document = cli_document()
    document["cases"][0]["outputs"]["A"].update(max_mere=0, max_mare=0.01)
    case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_load_accepts_plain_binary_templates(tmp_path):
    for template in ("{op}_test", "custom_test"):
        document = cli_document(binary=template)
        suite = case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
        assert suite.binary == template


@pytest.mark.parametrize("dimension", ["unknown_order", 0, 1.5, False, True])
def test_unresolved_device_output_shape(tmp_path, dimension):
    document = cli_document()
    output = document["cases"][0]["outputs"]["A"]
    output.pop("golden")
    output.update(
        input="A",
        accuracy={"strategy": "inverse_residual"},
        shape=["n", dimension],
    )
    with pytest.raises(ValueError, match="outputs.A.*dimension"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("key", ["aux", "unitary_q"])
def test_unresolved_inline_operand_shape(tmp_path, key):
    path = ROOT / "tests" / "sormqr" / "st" / "cases.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    output = document["cases"][0]["outputs"]["op1"]
    output[key]["shape"][-1] = "unknown_order"
    message = rf"outputs\.op1\.{key}: dimension .*unknown_order"
    with pytest.raises(ValueError, match=message):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("key", ["aux", "unitary_q"])
def test_unresolved_optional_inline_shape(tmp_path, key):
    document = cli_document()
    output = document["cases"][0]["outputs"]["A"]
    output[key] = dict(file="Q.bin", dtype="float32", shape=["n", "unknown_order"])
    with pytest.raises(
        ValueError, match=rf"outputs\.A\.{key}: dimension .*unknown_order"
    ):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def _eigen_document(jobz, with_aux):
    output = {
        "file": "W_gm.bin",
        "dtype": "float32",
        "shape": ["n"],
        "input": "A",
        "golden": "W_golden.bin",
        "triangle": "lower",
    }
    if with_aux:
        output["aux"] = {"file": "V_gm.bin", "dtype": "complex64", "shape": ["n", "n"]}
    return {
        "profile": "cli",
        "accuracy": {"strategy": "eigen_residual"},
        "cases": [
            {
                "name": "eig",
                "n": 4,
                "jobz": jobz,
                "uplo": "L",
                "inputs": {
                    "A": {
                        "file": "A_gm.bin",
                        "dtype": "complex64",
                        "shape": ["n", "n"],
                    }
                },
                "outputs": {"W": output},
            }
        ],
    }


def test_eigen_jobz_v_requires_aux(tmp_path):
    for jobz in ("V", "v"):
        with pytest.raises(ValueError, match="jobz='V'.*aux"):
            case_decl.load(
                write_suite(tmp_path, _eigen_document(jobz, False), GOLDEN_STUB)
            )
    case_decl.load(write_suite(tmp_path, _eigen_document("N", False), GOLDEN_STUB))
    case_decl.load(write_suite(tmp_path, _eigen_document("V", True), GOLDEN_STUB))
    with pytest.raises(ValueError, match="jobz must be"):
        case_decl.load(write_suite(tmp_path, _eigen_document("X", True), GOLDEN_STUB))


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_storage_overflow_keeps_existing_file(tmp_path, dtype):
    path = tmp_path / "data.bin"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="overflow"):
        runner.generator.write_matrix(path, np.array([1e100]), dtype)
    assert path.read_bytes() == b"previous"
    runner.generator.write_matrix(path, np.array([1.25]), dtype)
    assert np.fromfile(path, dtype=dtype).item() == 1.25


def test_shared_golden_requires_matching_storage_dtype(tmp_path):
    document = cli_document()
    outputs = document["cases"][0]["outputs"]
    outputs["B"] = dict(outputs["A"], file="B_gm.bin")
    case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))

    outputs["B"]["dtype"] = "float64"
    with pytest.raises(ValueError, match="A_std.bin.*float32.*float64"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("field", ["aux", "unitary_q"])
@pytest.mark.parametrize("value", ["Q.bin", {"file": "Q.bin"}])
def test_optional_inline_outputs_are_validated(tmp_path, field, value):
    document = cli_document()
    document["cases"][0]["outputs"]["A"][field] = value
    with pytest.raises(ValueError, match=field):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_load_rejects_duplicate_operand_files(tmp_path):
    # 同组重名：生成器对 inputs 后写覆盖前写；判据对 outputs 把同一次设备写入
    # 当两个操作数各自的输出。两者都应在加载期被拒绝。
    document = cli_document()
    document["cases"][0]["outputs"]["B"] = dict(document["cases"][0]["outputs"]["A"])
    directory = write_suite(tmp_path, document, GOLDEN_STUB)
    with pytest.raises(ValueError, match="share the file"):
        case_decl.load(directory)
    document = cli_document()
    document["cases"][0]["inputs"]["B"] = dict(document["cases"][0]["inputs"]["A"])
    directory = write_suite(tmp_path, document, GOLDEN_STUB)
    with pytest.raises(ValueError, match="share the file"):
        case_decl.load(directory)


REFERENCE_CASES = {
    "input": ("cgetrf", "LU"),
    "pivots": ("cgetrf", "LU"),
    "rhs": ("ccgels", "X"),
    "factors": ("sormqr", "op1"),
}


def test_operand_reference_coverage():
    assert REFERENCE_CASES.keys() == case_decl.OPERAND_REFERENCES.keys()


@pytest.mark.parametrize("key", REFERENCE_CASES)
@pytest.mark.parametrize("invalid", [[], "", "missing"])
def test_invalid_operand_reference(tmp_path, key, invalid):
    op, operand = REFERENCE_CASES[key]
    path = ROOT / "tests" / op / "st" / "cases.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    output = document["cases"][0]["outputs"][operand]
    assert key in output
    output[key] = invalid
    message = rf"outputs\.{operand}\.{key} must be an operand name"
    with pytest.raises(ValueError, match=message):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize(("key", "name"), [("input", "W"), ("pivots", "A")])
def test_lu_reference_in_wrong_group(tmp_path, key, name):
    document = lu_document()
    document["cases"][0]["outputs"]["LU"][key] = name
    with pytest.raises(
        ValueError, match=rf"outputs\.LU\.{key} must be an operand name"
    ):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("key", ["side", "trans"])
def test_cli_rejects_explicit_null_direction(tmp_path, key):
    document = cli_document()
    document["cases"][0][key] = None
    with pytest.raises(ValueError, match=key):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_ormqr_reference_needs_a_separate_output(tmp_path):
    document = cli_document()
    case = document["cases"][0]
    case.update(side="L", trans="N")
    matrix = {"dtype": "float32", "shape": ["n", "n"]}
    case["inputs"]["C"] = {**matrix, "file": "C.bin"}
    result = {
        **matrix,
        "file": "result.bin",
        "input": "C",
        "factors": "A",
        "aux": {"file": "tau.bin", "dtype": "float32", "shape": ["n"]},
        "unitary_q": {**matrix, "file": "Q.bin"},
        "accuracy": {"strategy": "ormqr_backward_residual"},
    }
    case["outputs"] = {"result": result}
    case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
    result["aux"]["file"] = result["file"]
    with pytest.raises(ValueError, match="aux"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
    result["aux"]["file"] = "tau.bin"
    result["unitary_q"]["file"] = result["file"]
    with pytest.raises(ValueError, match="unitary_q"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_load_accepts_lu_strategy_declaration(tmp_path):
    """lu_residual（带 pivots 引用）与 pivot 策略是合法声明。"""
    suite = case_decl.load(write_suite(tmp_path, lu_document(), GOLDEN_STUB))
    assert suite.profile == "cli"
    accuracy = suite.cases[0]["outputs"]["LU"]["accuracy"]
    assert accuracy["strategy"] == "lu_residual"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        # pivots 必须指向已声明的输出操作数
        (
            lambda d: d["cases"][0]["outputs"]["LU"].update(pivots="missing"),
            "needs a 'pivots' output",
        ),
        # pivots 指向非 int32 输出同样非法
        (
            lambda d: d["cases"][0]["outputs"]["W"].update(dtype="float32"),
            "needs a 'pivots' output",
        ),
        # lu_residual 必须声明后向参考的来源输入
        (
            lambda d: d["cases"][0]["outputs"]["LU"].pop("input"),
            "needs an existing input name",
        ),
        # pivot 策略同样需要 input 提供行界
        (
            lambda d: d["cases"][0]["outputs"]["W"].pop("input"),
            "needs an existing input name",
        ),
    ],
)
def test_load_rejects_broken_lu_declarations(tmp_path, mutate, message):
    """LU 声明的引用完整性：cli_document 没有主元输出，负例建在 lu_document 上。"""
    document = lu_document()
    mutate(document)
    with pytest.raises(ValueError, match=message):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_smoke_false_cases_are_excluded_from_selection(tmp_path):
    document = cli_document()
    extra = json.loads(json.dumps(document["cases"][0]))
    extra.update({"name": "nightly", "n": 8, "smoke": False})
    document["cases"].append(extra)
    suite = case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
    assert [case["name"] for case in runner.select_cases(suite)] == ["tiny"]
    # 显式点名仍可运行：smoke: false 只是不进 CI 默认集，不是死配置。
    assert [case["name"] for case in runner.select_cases(suite, only=["nightly"])] == [
        "nightly"
    ]


def test_undeclared_case_selection_fails(tmp_path):
    suite = case_decl.load(write_suite(tmp_path, cli_document(), GOLDEN_STUB))
    with pytest.raises(ValueError, match="undeclared smoke case"):
        runner.select_cases(suite, only=["ghost"])


def test_smoke_timeout_fits_poll_milliseconds(monkeypatch):
    suite = case_decl.Suite(profile="cli", deadline=2147484)
    monkeypatch.delenv("SMOKE_TEST_TIMEOUT_SECONDS", raising=False)
    with pytest.raises(ValueError, match="timeout"):
        runner.deadline_seconds(suite)
    monkeypatch.setenv("SMOKE_TEST_TIMEOUT_SECONDS", "2147484")
    with pytest.raises(ValueError, match="timeout"):
        runner.deadline_seconds(suite)
    with pytest.raises(ValueError, match="timeout"):
        runner.deadline_seconds(suite, 2147484)
    assert runner.deadline_seconds(suite, 2147483) == 2147483


def test_explicit_zero_timeout_does_not_fall_back_to_environment(monkeypatch):
    suite = case_decl.Suite(profile="cli", deadline=17)
    monkeypatch.setenv("SMOKE_TEST_TIMEOUT_SECONDS", "23")
    with pytest.raises(ValueError, match="timeout must be positive"):
        runner.deadline_seconds(suite, 0)
    assert runner.deadline_seconds(suite, 5) == 5
    assert runner.deadline_seconds(suite) == 23
    monkeypatch.delenv("SMOKE_TEST_TIMEOUT_SECONDS")
    assert runner.deadline_seconds(suite) == 17


def test_suites_declared_under_st_directory(tmp_path):
    """cases.json 只认 st/ 子目录：根目录残留旧布局不会被误加载。"""
    write_suite(tmp_path, cli_document(), GOLDEN_STUB)
    (tmp_path / "cases.json").write_text('{"profile": "cli"}', encoding="utf-8")
    assert case_decl.has_declared_cases(tmp_path)
    suite = case_decl.load(tmp_path)
    assert suite.cases[0]["name"] == "tiny"


@pytest.mark.parametrize(
    ("soc", "arch"),
    [
        ("ascend910b3", "arch22"),
        ("Ascend910_9318", "arch22"),
        ("ascend950pr", "arch35"),
        ("ascend310p1", "arch20"),
        ("unknown-soc", ""),
    ],
)
def test_soc_to_arch_mapping(soc, arch):
    assert runner.soc_to_arch(soc) == arch


@pytest.mark.parametrize(
    ("arch", "supported"),
    [("arch22", True), ("ARCH22", True), ("arch35", False), ("", False)],
)
def test_requires_arch_gate(arch, supported):
    suite = case_decl.Suite(profile="cli", cases=[], requires_arch=("arch22",))
    assert suite.supports_arch(arch) is supported


@pytest.mark.parametrize("strategy", ["relative", "absolute", "inverse_residual"])
def test_optional_triangle_must_select_a_known_region(tmp_path, strategy):
    document = cli_document()
    spec = document["cases"][0]["outputs"]["A"]
    spec["accuracy"] = {"strategy": strategy}
    spec["input"] = "A"
    for fields in ({}, {"triangle": "lower"}, {"triangle": "upper"}):
        spec.update(fields)
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
    spec["triangle"] = "lowre"
    with pytest.raises(ValueError, match=r"case 'tiny' outputs\.A: triangle"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("strategy", case_decl.TRIANGLE_STRATEGIES)
def test_required_triangle_must_be_present_and_valid(tmp_path, strategy):
    document = cli_document()
    if strategy == "eigen_residual":
        document["cases"][0]["jobz"] = "N"
    spec = document["cases"][0]["outputs"]["A"]
    spec.update(accuracy={"strategy": strategy}, input="A")
    for fields in ({}, {"triangle": "lowre"}):
        spec.update(fields)
        with pytest.raises(ValueError, match="needs triangle"):
            case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
    for triangle in ("lower", "upper"):
        spec["triangle"] = triangle
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_accuracy_null_threshold_rejected_except_cap():
    for key in ("rtol", "atol", "eps", "mismatch_rate"):
        block = {"strategy": "relative", key: None}
        with pytest.raises(ValueError, match=key):
            case_decl.resolve_accuracy({}, {}, {"accuracy": block}, "float32", "x")
    resolved = case_decl.resolve_accuracy(
        {},
        {},
        {"accuracy": {"strategy": "qr_residual", "dqrt01_cap": None}},
        "complex64",
        "x",
    )
    assert resolved["dqrt01_cap"] is None


def test_resolve_accuracy_fills_dtype_defaults():
    """策略显式声明、阈值缺省按 dtype 默认表：float32 relative 为 2**-13。"""
    resolved = case_decl.resolve_accuracy(
        {}, {}, {"accuracy": {"strategy": "relative"}}, "float32", "x"
    )
    assert resolved["rtol"] == pytest.approx(2.0**-13)
    resolved = case_decl.resolve_accuracy(
        {"strategy": "relative", "rtol": 1e-4}, {}, {}, "complex64", "x"
    )
    assert resolved["rtol"] == 1e-4  # 套件层覆盖 dtype 默认
    resolved = case_decl.resolve_accuracy(
        {"strategy": "relative"}, {}, {"accuracy": {"rtol": 1e-2}}, "float32", "x"
    )
    assert resolved["rtol"] == 1e-2  # 操作数层最优先


def test_case_argv_override_must_be_a_list(tmp_path):
    document = cli_document(argv=["{device}", "{n}"])
    case = document["cases"][0]
    for override, expected in ((None, ["3", "4"]), ([], []), (["{n}"], ["4"])):
        if override is not None:
            case["argv"] = override
        suite = case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
        assert runner.build_argv(suite, suite.cases[0], 3) == expected
    case["argv"] = None
    with pytest.raises(ValueError, match="argv must be a list"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("token", ["{n.rows}", "{n[0]}"])
def test_invalid_scalar_template_reports_case_and_token(token):
    suite = case_decl.Suite(profile="cli", argv=(token,))
    with pytest.raises(ValueError, match="case tiny: argv token") as error:
        runner.build_argv(suite, {"name": "tiny", "n": 4}, 0)
    assert token in str(error.value)


def test_build_argv_reports_character_overflow():
    suite = case_decl.Suite(profile="cli", argv=("{code:c}",))
    with pytest.raises(ValueError, match="case tiny: argv token"):
        runner.build_argv(suite, {"name": "tiny", "code": 0x110000}, 0)
    assert runner.build_argv(suite, {"name": "tiny", "code": 65}, 0) == ["A"]


def test_build_argv_renders_scalars_and_rejects_injection():
    suite = case_decl.Suite(profile="cli", cases=[], argv=("{device}", "{n}", "{uplo}"))
    case = {"name": "x", "n": 16, "uplo": "L"}
    assert runner.build_argv(suite, case, 3) == ["3", "16", "L"]
    hostile = {"name": "x", "n": "16; rm -rf /", "uplo": "L"}
    with pytest.raises(ValueError, match="not a safe scalar"):
        runner.build_argv(suite, hostile, 0)


def test_real_factors_cannot_hide_imaginary_input():
    factors = np.eye(2, dtype=np.float32)
    source = factors.astype(np.complex64)
    source[1, 0] = 0.5j
    source[0, 1] = -0.5j
    assert not compare.cholesky_residual(source, factors, "lower")[0]
    assert not compare.lu_residual(factors, [1, 2], source, 0.0)[0]


def test_factor_checks_reject_broadcast_input():
    # Repeating the single column would produce an exact but unrelated reconstruction.
    column = np.array([[4], [2]], dtype=np.float32)
    lower = np.array([[2, 0], [1, 1]], dtype=np.float32)
    assert not compare.cholesky_residual(column, lower, "lower")[0]
    factors = np.array([[1, 1], [2, 0]], dtype=np.float32)
    assert not compare.lu_residual(
        factors, [1, 2], np.array([[1], [2]], dtype=np.float32), 0.0
    )[0]


def test_eigen_checks_reject_imaginary_spectrum():
    matrix = np.eye(2, dtype=np.complex64)
    real = np.ones(2, dtype=np.complex64)
    invalid = real.copy()
    invalid[0] += 2j
    assert compare.eigen_residual(real, real, matrix, "lower")[0]
    for actual, reference in ((invalid, real), (real, invalid)):
        passed, detail = compare.eigen_residual(actual, reference, matrix, "lower")
        assert not passed
        assert "real" in detail["reason"]


def test_eigen_checks_require_a_complete_spectrum():
    matrix = np.eye(2, dtype=np.complex64)
    for count in (1, 2, 3):
        values = np.ones(count, dtype=np.float32)
        passed, _ = compare.eigen_residual(values, values, matrix, "lower")
        assert passed == (count == 2)


@pytest.mark.parametrize("triangle", ["lower", "upper"])
def test_cholesky_residual_avoids_intermediate_overflow(triangle):
    source = np.eye(2) * 1e308
    factor = np.eye(2) * 1e154
    assert compare.cholesky_residual(source, factor, triangle)[0]
    passed, detail = compare.cholesky_residual(source, factor / 2, triangle)
    assert not passed
    assert detail["normalized_residual"] == pytest.approx(
        0.75 / (2 * np.finfo(float).eps)
    )


@pytest.mark.parametrize("triangle", ["lower", "upper"])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("exponent", [510, 511])
def test_cholesky_residual_avoids_column_sum_overflow(
    triangle, complex_input, exponent
):
    lower = np.array([[1.5, 0.0], [1.5, 1.0]])
    if complex_input:
        lower = lower.astype(np.complex128)
        lower[1, 0] *= 1j
    lower *= 2.0**exponent
    source = lower @ lower.conj().T
    factor = lower if triangle == "lower" else lower.conj().T
    assert np.isfinite(source).all()
    with np.errstate(over="raise", invalid="raise"):
        passed, detail = compare.cholesky_residual(source, factor, triangle)
        assert passed
        assert detail["normalized_residual"] == 0.0
        passed, detail = compare.cholesky_residual(source, factor / 2, triangle)
        assert not passed
        assert detail["normalized_residual"] == pytest.approx(
            0.75 / (2 * np.finfo(float).eps)
        )


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_cholesky_residual_preserves_tiny_norm(dtype):
    source = np.array([[2.0**-1060]], dtype=dtype)
    factor = np.sqrt(source)
    assert compare.cholesky_residual(source, factor, "lower")[0]
    assert not compare.cholesky_residual(source, factor / 2, "lower")[0]


def test_compare_cholesky_residual_accepts_and_rejects():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((12, 12)).astype(np.float32)
    a = np.ascontiguousarray((x @ x.T) / 12 + 2.0 * np.eye(12, dtype=np.float32))
    good = np.linalg.cholesky(a.astype(np.float64)).astype(np.float32)
    passed, detail = compare.cholesky_residual(a, good, "lower")
    assert passed, detail
    broken = good.copy()
    broken[0, 0] = -1.0
    assert not compare.cholesky_residual(a, broken, "lower")[0]
    noise = good.copy()
    noise[np.triu_indices(12, 1)] = 1e6
    passed_noise, _ = compare.cholesky_residual(a, noise, "lower")
    assert passed_noise, "outside the selected triangle must be ignored"
    # issue #1167 边界样例：A=[[1,1],[1,5]] 的下三角因子右下角加 22 个 FP32 ULP，
    # 旧的"半矩阵截断口径"（已随冒烟迁移移除）会越限，完整对称矩阵口径必须通过
    edge_a = np.array([[1.0, 1.0], [1.0, 5.0]], dtype=np.float32)
    edge_l = np.array([[1.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    edge_l[1, 1] += np.float32(22) * np.spacing(np.float32(2.0))
    passed_edge, detail_edge = compare.cholesky_residual(edge_a, edge_l, "lower")
    assert passed_edge, detail_edge


@pytest.mark.parametrize("strategy", ["relative", "absolute"])
def test_int32_min_difference_fails_exact_comparison(strategy):
    accuracy = case_decl.resolve_accuracy(
        {}, {}, {"accuracy": {"strategy": strategy}}, "int32", "A"
    )
    reference = np.array([[1]], dtype=np.int32)
    actual = np.array([[-2147483647]], dtype=np.int32)
    passed, detail = compare.compare_operand({}, actual, reference, accuracy=accuracy)
    assert not passed
    assert detail["mismatch_rate"] == 1.0
    assert detail["mere"] == 2147483648
    minimum = np.array([[-2147483648]], dtype=np.int32)
    assert compare.compare_operand({}, minimum, minimum, accuracy=accuracy)[0]


@pytest.mark.parametrize("strategy", ["relative", "absolute"])
def test_float32_difference_above_threshold_is_not_rounded_down(strategy):
    accuracy = case_decl.resolve_accuracy(
        {}, {}, {"accuracy": {"strategy": strategy}}, "float32", "A"
    )
    actual = np.array([[1.0, -(2.0**-13)]], dtype=np.float32)
    reference = np.array([[1.0, 0.0]], dtype=np.float32)
    assert compare.compare_operand({}, actual, reference, accuracy=accuracy)[0]
    reference[0, 1] = 2.0**-38
    passed, detail = compare.compare_operand({}, actual, reference, accuracy=accuracy)
    assert not passed
    assert detail["mismatch_rate"] == 0.5
    assert detail["mare"] == 2.0**-13 + 2.0**-38


@pytest.mark.parametrize("strategy", ["relative", "absolute"])
def test_vector_comparison_does_not_require_a_diagonal(strategy):
    accuracy = case_decl.resolve_accuracy(
        {"strategy": strategy}, {}, {}, "float32", "W"
    )
    values = np.array([-2, 0, 3], dtype=np.float32)
    assert compare.compare_operand({}, values, values, accuracy=accuracy)[0]
    assert not compare.compare_operand({}, values + 1, values, accuracy=accuracy)[0]


@pytest.mark.parametrize("strategy", ["relative", "absolute"])
@pytest.mark.parametrize("triangle", ["lower", "upper"])
def test_batched_diagonal_uses_matrix_axes(strategy, triangle):
    accuracy = case_decl.resolve_accuracy(
        {"strategy": strategy}, {}, {}, "complex64", "A"
    )
    operand = {"triangle": triangle}
    factors = np.stack([np.eye(3, dtype=np.complex64)] * 2)
    assert compare.compare_operand(operand, factors, factors, accuracy=accuracy)[0]

    # Keep the difference zero so only the diagonal gate can reject the last batch.
    factors[1, 2, 2] = -1
    passed, detail = compare.compare_operand(
        operand, factors, factors, accuracy=accuracy
    )
    assert detail["mismatch_rate"] == 0.0
    assert not passed


def test_relative_complex64_magnitude_stays_finite():
    reference = np.array([[3e38 + 3e38j]], dtype=np.complex64)
    accuracy = case_decl.resolve_accuracy(
        {"strategy": "relative"}, {}, {}, "complex64", "A"
    )
    with np.errstate(over="raise", invalid="raise"):
        passed, detail = compare.compare_operand(
            {"name": "A"}, np.zeros_like(reference), reference, accuracy=accuracy
        )
        assert not passed
        assert np.isfinite(detail["reference_scale"])
        assert detail["mare"] == pytest.approx(1.0)
        assert compare.compare_operand(
            {"name": "A"}, reference.copy(), reference, accuracy=accuracy
        )[0]


@pytest.mark.parametrize("bound", ["max_mere", "max_mare"])
def test_double_error_bound_keeps_small_reference_scale(bound):
    reference = np.array([1e-100], dtype=np.float64)
    actual = np.zeros_like(reference)
    passed, detail = compare.compare_operand(
        {bound: 0.5}, actual, reference, accuracy={"strategy": "absolute", "atol": 1e-8}
    )
    assert not passed
    assert detail[bound[4:]] == pytest.approx(1.0)


@pytest.mark.parametrize("strategy", ["relative", "absolute"])
def test_large_batch_member_cannot_mask_imaginary_diagonal(strategy):
    factors = np.stack([np.eye(2, dtype=np.complex64)] * 2)
    factors[0] *= 1e6
    factors[1, 0, 0] += 0.5j
    accuracy = case_decl.resolve_accuracy(
        {"strategy": strategy}, {}, {}, "complex64", "A"
    )
    for data in (factors[1], factors):
        passed, detail = compare.compare_operand(
            {"triangle": "lower"}, data, data, accuracy=accuracy
        )
        assert not passed
        assert not detail["diagonal_positive_real"]


def test_relative_compare_overflow_keeps_threshold_boundary():
    reference = np.array([np.finfo(np.float64).max])
    with np.errstate(over="ignore"):
        assert not compare.relative_compare(-reference, reference, None, 1.5)[0]
        assert compare.relative_compare(-reference, reference, None, 2.0)[0]


def test_compare_relative_flags_perturbed_factor():
    reference = np.diag(np.arange(1, 6, dtype=np.float32))
    assert compare.relative_compare(reference.copy(), reference, "lower", 1e-4)[0]
    damaged = reference.copy()
    damaged[2, 2] *= 2.0
    passed, detail = compare.relative_compare(damaged, reference, "lower", 1e-4)
    assert not passed and detail["mismatch_rate"] > 0


def test_inverse_product_preserves_complex_output_for_real_input():
    source = np.eye(2, dtype=np.float32)
    inverse = source.astype(np.complex64)
    assert compare.inverse_residual(inverse, source, 0.0, 0.0)[0]
    inverse[0, 1] = 1j
    assert not compare.inverse_residual(inverse, source, 0.0, 0.0)[0]


def test_inverse_residual_budget_is_per_matrix_not_batch_average():
    """issue #1245：整批平均错误占比会把大批次中单个完全错误的矩阵稀释成假通过，预算按单个矩阵独立判定并指出批次索引。"""
    n, batch = 32, 512
    original = np.stack([np.eye(n, dtype=np.complex64)] * batch)
    actual = np.stack([np.eye(n, dtype=np.complex64)] * batch)
    actual[0] *= (
        2  # 第 0 个矩阵整块错误：旧整批平均口径 32/524288≈6.1e-5 < 1e-4 会被掩盖
    )
    passed, detail = compare.inverse_residual(
        actual, original, 5e-3, 5e-3, mismatch_rate=1e-4
    )
    assert not passed
    assert detail["mismatch_batch"] == 0
    assert detail["mismatched_elements"] == n
    assert detail["mismatch_rate"] == pytest.approx(n / (n * n))
    assert compare.inverse_residual(
        np.stack([np.eye(n, dtype=np.complex64)] * batch),
        original,
        5e-3,
        5e-3,
        mismatch_rate=1e-4,
    )[0]
    # 预算按矩阵生效：32x32 矩阵中单个超差元素已超出 1e-4 预算，失败指出批次
    single = np.stack([np.eye(n, dtype=np.complex64)] * 4)
    single[2, 5, 5] = 3
    passed, detail = compare.inverse_residual(
        single,
        np.stack([np.eye(n, dtype=np.complex64)] * 4),
        5e-3,
        5e-3,
        mismatch_rate=1e-4,
    )
    assert not passed
    assert detail["mismatch_batch"] == 2
    assert detail["mismatched_elements"] == 1
    assert compare.inverse_residual(
        single,
        np.stack([np.eye(n, dtype=np.complex64)] * 4),
        5e-3,
        5e-3,
        mismatch_rate=1e-3,
    )[0]


def test_compare_relative_scale_is_reference_based():
    """量级整体错误的设备因子不能靠自身抬高阈值（AI review PR !1125 回归防护）。"""
    reference = np.diag(np.arange(1, 6, dtype=np.float32))
    passed, detail = compare.relative_compare(reference * 1e6, reference, "lower", 1e-4)
    assert not passed, "uniformly inflated factor must fail against reference scale"
    assert detail["reference_scale"] == pytest.approx(float(reference[4, 4]))
    zero = np.zeros((4, 4), dtype=np.float32)
    assert not compare.relative_compare(zero.copy(), zero, "lower", 1e-4)[0]


@pytest.mark.parametrize("errors", [0, 1, 2])
def test_qr_mismatch_budget_counts_exact_boundary(errors):
    original = np.eye(10, dtype=np.complex64)
    factors = original.copy()
    stop = 1 + errors
    factors[0, 1:stop] = 2e-6
    tau = np.zeros(10, dtype=np.complex64)
    passed, detail = compare.qr_residual(
        factors, tau, original, {"rtol": 0.0, "atol": 1e-7, "mismatch_rate": 0.01}
    )
    assert detail["dqrt01_passed"] and detail["orthogonality_passed"]
    if errors:
        assert not detail["norm_gate_passed"]
    assert passed == (errors <= 1), detail
    assert detail["mismatch_rate"] == errors / 100


@pytest.mark.parametrize("error, expected", [(1e-202, True), (1e-200, False)])
def test_qr_norm_gate_preserves_tiny_complex128_error(error, expected):
    original = np.eye(2, dtype=np.complex128)
    factors = original.copy()
    factors[0, 1] = error
    tau = np.zeros(2, dtype=np.complex128)
    passed, detail = compare.qr_residual(
        factors, tau, original, {"rtol": 0.0, "atol": 1e-202}
    )
    assert detail["dqrt01_passed"] and detail["orthogonality_passed"]
    assert detail["norm_gate_passed"] == expected
    assert passed == expected


def test_compare_relative_mismatch_rate_budget():
    reference = np.ones((10, 10), dtype=np.float32)
    np.fill_diagonal(reference, 2.0)
    damaged = reference.copy()
    damaged[0, 0] = 2.0 + 1e-2
    strict = compare.relative_compare(damaged, reference, "lower", 1e-4, 0.0)
    assert not strict[0]
    lenient = compare.relative_compare(damaged, reference, "lower", 1e-4, 0.02)
    assert lenient[0], "one bad element among 55 triangle entries is within 2%"


@pytest.mark.parametrize(
    ("triangle", "outside"), [("lower", (0, 1)), ("upper", (1, 0))]
)
def test_nonfinite_values_outside_compared_triangle(triangle, outside):
    reference = np.eye(2, dtype=np.float32)
    factor = reference.copy()
    factor[outside] = np.nan
    assert compare.cholesky_residual(reference, factor, triangle)[0]
    assert compare.cholesky_residual(factor, reference, triangle)[0]
    assert compare.absolute_compare(factor, reference, triangle, 0.0)[0]
    assert compare.absolute_compare(reference, factor, triangle, 0.0)[0]

    factor[0, 0] = np.nan
    assert not compare.cholesky_residual(reference, factor, triangle)[0]
    assert not compare.absolute_compare(factor, reference, triangle, 0.0)[0]


def test_compare_absolute_requires_finite():
    reference = np.eye(3, dtype=np.float32)
    nan_output = reference.copy()
    nan_output[1, 1] = np.nan
    accuracy = {"strategy": "absolute", "atol": 1e-6}
    assert not compare.compare_operand(
        {"name": "A"}, nan_output, reference, accuracy=accuracy
    )[0]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_failed_case_emits_standard_json(bad):
    record = {"passed": False, "comparisons": [{"error": bad, "limit": 16.0}]}
    encoded = compare.as_json(record)
    decoded = json.loads(encoded, parse_constant=pytest.fail)
    assert decoded == {"passed": False, "comparisons": [{"error": None, "limit": 16.0}]}


def test_compare_lu_residual_accepts_and_rejects():
    """LU 后向门：P·A 与重建 L@U 一致才通过；不重排、脏因子或非法主元判败。"""
    rng = np.random.default_rng(11)
    lower = np.tril(rng.standard_normal((6, 6)).astype(np.complex64), -1)
    lower[np.arange(6), np.arange(6)] = 1.0
    upper = np.triu(rng.standard_normal((6, 6)).astype(np.complex64))
    # one-based LAPACK 主元，逐位置满足 [i+1, rows]
    pivots = np.array([3, 3, 5, 4, 6, 6], dtype=np.int32)
    # 打包布局与设备输出一致：严格下三角是 L 的乘子，上三角（含对角）是 U
    packed = np.tril(lower, -1) + np.triu(upper)
    product = lower @ upper
    # 按主元交换序列复原 A：交换后 A[permutation] 即 L@U
    permutation = np.arange(6)
    for index, pivot in enumerate(pivots):
        permutation[[index, pivot - 1]] = permutation[[pivot - 1, index]]
    original = np.empty_like(product)
    original[permutation] = product
    passed, detail = compare.lu_residual(packed, pivots, original, 1e-3, 1e-4)
    assert passed, detail
    # 未经主元重排的 A 对不上重建乘积
    assert not compare.lu_residual(packed, pivots, product, 1e-3, 1e-4)[0]
    broken = packed.copy()
    broken[0, 0] += 1.0
    assert not compare.lu_residual(broken, pivots, original, 1e-3, 1e-4)[0]
    # 非法主元是判定失败而非异常（旧 verify 抛 ValueError 转框架判负）
    rejected, detail = compare.lu_residual(
        packed, np.array([3, 3, 0, 4, 6, 6], dtype=np.int32), original, 1e-3
    )
    assert not rejected
    assert detail["pivots_valid"] is False
    assert "invalid pivot at index 2" in detail["reason"]


@pytest.mark.parametrize("shape", [(3, 2), (2, 3), (2, 2)])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_pivot_count_matches_lu_order(shape, count):
    matrix = np.eye(*shape, dtype=np.complex64)
    pivots = np.arange(1, count + 1, dtype=np.int32).reshape(1, -1)
    for passed, detail in (
        compare.pivot_range(pivots, matrix),
        compare.lu_residual(matrix, pivots, matrix, 1e-3),
    ):
        assert passed == (count == min(shape)), detail
        assert detail["pivots_valid"] == passed
        if not passed:
            assert "pivot count" in detail["reason"]


@pytest.mark.parametrize("bad", [1.5, np.nan, np.inf, 1 + 1j])
def test_pivot_indices_require_integer_storage(bad):
    pivots = np.array([bad, 2])
    matrix = np.eye(2, dtype=np.float32)
    for passed, detail in (
        compare.pivot_range(pivots, matrix),
        compare.lu_residual(matrix, pivots, matrix, 1e-3),
    ):
        assert not passed
        assert not detail["pivots_valid"]


@pytest.mark.parametrize("shape", [(2,), (2, 2, 2)])
def test_pivot_range_requires_a_source_matrix(shape):
    pivots = np.array([1, 2], dtype=np.int32)
    passed, detail = compare.pivot_range(pivots, np.ones(shape, dtype=np.float32))
    assert not passed
    assert not detail["pivots_valid"]


def test_compare_pivot_range_accepts_and_rejects():
    """one-based 主元逐位置必须落在 [i+1, rows]；越界 0/rows+1 均判败。"""
    original = np.ones((4, 4), dtype=np.float32)
    passed, detail = compare.pivot_range(np.arange(1, 5, dtype=np.int32), original)
    assert passed and detail["pivots_valid"]
    assert not compare.pivot_range(np.array([1, 4, 2, 5], dtype=np.int32), original)[0]
    assert not compare.pivot_range(np.array([0, 2, 3, 4], dtype=np.int32), original)[0]
    assert not compare.pivot_range(np.array([], dtype=np.int32), original)[0]


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_lu_product_finite_after_cancellation(dtype):
    f = 3 * 2.0**126
    factors = np.array([[1, 0, f], [0, 1, f], [0.75, 0.75, -f]], dtype=dtype)
    product = compare.lu_product(factors)
    assert product.dtype == factors.dtype
    assert product[2, 2] == f / 2


def test_compare_lu_product_keeps_storage_dtype():
    """最终乘积超出 complex64 范围时仍须判负。"""
    factors = np.zeros((2, 2), dtype=np.complex64)
    factors[1, 0] = 1e30
    factors[0, 1] = 1e30
    product = compare.lu_product(factors)
    assert product.dtype == np.complex64
    assert not np.isfinite(product).all()


def test_compare_operand_without_declared_accuracy_fails():
    reference = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="declared accuracy strategy"):
        compare.compare_operand({"name": "A"}, reference.copy(), reference)


def _bash():
    return shutil.which("bash") or pytest.skip("bash is required")


def _stage_fake_repository(repo, document, stub_body, op="fakeop"):
    """Materialise the framework copy plus one fake declared operator in ``repo``.

    runner 端到端用例与 smoke_suite.sh 路由用例需要同一个最小仓库（框架副本 +
    算子声明 + 桩测试可执行文件），差异只在仓库根与算子名，因此收敛到这一处构造，
    避免实数/复数 QR 路由用例保留两份逐行副本而彼此漂移。
    """
    (repo / "tests/utils").mkdir(parents=True)
    shutil.copytree(FRAMEWORK, repo / "tests/common/solver_smoke")
    shutil.copy2(
        ROOT / "tests/utils/verify_utils.py", repo / "tests/utils/verify_utils.py"
    )
    operator_dir = repo / "tests" / op
    write_suite(operator_dir, document, GOLDEN_STUB)
    (operator_dir / "assets/data").mkdir(parents=True)
    (repo / "tests/common/__init__.py").touch()
    binary = repo / "build/tests" / op
    binary.mkdir(parents=True)
    script = binary / f"{op}_test"
    script.write_text(stub_body, encoding="utf-8")
    script.chmod(0o700)
    return repo


def _fake_repository(tmp_path, document, stub_body):
    """A miniature repo containing the framework plus one fake declared operator."""
    return _stage_fake_repository(tmp_path / "repo", document, stub_body)


DATA = "tests/fakeop/assets/data"


def _copy_operand_stub(op, source):
    data = f"tests/{op}/assets/data"
    filename = "A_std.bin" if source == "golden" else "A_gm.bin"
    return (
        "#!/bin/sh\n"
        f"mkdir -p {data}/output\n"
        f"cp {data}/{source}/{filename} {data}/output/A_gm.bin\n"
    )


STUB_COPY_GOLDEN = _copy_operand_stub("fakeop", "golden")
STUB_COPY_INPUT = _copy_operand_stub("fakeop", "input")


@pytest.mark.parametrize("seed", ["bad", -1, 1.5])
def test_invalid_generator_seed_reports_case(tmp_path, seed):
    document = cli_document()
    document["cases"][0]["seed"] = seed
    repo = _fake_repository(tmp_path, document, STUB_COPY_GOLDEN)
    with pytest.raises(ValueError, match="fakeop/tiny.*seed"):
        runner.run_suite(repo, "fakeop", repo / "build", skip_run=True)


@pytest.mark.parametrize("group", ["inputs", "outputs"])
def test_runner_rejects_wrong_generated_shape(tmp_path, group):
    document = cli_document()
    document["cases"][0][group]["A"]["shape"] = [2, 8]
    repo = _fake_repository(tmp_path, document, STUB_COPY_GOLDEN)
    with pytest.raises(ValueError, match=rf"fakeop/tiny\.{group}\.A: generated shape"):
        runner.run_suite(repo, "fakeop", repo / "build", skip_run=True)
    path = "input/A_gm.bin" if group == "inputs" else "golden/A_std.bin"
    assert not (repo / DATA / path).exists()


def _run_fake_suite(repo, tmp_path, stub_body):
    simulate = tmp_path / "simulate"
    simulate.mkdir(exist_ok=True)
    shutil.copy2(repo / "build/tests/fakeop/fakeop_test", simulate / "fakeop_test")
    return runner.run_suite(
        repo,
        "fakeop",
        repo / "build",
        simulate_dir=simulate,
        soc="ascend910b3",
        device=0,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
@pytest.mark.parametrize("mode", [0o700, 0o600])
def test_simulate_preserves_stub_mode(tmp_path, mode):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    (repo / "build/tests/fakeop/fakeop_test").chmod(mode)
    results = _run_fake_suite(repo, tmp_path, STUB_COPY_GOLDEN)
    assert [record["passed"] for record in results] == [True]
    stub = tmp_path / "simulate/fakeop_test"
    assert stub.stat().st_mode & 0o777 == mode


def test_simulate_without_generated_data(tmp_path):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    assets = repo / "tests/fakeop/assets"
    if assets.exists():
        shutil.rmtree(assets)
    results = _run_fake_suite(repo, tmp_path, STUB_COPY_GOLDEN)
    assert [record["passed"] for record in results] == [True]
    assert not assets.exists()


def test_runner_end_to_end_passes_with_matching_output(tmp_path):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    results = _run_fake_suite(repo, tmp_path, STUB_COPY_GOLDEN)
    assert [record["passed"] for record in results] == [True]
    # Simulated runs must not leave generated data behind in the source tree.
    for folder in ("input", "golden", "output"):
        stale = repo / "tests/fakeop/assets/data" / folder
        assert not stale.exists() or not any(stale.iterdir()), (
            f"{folder} leaked into the tree"
        )


def test_runner_keeps_relative_build_path_across_cwd_change(tmp_path, monkeypatch):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    monkeypatch.chdir(repo / "tests")
    rows = runner.run_suite("..", "fakeop", "../build")
    assert len(rows) == 1 and rows[0]["passed"], rows


def test_runner_end_to_end_fails_on_wrong_output(tmp_path):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_INPUT)
    results = _run_fake_suite(repo, tmp_path, STUB_COPY_INPUT)
    assert results[0]["passed"] is False
    assert "relative" in results[0]["detail"]


def test_runner_keeps_results_when_case_output_is_missing(tmp_path):
    cases = [{"name": f"n{n}", "n": n, **_case_io(n)} for n in (4, 5, 6)]
    document = cli_document(cases=cases, argv=["{n}"])
    stub = STUB_COPY_GOLDEN.replace("mkdir", 'if [ "$1" = 5 ]; then exit 0; fi\nmkdir')
    repo = _fake_repository(tmp_path, document, stub)
    rows = runner.run_suite(repo, "fakeop", repo / "build")
    assert [(row["case"], row["passed"]) for row in rows] == [
        ("n4", True),
        ("n5", False),
        ("n6", True),
    ]
    assert "A_gm.bin" in rows[1]["detail"]


@pytest.mark.parametrize("status", [0, 7])
def test_runner_keeps_exit_status_with_invalid_log_bytes(tmp_path, status):
    code = (
        r"import sys; sys.stdout.buffer.write(b'out\xff'); "
        r"sys.stderr.buffer.write(b'err\xfe'); "
        f"sys.exit({status})"
    )
    passed, detail, _ = runner.run_binary(sys.executable, ["-c", code], tmp_path, 10)
    assert passed == (status == 0)
    assert detail.startswith(f"exit={status} ")
    assert "out" in detail and "err" in detail


def test_runner_reports_missing_binary_as_failure(tmp_path):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    (repo / "build/tests/fakeop/fakeop_test").unlink()
    simulate = tmp_path / "simulate"
    simulate.mkdir()
    with pytest.raises(FileNotFoundError, match="simulated test executable"):
        runner.run_suite(
            repo, "fakeop", repo / "build", simulate_dir=simulate, soc="ascend910b3"
        )


def test_runner_filters_cases_by_arch(tmp_path):
    document = cli_document(requires_arch=["arch22", "arch35"])
    document["cases"].append(
        {"name": "special", "n": 8, "requires_arch": ["arch35"], **_case_io(8)}
    )
    repo = _fake_repository(tmp_path, document, STUB_COPY_GOLDEN)

    args = (repo, "fakeop", repo / "build")
    common = runner.run_suite(*args, arch="arch22", skip_run=True)
    both = runner.run_suite(*args, arch="arch35", skip_run=True)
    assert [row["case"] for row in common] == ["tiny"]
    assert [row["case"] for row in both] == ["tiny", "special"]
    with pytest.raises(runner.SkippedSuite):
        runner.run_suite(*args, arch="arch22", only=["special"], skip_run=True)


@pytest.mark.parametrize("restriction", ["arch35", ["arch20"], ["arch22", "arch20"]])
def test_case_arch_validation(tmp_path, restriction):
    document = cli_document(requires_arch=["arch22", "arch35"])
    document["cases"][0]["requires_arch"] = restriction
    with pytest.raises(ValueError, match="tiny.*requires_arch"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_runner_arch_skip_is_not_a_failure(tmp_path):
    repo = _fake_repository(
        tmp_path, cli_document(requires_arch=["arch35"]), STUB_COPY_GOLDEN
    )
    with pytest.raises(runner.SkippedSuite):
        runner.run_suite(repo, "fakeop", repo / "build", soc="ascend910b3")
    # 同一套件在 arch35（ascend950）下正常运行。
    results = runner.run_suite(
        repo, "fakeop", repo / "build", soc="ascend950pr", device=0, skip_run=True
    )
    assert results and all(record["passed"] for record in results)


def test_runner_stdout_contains_only_jsonl(tmp_path):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    completed = subprocess.run(
        [
            sys.executable,
            str(FRAMEWORK / "runner.py"),
            "--root",
            str(repo),
            "--op",
            "fakeop",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    case, summary = [json.loads(line) for line in completed.stdout.splitlines()]
    assert case["case"] == "tiny" and case["passed"]
    assert summary["summary"] and summary["failed"] == 0
    assert "generated declared case" in completed.stderr


def test_reference_uses_stored_input_dtype(tmp_path):
    source = """
import numpy as np


def gen_inputs(case, rng):
    return {"A": np.full((case["n"], case["n"]), 1.0 + 2.0**-26)}


def golden(case, inputs):
    return {"A_std.bin": inputs["A"] - 1.0}
"""
    repo = tmp_path / "repo"
    write_suite(repo / "tests/fakeop", cli_document(), source)
    runner.run_suite(repo, "fakeop", repo / "build", skip_run=True)
    stored = np.fromfile(repo / DATA / "input/A_gm.bin", dtype=np.float32)
    reference = np.fromfile(repo / DATA / "golden/A_std.bin", dtype=np.float32)
    np.testing.assert_array_equal(reference, stored - 1.0)


def test_runner_accepts_explicit_arch_label(tmp_path):
    repo = _fake_repository(
        tmp_path, cli_document(requires_arch=["arch22"]), STUB_COPY_GOLDEN
    )
    results = runner.run_suite(
        repo, "fakeop", repo / "build", arch="arch22", skip_run=True
    )
    assert results and all(record["passed"] for record in results)


def test_runner_spends_fractional_budget(tmp_path, monkeypatch):
    document = cli_document(
        cases=[
            {"name": "first", "n": 4, **_case_io(4)},
            {"name": "second", "n": 6, **_case_io(6)},
        ]
    )
    repo = _fake_repository(tmp_path, document, STUB_COPY_GOLDEN)
    budgets = []

    def run_case(binary, argv, cwd, timeout):
        budgets.append(timeout)
        data = Path(cwd) / DATA
        shutil.copyfile(data / "golden/A_std.bin", data / "output/A_gm.bin")
        return True, "ok", 0.25

    monkeypatch.setattr(runner, "run_binary", run_case)
    rows = runner.run_suite(repo, "fakeop", repo / "build", timeout=1)
    assert budgets == [1, 0.75]
    assert all(row["passed"] for row in rows)


SLEEP_STUB = "#!/bin/sh\nsleep 1.2\n"


@pytest.mark.parametrize(
    "timeout,slow,passed",
    [(1, True, [False, False]), (8, False, [True, True])],
)
@pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX stub binaries need direct exec"
)
def test_runner_shares_one_deadline_across_ordered_cases(
    tmp_path, timeout, slow, passed
):
    # 一个预算覆盖整套件（master #1253 口径）：两个用例按声明顺序执行并共享
    # 单个 per-operator 预算；慢用例耗尽预算后，后续用例按剩余预算受控，
    # 不再获得完整预算。
    document = cli_document(
        cases=[
            {"name": "lower", "n": 4, **_case_io(4)},
            {"name": "upper", "n": 6, **_case_io(6)},
        ]
    )
    repo = _fake_repository(
        tmp_path, document, SLEEP_STUB if slow else STUB_COPY_GOLDEN
    )
    simulate = tmp_path / "simulate"
    simulate.mkdir(exist_ok=True)
    shutil.copy2(repo / "build/tests/fakeop/fakeop_test", simulate / "fakeop_test")
    results = runner.run_suite(
        repo,
        "fakeop",
        repo / "build",
        simulate_dir=simulate,
        soc="ascend910b3",
        device=0,
        timeout=timeout,
    )
    assert [record["case"] for record in results] == ["lower", "upper"]
    assert [record["passed"] for record in results] == passed
    if slow:
        assert "timeout" in results[0]["detail"], results[0]["detail"]
        assert "deadline 1s exhausted" in results[1]["detail"], results[1]["detail"]


@pytest.mark.parametrize("op", ["sgetrs", "cgetrs"])
def test_getrs_generates_declared_pivot_vector(tmp_path, op):
    """Exercise the shipped declarations and the real LU pivot generator together."""
    directory = ROOT / "tests" / op
    case = case_decl.load(directory).cases[0]
    golden = runner.generator.load_golden(directory)
    runner.generator.generate_cli_case(op, golden, case, tmp_path)
    pivot_file = tmp_path / "input" / case["inputs"]["W"]["file"]
    pivots = np.fromfile(pivot_file, dtype=np.int32)
    assert pivots.size == case["n"]
    # LAPACK records row swaps, so the same pivot can appear in multiple steps.
    first_allowed = np.arange(1, case["n"] + 1)
    assert np.all((first_allowed <= pivots) & (pivots <= case["n"]))


@pytest.mark.parametrize("op", DECLARED_OPS)
def test_real_declared_suites_validate(op):
    """Every shipped cases.json parses under the shared contract and matches its CMake gate."""
    suite = case_decl.load(ROOT / "tests" / op)
    gate = (ROOT / "tests" / op / "CMakeLists.txt").read_text(encoding="utf-8")
    for arch in suite.requires_arch:
        assert f'SOLVER_TEST_ARCH STREQUAL "{arch}"' in gate, (
            f"{op}: CMake gate disagrees with requires_arch"
        )
    assert (ROOT / "tests" / op / "st" / "golden.py").is_file()
    assert not (ROOT / "tests" / op / "data").exists(), (
        f"{op}: legacy data/ directory must be gone for declared suites"
    )
    generator = runner.generator.load_golden(ROOT / "tests" / op)
    selected = runner.select_cases(suite)
    if suite.profile == case_decl.CLI_PROFILE:
        for case in selected:
            arrays = generator.gen_inputs(case, np.random.default_rng(0))
            assert set(arrays) == set(case["inputs"])
            references = generator.golden(case, arrays)
            declared = {
                o["golden"] for o in case["outputs"].values() if o.get("golden")
            }
            assert declared <= set(references), (
                f"{op}/{case['name']}: missing golden references"
            )
    else:
        # Fixture profile: valid declarations map onto packable CaseSpecs (ld >= n);
        # negative guards may deliberately break that (lda < n with expected_status).
        for case in selected:
            spec = generator.case_spec(case)
            if spec.expected_status == 0:
                assert spec.lda >= max(1, spec.n), (
                    f"{op}/{case['name']}: lda below order"
                )
                assert spec.ldb >= max(1, spec.n), (
                    f"{op}/{case['name']}: ldb below order"
                )


@pytest.mark.parametrize("op", DECLARED_OPS)
def test_real_declared_suites_declare_accuracy(op):
    """每个真实套件的输出都必须声明精度策略，且阈值解析合法。"""
    suite = case_decl.load(ROOT / "tests" / op)
    if suite.profile != case_decl.CLI_PROFILE:
        assert suite.accuracy.get("strategy") == "residual"
        return
    if suite.accuracy.get("strategy") == "lu_residual":
        # 分解类套件（cgetrf）：主元判据的输出必须引用 int32 操作数
        for case in case_decl.smoke_cases(suite):
            for name, operand in case["outputs"].items():
                if operand.get("accuracy", {}).get("strategy") == "pivot":
                    assert operand["dtype"] == "int32", f"{op}/{case['name']}.{name}"
                if operand.get("pivots"):
                    assert case["outputs"][operand["pivots"]]["dtype"] == "int32"
    for case in case_decl.smoke_cases(suite):
        for name, operand in case["outputs"].items():
            resolved = case_decl.resolve_accuracy(
                suite.accuracy,
                case.get("accuracy") or {},
                operand,
                operand["dtype"],
                f"{op}/{case['name']}.{name}",
            )
            assert resolved["strategy"] in case_decl.STRATEGIES


def test_fixture_subset_reproduces_declared_inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tests/utils/cholesky"))
    op_dir = tmp_path / "tests/cpotrs"
    shutil.copytree(ROOT / "tests/cpotrs/st", op_dir / "st")
    target = "cpotrs_65_upper_2rhs"

    def generate(names):
        runner.run_suite(
            tmp_path,
            "cpotrs",
            tmp_path / "build",
            only=names,
            arch="arch35",
            skip_run=True,
        )
        inputs = op_dir / "assets/data/input"
        index = names.index(target)
        return [(inputs / f"{index}-{key}.bin").read_bytes() for key in ("A", "B")]

    pair = generate(["cpotrs_33_lower_1rhs", target])
    assert generate([target]) == pair
    assert generate([target, "cpotrs_33_lower_1rhs"]) == pair


def test_smoke_suite_prefers_declared_runner(tmp_path):
    """scripts/ci/smoke_suite.sh routes operators with st/cases.json through the shared runner."""
    scripts = tmp_path / "scripts/ci"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/ci/smoke_suite.sh", scripts / "smoke_suite.sh")
    repo = _stage_fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    (scripts / "run_smoke.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (repo / "build.sh").write_text("#!/bin/bash\ntrue\n", encoding="utf-8")
    env = {
        "SOC_VERSION": "ascend910b3",
        "DEVICE_ID": "0",
        "PYTHON_BIN": sys.executable,
        "SMOKE_TEST_TIMEOUT_SECONDS": "20",
        "PATH": "/usr/bin:/bin",
    }
    completed = subprocess.run(
        [_bash(), "scripts/ci/smoke_suite.sh", "fakeop"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "[PASS] fakeop" in completed.stdout
    assert '"summary": true' in completed.stdout


def _run_declared_smoke(repo, op):
    env = {
        "SOC_VERSION": "ascend950pr",
        "DEVICE_ID": "0",
        "PYTHON_BIN": sys.executable,
        "SMOKE_TEST_TIMEOUT_SECONDS": "20",
        "PATH": "/usr/bin:/bin",
    }
    return subprocess.run(
        [_bash(), "scripts/ci/smoke_suite.sh", op],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_smoke_suite_keeps_sgetri_basic_mode(tmp_path):
    """sgetri 声明用例跑完后，smoke_suite.sh 仍要无参数二次执行 basic 设备自检。

    RunBasicCases（tests/sgetrf/real_lu_test_impl.h）覆盖奇异/极小尺寸/非方阵等
    边界守卫（#307/#953/#954），声明式 cases.json 无法表达二进制内部自检，因此
    路由层为 sgetri 保留一次无参数执行；桩二进制只在 ``$# -eq 0`` 时记录。
    """
    repo = tmp_path / "repo"
    scripts = repo / "scripts/ci"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/ci/smoke_suite.sh", scripts / "smoke_suite.sh")
    (repo / "tests/utils").mkdir(parents=True)
    shutil.copytree(FRAMEWORK, repo / "tests/common/solver_smoke")
    shutil.copy2(
        ROOT / "tests/utils/verify_utils.py", repo / "tests/utils/verify_utils.py"
    )
    (repo / "tests/common/__init__.py").touch()
    write_suite(repo / "tests/sgetri", cli_document(), GOLDEN_STUB)
    stub = (
        "#!/bin/sh\n"
        "mkdir -p tests/sgetri/assets/data/output\n"
        "cp tests/sgetri/assets/data/golden/A_std.bin "
        "tests/sgetri/assets/data/output/A_gm.bin\n"
        'if [ "$#" -eq 0 ]; then printf "basic\\n" >> execution.log; fi\n'
    )
    binary = repo / "build/tests/sgetri"
    binary.mkdir(parents=True)
    (binary / "sgetri_test").write_text(stub, encoding="utf-8")
    (binary / "sgetri_test").chmod(0o700)
    (repo / "build.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (scripts / "run_smoke.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    completed = _run_declared_smoke(repo, "sgetri")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "[PASS] sgetri" in completed.stdout
    assert "[PASS] sgetri (basic functionality and boundaries)" in completed.stdout
    # 恰好一次无参数 basic 执行（声明 argv 带 device 参数，不应记录）。
    assert (repo / "execution.log").read_text().splitlines() == ["basic"]


@pytest.mark.parametrize("op", ["sgeqrf", "sorgqr", "sormqr", "ccgesv"])
def test_smoke_suite_keeps_real_qr_basic_mode(tmp_path, op):
    """实数 QR 和 CCgesv 的声明样例跑完后，仍恰好执行一次本程序自带的设备自检。"""
    stub = _copy_operand_stub(op, "golden") + (
        'if [ "$#" -eq 0 ]; then printf "basic\\n" >> execution.log; fi\n'
    )
    repo = _stage_fake_repository(tmp_path / "repo", cli_document(), stub, op=op)
    scripts = repo / "scripts/ci"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/ci/smoke_suite.sh", scripts / "smoke_suite.sh")
    (repo / "build.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (scripts / "run_smoke.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    completed = _run_declared_smoke(repo, op)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"[PASS] {op}" in completed.stdout
    assert f"[PASS] {op} (basic functionality and boundaries)" in completed.stdout
    assert (repo / "execution.log").read_text().splitlines() == ["basic"]


@pytest.mark.parametrize("op", ["cgeqrf", "cungqr", "cunmqr", "ccgels"])
def test_smoke_suite_keeps_complex_qr_package_runner(tmp_path, op):
    """四件套声明样例跑完后，仍恰好执行一次既有 complex_qr 包运行器。"""
    repo = _stage_fake_repository(
        tmp_path / "repo", cli_document(), _copy_operand_stub(op, "golden"), op=op
    )
    scripts = repo / "scripts/ci"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/ci/smoke_suite.sh", scripts / "smoke_suite.sh")
    (repo / f"tests/{op}/run_tests.sh").write_text(
        "#!/bin/sh\nprintf 'package\\n' >> package.log\n", encoding="utf-8"
    )
    (repo / "build.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (scripts / "run_smoke.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    completed = _run_declared_smoke(repo, op)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"[PASS] {op}" in completed.stdout
    assert f"[PASS] {op} (complex_qr package runner)" in completed.stdout
    # 包运行器恰好执行一次（声明分支的二次执行，不是 run_tests.sh 主分支）。
    assert (repo / "package.log").read_text().splitlines() == ["package"]


def test_cheevj_values_only_rejects_stale_reference(tmp_path):
    suite, golden = runner.load_suite(ROOT / "tests/cheevj")
    case = runner.select_cases(suite, ["cheevj_8_n_l_random_hermitian"])[0]
    runner.generator.generate_cli_case("cheevj", golden, case, tmp_path)
    reference = tmp_path / "golden/W_golden.bin"
    (tmp_path / "output").mkdir()
    shutil.copyfile(reference, tmp_path / "output/W_gm.bin")

    def compare_values():
        return runner.compare_cli_case("cheevj", case, tmp_path, case["outputs"], suite)

    assert compare_values()[0]["passed"]
    other = golden.gen_inputs(dict(case, seed=7), None)
    other["A"].tofile(tmp_path / "input/A_gm.bin")
    with pytest.raises(ValueError, match="eigenvalue reference mismatch"):
        compare_values()


def test_spotrf_preserves_manual_data_on_failure(tmp_path, monkeypatch):
    op_dir = tmp_path / "tests/spotrf"
    shutil.copytree(ROOT / "tests/spotrf/st", op_dir / "st")
    data = op_dir / "assets/data"
    for folder in ("input", "output"):
        (data / folder).mkdir(parents=True)
        (data / folder / "A_gm.bin").write_bytes(b"manual")
    binary = tmp_path / "build/tests/spotrf/spotrf_test"
    binary.parent.mkdir(parents=True)
    binary.touch()
    roots = []

    def fail_run(executable, argv, cwd, timeout):
        roots.append(cwd)
        assert cwd / executable == binary
        assert (cwd / "tests/spotrf/assets/data/input/A_gm.bin").stat().st_size == 1024
        return False, "exit 17", 0.0

    monkeypatch.setattr(runner, "run_binary", fail_run)
    monkeypatch.chdir(tmp_path)
    results = runner.run_suite(
        tmp_path, "spotrf", "build", only=["spotrf_16_lower"], arch="arch22", device=0
    )
    assert not results[0]["passed"]
    for folder in ("input", "output"):
        assert (data / folder / "A_gm.bin").read_bytes() == b"manual"
    assert len(roots) == 1 and not roots[0].exists()


def test_exhausted_deadline_records_all_cases(tmp_path, monkeypatch):
    cases = [{"name": f"n{n}", "n": n, **_case_io(n)} for n in (4, 5, 6)]
    repo = _fake_repository(tmp_path, cli_document(cases=cases), STUB_COPY_GOLDEN)
    generated = []

    def track_generation(op, golden, case, data_dir):
        generated.append(case["name"])

    monkeypatch.setattr(runner.generator, "generate_cli_case", track_generation)
    monkeypatch.setattr(runner, "run_binary", lambda *args: (False, "timeout", 1.0))
    rows = runner.run_suite(repo, "fakeop", repo / "build", timeout=1)
    assert [row["case"] for row in rows] == ["n4", "n5", "n6"]
    assert not any(row["passed"] for row in rows)
    assert all("deadline 1s exhausted" in row["detail"] for row in rows[1:])
    assert generated == ["n4"]


@pytest.mark.parametrize(
    ("error_message", "expected_culprits"),
    [
        ("info: 2", {"case2"}),
        ("invalid-argument operand changed: 2/A", {"case2"}),
        (
            "[Errno 2] No such file or directory: '/tmp/pytest-0/output/3-A.bin'",
            {"case3"},
        ),
        (
            "corrupted binary file /tmp/pytest-0/output/3-A.bin: expected 64 elements, got 32",
            {"case3"},
        ),
        ("expected 64 elements, got 32", {"case0", "case1", "case2", "case3"}),
    ],
)
def test_fixture_failure_attribution_ignores_non_case_numbers(
    tmp_path, monkeypatch, error_message, expected_culprits
):
    selected = [{"name": f"case{i}"} for i in range(4)]
    mapping = {case["name"]: i for i, case in enumerate(selected)}

    class _FakeFixtures:
        @staticmethod
        def normalize_op_name(name):
            return name

        @staticmethod
        def verify(data_dir, op):
            raise RuntimeError(error_message)

    binary = tmp_path / "spotrf_test"
    binary.touch()
    monkeypatch.setattr(runner, "load_fixtures", lambda: _FakeFixtures())
    monkeypatch.setattr(
        runner.generator, "generate_fixture_suite", lambda *args: mapping
    )

    def run_binary(binary, argv, cwd, budget):
        assert argv == ["1"]
        return True, "ok", 0.0

    monkeypatch.setattr(runner, "run_binary", run_binary)
    rows = runner.run_fixture_suite(
        "spotrf",
        object(),
        selected,
        tmp_path,
        binary,
        10,
        False,
        tmp_path,
        device=" 1 ",
    )
    actual_culprits = {
        row["case"]
        for row in rows
        if not row["detail"].startswith("aborted by earlier failure:")
    }
    assert actual_culprits == expected_culprits
    assert all(not row["passed"] for row in rows)


@pytest.mark.parametrize("limit", [0.5, 1.9])
def test_fractional_sampling_limit(tmp_path, limit):
    document = cli_document(accuracy={"max_cols": limit})
    with pytest.raises(ValueError, match="accuracy.max_cols must be a whole number"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("limit", [0, 1, 2.0])
def test_whole_sampling_limit(tmp_path, limit):
    document = cli_document(accuracy={"max_cols": limit})
    case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


def test_failed_staging_removes_partial_copy(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    assets = tmp_path / "assets"
    assets.mkdir()
    monkeypatch.setattr(runner.tempfile, "mkdtemp", lambda **kwargs: str(staging))

    def fail_copy(*args, **kwargs):
        raise OSError("copy failed")

    monkeypatch.setattr(shutil, "copytree", fail_copy)
    with pytest.raises(OSError, match="copy failed"):
        runner.stage_data("fakeop", assets / "data", assets)
    assert not staging.exists()


@pytest.mark.parametrize("device", [-1, 2**31, None])
def test_invalid_device_preserves_output(tmp_path, monkeypatch, device):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    previous = repo / DATA / "output/previous.bin"
    previous.parent.mkdir()
    previous.write_bytes(b"previous")
    monkeypatch.setenv("NPU_DEVICE_ID", "invalid")
    with pytest.raises(ValueError, match="device"):
        runner.run_suite(repo, "fakeop", repo / "build", device=device)
    assert previous.read_bytes() == b"previous"


@pytest.mark.parametrize("device", ["abc", -1, 2**31])
def test_direct_suites_validate_device_before_generation(tmp_path, device):
    args = ("fakeop", None, [], tmp_path, tmp_path / "binary", 10, False, tmp_path)
    with pytest.raises(ValueError, match="device"):
        runner.run_fixture_suite(*args, device=device)
    with pytest.raises(ValueError, match="device"):
        runner.run_cli_suite("fakeop", None, *args[1:], device=device)


def test_simulate_stages_declared_assets_at_assets_root(tmp_path):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    assets = repo / "tests/fakeop/assets"
    cases_dir = assets / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    (cases_dir / "cases.txt").write_text("case\n", encoding="utf-8")
    input_dir = assets / "data/input"
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "seed.bin").write_bytes(b"seed")

    staging = runner.stage_data("fakeop", assets / "data", assets)
    try:
        staged = staging / "tests/fakeop/assets"
        assert (staged / "cases/cases.txt").is_file()
        assert (staged / "data/input/seed.bin").is_file()
        assert not (staged / "data/cases").exists()
        assert not (staged / "data/data").exists()
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def test_eigen_requires_finite_stored_triangle():
    values = np.ones(2)
    matrix = np.eye(2, dtype=np.complex64)
    matrix[0, 1] = np.nan
    assert compare.eigen_residual(values, values, matrix, "lower")[0]
    for bad in (np.inf, np.nan):
        matrix[1, 0] = bad
        passed, detail = compare.eigen_residual(values, values, matrix, "lower")
        assert not passed
        assert not detail["finite"]


def test_shared_golden_requires_equal_element_counts(tmp_path):
    document = cli_document()
    outputs = document["cases"][0]["outputs"]
    outputs["B"] = dict(outputs["A"], file="B_gm.bin", shape=[16])
    case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))

    outputs["B"]["shape"] = ["n"]
    with pytest.raises(ValueError, match="A_std.bin.*16.*4"):
        case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_eigen_residual_is_scale_invariant(scale):
    values = np.array([scale, 2 * scale])
    matrix = np.diag(values)
    basis = np.eye(2)
    assert compare.eigen_residual(values, values, matrix, "lower", basis)[0]
    passed, detail = compare.eigen_residual(
        values, values, matrix, "lower", basis[::-1]
    )
    assert not passed
    assert detail["eigenvector_residual"] == pytest.approx(np.sqrt(2 / 5))


@pytest.mark.parametrize("reverse", [False, True])
def test_generate_shared_golden_for_equal_size_views(tmp_path, reverse):
    document = cli_document()
    case = document["cases"][0]
    outputs = case["outputs"]
    outputs["B"] = dict(outputs["A"], file="B_gm.bin", shape=[16])
    if reverse:
        case["outputs"] = {"B": outputs["B"], "A": outputs["A"]}
    repo = _fake_repository(tmp_path, document, STUB_COPY_GOLDEN)
    runner.run_suite(repo, "fakeop", repo / "build", skip_run=True)
    values = np.fromfile(repo / DATA / "golden/A_std.bin", dtype=np.float32)
    np.testing.assert_array_equal(values, (3 * np.eye(4)).ravel())


@pytest.mark.parametrize("field", ["2.0", "3.0"])
def test_real_storage_rejects_imaginary_data(tmp_path, field):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    source = GOLDEN_STUB.replace("* " + field, "* (1 + 2j)")
    write_suite(repo / "tests/fakeop", cli_document(), source)
    with pytest.raises(ValueError, match="imaginary"):
        runner.run_suite(repo, "fakeop", repo / "build", skip_run=True)


@pytest.mark.parametrize("bad", [1.5, 2**31, np.float32(2**31), -(2**31) - 1, np.nan])
def test_int32_storage_rejects_lossy_values(tmp_path, bad):
    path = tmp_path / "pivots.bin"
    with pytest.raises(ValueError, match="int32"):
        runner.generator.write_matrix(path, np.array([bad]), "int32")
    assert not path.exists()
    limits = np.array([-(2**31), 2**31 - 1], dtype=np.int64)
    runner.generator.write_matrix(path, limits, "int32")
    np.testing.assert_array_equal(np.fromfile(path, dtype=np.int32), limits)


def test_clear_output_reports_cleanup_failure(tmp_path, monkeypatch):
    output = tmp_path / "output"
    output.mkdir()
    (output / "old.bin").write_bytes(b"old")

    def denied(path, ignore_errors=False):
        if not ignore_errors:
            raise PermissionError(path)

    monkeypatch.setattr(shutil, "rmtree", denied)
    with pytest.raises(PermissionError):
        runner.generator.clear_output(tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="symlink permissions")
def test_clear_output_replaces_dangling_link(tmp_path):
    output = tmp_path / "output"
    output.symlink_to(tmp_path / "missing", target_is_directory=True)
    runner.generator.clear_output(tmp_path)
    assert output.is_dir() and not output.is_symlink()
    assert not (tmp_path / "missing").exists()


def test_simulation_ignores_old_output_and_copies_inputs_once(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    data = assets / "data"
    (data / "input").mkdir(parents=True)
    (data / "input" / "value").write_text("1", encoding="utf-8")
    (data / "output").mkdir()
    (data / "output" / "previous").write_text("2", encoding="utf-8")
    (assets / "output").mkdir()
    (assets / "output" / "keep").write_text("3", encoding="utf-8")
    copied = []
    original = shutil.copyfile

    def track(src, dst, **kwargs):
        copied.append(Path(src).name)
        return original(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", track)
    staged = runner.stage_data("fakeop", data, assets)
    try:
        result = staged / "tests/fakeop/assets"
        assert not list((result / "data/output").iterdir())
        assert (result / "output/keep").is_file()
        assert sorted(copied) == ["keep", "value"]
    finally:
        shutil.rmtree(staged)
