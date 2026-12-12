# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host tests for the declared smoke framework (tests/common/solver_smoke).

覆盖三层：声明契约校验（cases.load 的负例：requires_arch / accuracy 策略）、比对
判据（relative/absolute/residual 三策略的正/负样本）、以及端到端 runner（桩二进制 +
``--simulate`` 走完整 生成→执行→比对 链路，数据落 ``assets/data``），外加对仓库内
5 个真实声明套件的一致性检查（与 CMake ``SOLVER_TEST_ARCH`` 门控对齐）。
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

DECLARED_OPS = ("spotrf", "cpotrf", "cpotrs", "cpotri", "cpotrf_batched")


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
            lambda d: d["cases"][0]["outputs"]["A"]["accuracy"].update(
                strategy="residual", input="missing"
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
            lambda d: (
                d["cases"][0]["outputs"]["A"]["accuracy"].update(
                    strategy="residual", triangle=None
                )
                or d["cases"][0]["outputs"]["A"].update(input="A")
            ),
            "needs triangle",
        ),
        (lambda d: d.update(deadline=0), "positive integer"),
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


def test_smoke_false_cases_are_excluded_from_selection(tmp_path):
    document = cli_document()
    extra = json.loads(json.dumps(document["cases"][0]))
    extra.update({"name": "nightly", "n": 8, "smoke": False})
    document["cases"].append(extra)
    suite = case_decl.load(write_suite(tmp_path, document, GOLDEN_STUB))
    assert [case["name"] for case in runner.select_cases(suite)] == ["tiny"]


def test_undeclared_case_selection_fails(tmp_path):
    suite = case_decl.load(write_suite(tmp_path, cli_document(), GOLDEN_STUB))
    with pytest.raises(ValueError, match="undeclared smoke case"):
        runner.select_cases(suite, only=["ghost"])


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


def test_resolve_accuracy_fills_dtype_defaults():
    """策略显式声明、阈值缺省按 dtype 默认表：float32 relative 为 2**-13。"""
    resolved = case_decl.resolve_accuracy(
        {}, {}, {"accuracy": {"strategy": "relative"}}, "float32", "x"
    )
    assert resolved["rtol"] == pytest.approx(2.0**-13)
    resolved = case_decl.resolve_accuracy(
        {"strategy": "relative", "rtol": 1e-4}, {"accuracy": {}}, {}, "complex64", "x"
    )
    assert resolved["rtol"] == 1e-4  # 套件层覆盖 dtype 默认
    resolved = case_decl.resolve_accuracy(
        {"strategy": "relative"}, {}, {"accuracy": {"rtol": 1e-2}}, "float32", "x"
    )
    assert resolved["rtol"] == 1e-2  # 操作数层最优先


def test_build_argv_renders_scalars_and_rejects_injection():
    suite = case_decl.Suite(profile="cli", cases=[], argv=("{device}", "{n}", "{uplo}"))
    case = {"name": "x", "n": 16, "uplo": "L"}
    assert runner.build_argv(suite, case, 3) == ["3", "16", "L"]
    hostile = {"name": "x", "n": "16; rm -rf /", "uplo": "L"}
    with pytest.raises(ValueError, match="not a safe scalar"):
        runner.build_argv(suite, hostile, 0)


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


def test_compare_relative_flags_perturbed_factor():
    reference = np.diag(np.arange(1, 6, dtype=np.float32))
    assert compare.relative_compare(reference.copy(), reference, "lower", 1e-4)[0]
    damaged = reference.copy()
    damaged[2, 2] *= 2.0
    passed, detail = compare.relative_compare(damaged, reference, "lower", 1e-4)
    assert not passed and detail["mismatch_rate"] > 0


def test_compare_relative_scale_is_reference_based():
    """量级整体错误的设备因子不能靠自身抬高阈值（AI review PR !1125 回归防护）。"""
    reference = np.diag(np.arange(1, 6, dtype=np.float32))
    passed, detail = compare.relative_compare(reference * 1e6, reference, "lower", 1e-4)
    assert not passed, "uniformly inflated factor must fail against reference scale"
    assert detail["reference_scale"] == pytest.approx(float(reference[4, 4]))
    zero = np.zeros((4, 4), dtype=np.float32)
    assert not compare.relative_compare(zero.copy(), zero, "lower", 1e-4)[0]


def test_compare_relative_mismatch_rate_budget():
    reference = np.ones((10, 10), dtype=np.float32)
    np.fill_diagonal(reference, 2.0)
    damaged = reference.copy()
    damaged[0, 0] = 2.0 + 1e-2
    strict = compare.relative_compare(damaged, reference, "lower", 1e-4, 0.0)
    assert not strict[0]
    lenient = compare.relative_compare(damaged, reference, "lower", 1e-4, 0.02)
    assert lenient[0], "one bad element among 55 triangle entries is within 2%"


def test_compare_absolute_requires_finite():
    reference = np.eye(3, dtype=np.float32)
    nan_output = reference.copy()
    nan_output[1, 1] = np.nan
    accuracy = {"strategy": "absolute", "atol": 1e-6}
    assert not compare.compare_operand(
        {"name": "A"}, nan_output, reference, accuracy=accuracy
    )[0]


def test_compare_operand_without_declared_accuracy_fails():
    reference = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="declared accuracy strategy"):
        compare.compare_operand({"name": "A"}, reference.copy(), reference)


def _stage_fake_repository(repo, document, stub_body):
    """Materialise the framework copy plus one fake declared operator in ``repo``.

    runner 端到端用例与 smoke_suite.sh 路由用例需要同一个最小仓库（框架副本 +
    tests/fakeop 声明 + 桩测试可执行文件），差异只在仓库根的位置，因此收敛到
    这一处构造，避免两份逐行副本彼此漂移。
    """
    (repo / "tests/utils").mkdir(parents=True)
    shutil.copytree(FRAMEWORK, repo / "tests/common/solver_smoke")
    shutil.copy2(
        ROOT / "tests/utils/verify_utils.py", repo / "tests/utils/verify_utils.py"
    )
    write_suite(repo / "tests/fakeop", document, GOLDEN_STUB)
    (repo / "tests/fakeop/assets/data").mkdir(parents=True)
    (repo / "tests/common/__init__.py").touch()
    binary = repo / "build/tests/fakeop"
    binary.mkdir(parents=True)
    script = binary / "fakeop_test"
    script.write_text(stub_body, encoding="utf-8")
    script.chmod(0o755)
    return repo


def _fake_repository(tmp_path, document, stub_body):
    """A miniature repo containing the framework plus one fake declared operator."""
    return _stage_fake_repository(tmp_path / "repo", document, stub_body)


DATA = "tests/fakeop/assets/data"
STUB_COPY_GOLDEN = (
    "#!/bin/sh\n"
    f"mkdir -p {DATA}/output\n"
    f"cp {DATA}/golden/A_std.bin {DATA}/output/A_gm.bin\n"
)
STUB_COPY_INPUT = (
    "#!/bin/sh\n"
    f"mkdir -p {DATA}/output\n"
    f"cp {DATA}/input/A_gm.bin {DATA}/output/A_gm.bin\n"
)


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


def test_runner_end_to_end_fails_on_wrong_output(tmp_path):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_INPUT)
    results = _run_fake_suite(repo, tmp_path, STUB_COPY_INPUT)
    assert results[0]["passed"] is False
    assert "relative" in results[0]["detail"]


def test_runner_reports_missing_binary_as_failure(tmp_path):
    repo = _fake_repository(tmp_path, cli_document(), STUB_COPY_GOLDEN)
    (repo / "build/tests/fakeop/fakeop_test").unlink()
    simulate = tmp_path / "simulate"
    simulate.mkdir()
    with pytest.raises(FileNotFoundError, match="simulated test executable"):
        runner.run_suite(
            repo, "fakeop", repo / "build", simulate_dir=simulate, soc="ascend910b3"
        )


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


def test_runner_accepts_explicit_arch_label(tmp_path):
    repo = _fake_repository(
        tmp_path, cli_document(requires_arch=["arch22"]), STUB_COPY_GOLDEN
    )
    results = runner.run_suite(
        repo, "fakeop", repo / "build", arch="arch22", skip_run=True
    )
    assert results and all(record["passed"] for record in results)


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
        ["bash", "scripts/ci/smoke_suite.sh", "fakeop"],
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
