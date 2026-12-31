# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fast, device-free examples for the CI selector and smoke driver."""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SELECTOR = ROOT / "scripts/ci/select_ops.py"
AVAILABLE = {
    "spotrf",
    "sgetri",
    "cgeqrf",
    "cungqr",
    "cunmqr",
    "ccgels",
    "complex_qr",
    "complex_solver",
}

COMPLEX_AVAILABLE = AVAILABLE - {"spotrf", "sgetri"}
CHOLESKY_DEPENDENT_OPS = sorted(
    {
        "cholesky",
        "cpotrf",
        "cpotrf_950",
        "cpotrf_batched",
        "cpotri",
        "cpotrs",
        "cpotrs_batched",
    }
)
spec = importlib.util.spec_from_file_location("select_ops", SELECTOR)
select_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(select_module)


@pytest.mark.parametrize(
    ("paths", "expected", "reason"),
    [
        (
            ["./src/sgetri/sgetri_host.cpp\r", "./tests/sgetri/st/cases.json"],
            ["sgetri"],
            "selected",
        ),
        (
            ["scripts/ci/run_smoke.sh", "src/sgetri/sgetri_host.cpp"],
            ["sgetri", "spotrf"],
            "selected",
        ),
        (["docs/QUICKSTART.md", "README.md"], [], "none"),
        (
            ["src/sgetri/sgetri_host.cpp", "scripts/package/install.sh"],
            sorted(AVAILABLE),
            "all",
        ),
        (["src/utils/common.h"], sorted(AVAILABLE), "all"),
        (["tests/utils/test_utils.h"], sorted(AVAILABLE), "all"),
        (["include/cann_ops_solver.h"], sorted(AVAILABLE), "all"),
        ([".gitcode/workflows/smoke_action.yml"], ["spotrf"], "selected"),
        (["tests/complex_qr/smoke.py"], ["complex_qr"], "selected"),
    ],
)
def test_select_relevant_smoke(paths, expected, reason):
    selected, actual_reason = select_module.select_ops(paths, AVAILABLE)
    assert selected == expected
    assert actual_reason == reason


@pytest.mark.parametrize(
    "header",
    ["mix_common.hpp", "householder.hpp", "larfb_plan.hpp", "t_rowparallel.hpp"],
)
def test_real_qr_mix_headers_select_each_consumer(header):
    consumers = ["sgels", "sgeqrf", "sorgqr", "sormqr", "xlarft"]
    available = set(consumers) | {"spotrf"}
    assert select_module.select_ops([f"src/sgeqrf/kernel/{header}"], available) == (
        consumers,
        "selected",
    )


def _test_include_roots():
    return [
        ROOT,
        ROOT / "src",
        ROOT / "tests",
        ROOT / "include",
        ROOT / "src" / "utils",
        ROOT / "tests" / "utils",
        ROOT / "tests" / "common",
        ROOT / "tests" / "common" / "irs_params",
        *sorted((ROOT / "tests").rglob("include")),
    ]


def _resolve_test_include(path, name, roots):
    for candidate in [path.parent / name, *(item / name for item in roots)]:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _test_included_headers(path, roots, includes):
    text = path.read_text(encoding="utf-8", errors="ignore")
    headers = []
    for name in includes.findall(text):
        header = _resolve_test_include(path, name, roots)
        if header is not None and ROOT in header.parents:
            headers.append(header)
    return headers


def kernel_include_closure(kernel):
    source_suffixes = {".h", ".hpp", ".cpp", ".cc", ".c", ".inc", ".cuh", ".asc"}
    roots = _test_include_roots()
    pending = [
        path
        for path in kernel.rglob("*")
        if path.suffix in source_suffixes and path.is_file()
    ]
    includes = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        pending.extend(_test_included_headers(path, roots, includes))
    return visited


def test_shared_qr_headers_cover_their_source_consumers():
    shared_dir = ROOT / "src/sgeqrf/kernel"
    available = select_module.discover_ops(ROOT)
    consumers = {}
    for op in available - {"sgeqrf"}:
        for path in kernel_include_closure(ROOT / "src" / op / "kernel"):
            if shared_dir in path.parents:
                header = path.relative_to(ROOT).as_posix()
                consumers.setdefault(header, {"sgeqrf"}).add(op)

    assert set(consumers) == {
        "src/sgeqrf/kernel/mix_common.hpp",
        "src/sgeqrf/kernel/householder.hpp",
        "src/sgeqrf/kernel/larfb_plan.hpp",
        "src/sgeqrf/kernel/t_rowparallel.hpp",
    }
    for header, operators in consumers.items():
        selected, reason = select_module.select_ops([header], available)
        assert reason == "selected"
        assert selected == sorted(operators | {header.split("/")[1]}), header


def test_syevj_shared_sources_select_the_batched_solver():
    available = select_module.discover_ops(ROOT)
    shared = "src/syevj/arch35/ssyevj_kernel.cpp"
    private = "src/syevj_batched/arch35/ssyevj_batched_host.cpp"
    assert select_module.select_ops([shared], available) == (
        ["syevj", "syevj_batched"],
        "selected",
    )
    assert select_module.select_ops([private], available) == (
        ["syevj_batched"],
        "selected",
    )


def test_cheevj_has_no_real_solver_dependency():
    complex_dir = ROOT / "src/cheevj/arch35"
    for path in kernel_include_closure(complex_dir):
        assert ROOT / "src/syevj" not in path.parents
        assert ROOT / "src/syevj_batched" not in path.parents
    available = select_module.discover_ops(ROOT)
    assert select_module.select_ops(["src/syevj/arch35/ssyevj_cube.h"], available) == (
        ["syevj", "syevj_batched"],
        "selected",
    )


def test_cheevj_smoke_follows_cmake_and_shared_headers():
    available = select_module.discover_ops(ROOT)
    # Source dependencies apply to the whole operator. CMake skips batched tests on arch22.
    legacy = ROOT / "src/cheevj/arch22/cheevj_host.cpp"
    device = ROOT / "src/cheevj/arch35"
    common = ROOT / "tests/cheevj/arch35/cheevj_test_common.h"
    for path in [legacy, *device.glob("cheevj_*"), common]:
        name = path.relative_to(ROOT).as_posix()
        assert select_module.select_ops([name], available) == (
            ["cheevj", "cheevj_batched"],
            "selected",
        ), name
        assert select_module.select_ops([name], available, changed_only=True) == (
            ["cheevj"],
            "selected",
        ), name


@pytest.mark.parametrize(
    "path, owner",
    [
        ("src/cheevj_batched/arch35/cheevj_batched_host.cpp", "cheevj_batched"),
        ("tests/cheevj/arch35/cheevj_test.csv", "cheevj"),
        ("tests/cheevj_batched/cheevj_batched_test.csv", "cheevj_batched"),
    ],
)
def test_cheevj_private_files_select_only_their_owner(path, owner):
    available = select_module.discover_ops(ROOT)
    assert select_module.select_ops([path], available) == ([owner], "selected")


def test_gesvdj_shared_headers_select_their_consumers():
    shared = ROOT / "src/sgesvdj/arch35"
    available = select_module.discover_ops(ROOT)
    consumers = {}
    for op in available:
        arch_dir = ROOT / "src" / op / "arch35"
        if not arch_dir.is_dir():
            continue
        for path in kernel_include_closure(arch_dir):
            if shared in path.parents:
                header = path.relative_to(ROOT).as_posix()
                consumers.setdefault(header, set()).add(op)
    assert consumers
    for header, users in consumers.items():
        owner = header.split("/")[1]
        assert select_module.select_ops([header], available) == (
            sorted(users | {owner}),
            "selected",
        )
    for op in ("sgesvdj", "cgesvdj", "sgesvdj_batched", "cgesvdj_batched"):
        private = f"src/{op}/arch35/{op}_kernel.cpp"
        assert select_module.select_ops([private], available) == ([op], "selected")


def test_complex_qr_shared_headers_select_their_consumers():
    ops = {"ccgels", "cgeqrf", "cungqr", "cunmqr"}
    consumers = {}
    for op in ops:
        for path in kernel_include_closure(ROOT / "src" / op / "arch35"):
            parts = path.relative_to(ROOT).parts
            if parts[0] == "src" and parts[1] in ops and parts[1] != op:
                consumers.setdefault(path.relative_to(ROOT).as_posix(), set()).add(op)
    assert "src/cunmqr/arch35/cunmqr_launch.h" in consumers
    expected = sorted(ops | {"complex_qr"})
    for header in consumers:
        selected, reason = select_module.select_ops([header], AVAILABLE)
        assert reason == "selected"
        assert selected == expected, header
    private = "src/cunmqr/arch35/cunmqr_host.cpp"
    assert select_module.select_ops([private], AVAILABLE) == (expected, "selected")


def test_private_sgeqrf_kernel_keeps_its_own_smoke_test():
    available = {"sgeqrf", "sorgqr", "xlarft"}
    selected, reason = select_module.select_ops(
        ["src/sgeqrf/kernel/geqrf_mix.hpp"], available
    )
    assert selected == ["sgeqrf"]
    assert reason == "selected"


def test_cpotrf_arch35_selects_the_dedicated_fixture_suite():
    available = select_module.discover_ops(ROOT)
    source = "src/cpotrf/arch35/cpotrf.cpp"
    assert select_module.select_ops([source], available) == (
        CHOLESKY_DEPENDENT_OPS,
        "selected",
    )
    assert select_module.select_ops([source], {"cpotrf"}) == (["cpotrf"], "selected")
    assert select_module.select_ops(["src/cpotrf/kernel/gemm.hpp"], available) == (
        CHOLESKY_DEPENDENT_OPS,
        "selected",
    )


@pytest.mark.parametrize(
    "filename",
    [
        "cholesky_factor.cpp",
        "cholesky_panel.cpp",
        "cholesky_native.cpp",
        "cholesky_kernels.cpp",
        "cholesky_schur.cpp",
        "cholesky_device.h",
    ],
)
def test_arch35_cholesky_consumers(filename):
    available = select_module.discover_ops(ROOT)
    changed = [f"src/cpotrf/arch35/{filename}"]
    assert select_module.select_ops(changed, available) == (
        CHOLESKY_DEPENDENT_OPS,
        "selected",
    )
    assert select_module.select_ops(changed, {"cpotrf"}) == (["cpotrf"], "selected")


@pytest.mark.parametrize(
    "filename",
    ["cgetri_kernel.cpp", "cgetri_blocked_kernel.cpp"],
)
def test_shared_cgetri_kernel_consumers(filename):
    available = select_module.discover_ops(ROOT)
    changed = [f"src/cgetri/{filename}"]
    assert select_module.select_ops(changed, available) == (
        ["cgetri", "cgetri_batched", "complex_solver"],
        "selected",
    )
    assert select_module.select_ops(changed, {"cgetri"}) == (["cgetri"], "selected")


def test_selector_rejects_unknown_operator():
    with pytest.raises(ValueError, match="no test CMakeLists"):
        select_module.select_ops(["src/not_an_operator/kernel.cpp"], AVAILABLE)
    with pytest.raises(ValueError, match="no test CMakeLists"):
        select_module.select_ops(
            ["CMakeLists.txt", "src/not_an_operator/kernel.cpp"], AVAILABLE
        )


def test_selector_does_not_treat_top_level_files_as_unknown_operators():
    selected, reason = select_module.select_ops(
        ["src/README.md", "tests/README.md"], AVAILABLE
    )
    assert selected == []
    assert reason == "none"


def test_selector_discovers_real_operator_tests():
    available = select_module.discover_ops(ROOT)
    assert "spotrf" in available
    assert "utils" not in available
    assert "common" not in available


def test_selector_discovers_new_operator_without_ci_edits(tmp_path):
    """A new src/<op> + tests/<op> directory works without editing CI scripts."""
    (tmp_path / "tests" / "newop").mkdir(parents=True)
    (tmp_path / "tests" / "newop" / "CMakeLists.txt").touch()
    (tmp_path / "src" / "newop").mkdir(parents=True)
    (tmp_path / "src" / "newop" / "newop_kernel.cpp").write_text("", encoding="utf-8")
    available = select_module.discover_ops(tmp_path)
    assert select_module.select_ops(
        ["src/newop/newop_kernel.cpp"], available, root=tmp_path
    ) == (["newop"], "selected")
    assert select_module.select_ops(
        ["tests/newop/CMakeLists.txt"], available, root=tmp_path
    ) == (["newop"], "selected")


def test_selector_uses_cmake_build_dependencies(tmp_path):
    """Shared implementation dependencies are read from src/CMakeLists.txt."""
    for name in ("foo", "bar"):
        (tmp_path / "tests" / name).mkdir(parents=True)
        (tmp_path / "tests" / name / "CMakeLists.txt").touch()
        (tmp_path / "src" / name).mkdir(parents=True)
        (tmp_path / "src" / name / f"{name}_kernel.cpp").write_text(
            "", encoding="utf-8"
        )
    (tmp_path / "src" / "CMakeLists.txt").write_text(
        "set(deps_bar foo)\nset(test_deps_bar foo)\n", encoding="utf-8"
    )
    available = select_module.discover_ops(tmp_path)
    assert select_module.select_ops(
        ["src/foo/foo_kernel.cpp"], available, root=tmp_path
    ) == (["bar", "foo"], "selected")
    assert select_module.select_ops(
        ["src/bar/bar_kernel.cpp"], available, root=tmp_path
    ) == (["bar"], "selected")


def test_selector_rejects_unresolved_cmake_dependency(tmp_path):
    (tmp_path / "tests" / "foo").mkdir(parents=True)
    (tmp_path / "tests" / "foo" / "CMakeLists.txt").touch()
    (tmp_path / "src" / "foo").mkdir(parents=True)
    (tmp_path / "src" / "foo" / "foo_kernel.cpp").write_text("", encoding="utf-8")
    (tmp_path / "src" / "CMakeLists.txt").write_text(
        "set(deps_foo ${MISSING_VAR})\n", encoding="utf-8"
    )
    available = select_module.discover_ops(tmp_path)
    with pytest.raises(ValueError, match="unresolved CMake dependency variable"):
        select_module.select_ops(["src/foo/foo_kernel.cpp"], available, root=tmp_path)


def make_smoke_repository(
    directory, sleep_seconds=0, binary_mode="pass", build_log="", target_dir=False
):
    scripts = directory / "scripts/ci"
    scripts.mkdir(parents=True)
    for name in ("run_smoke.sh", "smoke_suite.sh", "select_ops.py"):
        shutil.copy2(ROOT / "scripts/ci" / name, scripts / name)
    # 该 fixture 模拟 legacy 数据套件（tests/<op>/data/{gen_data,verify_result}.py，无参数调用）：
    # spotrf 只是借用名字，真实仓库的 spotrf 已迁入 tests/spotrf/st/cases.json 声明式套件，
    # 其执行分支由 tests/common/test_host_solver_smoke.py 覆盖。
    data = directory / "tests/spotrf/data"
    data.mkdir(parents=True)
    (data.parent / "CMakeLists.txt").write_text("# fixture\n", encoding="utf-8")
    (data / "gen_data.py").write_text(
        "import pathlib\n"
        "pathlib.Path('tests/spotrf/data/output').mkdir(parents=True, exist_ok=True)\n"
        "pathlib.Path('tests/spotrf/data/input.bin').write_bytes(b'input')\n",
        encoding="utf-8",
    )
    (data / "verify_result.py").write_text("print('[Success]')\n", encoding="utf-8")
    (directory / "build.sh").write_text(
        "#!/bin/bash\n"
        "printf '%s\\n' \"$*\" > build-invocation.txt\n"
        f"printf '%s\\n' '{build_log}'\n"
        "mkdir -p build/tests/spotrf\n"
        + (
            "mkdir -p build/tests/spotrf/CMakeFiles/spotrf_test.dir\n"
            if target_dir
            else ""
        )
        + (
            ""
            if binary_mode == "missing"
            else "printf '#!/bin/bash\\n"
            + (
                "exit 7\\n"
                if binary_mode == "fail"
                else 'printf "16 16\\\\n" > tests/spotrf/data/output/result.txt\\n'
                + f"sleep {sleep_seconds}\\n"
            )
            + "' > build/tests/spotrf/spotrf_test\nchmod 700 build/tests/spotrf/spotrf_test\n"
        ),
        encoding="utf-8",
    )
    (directory / "build.sh").chmod(0o700)


def _bash():
    return shutil.which("bash") or pytest.skip("bash is required")


def run_smoke(directory, *args, timeout=20, soc="ascend910b"):
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        SMOKE_TIMEOUT_SECONDS="15",
        SMOKE_TEST_TIMEOUT_SECONDS="2",
        SOC_VERSION=soc,
    )
    return subprocess.run(
        [_bash(), str(directory / "scripts/ci/run_smoke.sh"), *args],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_small_spotrf_sample_builds_once_and_passes(tmp_path):
    make_smoke_repository(tmp_path)
    result = run_smoke(tmp_path, "spotrf")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "build-invocation.txt").read_text().strip() == (
        "--soc=ascend910b --ops=spotrf"
    )
    assert (
        tmp_path / "tests/spotrf/data/output/result.txt"
    ).read_text().strip() == "16 16"
    assert "[PASS] spotrf" in result.stdout


def test_repeated_explicit_operator_runs_once(tmp_path):
    make_smoke_repository(tmp_path)
    result = run_smoke(tmp_path, "spotrf", "spotrf")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("==== smoke execute: spotrf ====") == 1
    assert "--ops=spotrf" == (tmp_path / "build-invocation.txt").read_text().split()[-1]


def test_explicit_operator_order_is_preserved(tmp_path):
    make_smoke_repository(tmp_path)
    other = tmp_path / "tests/sgetri"
    other.mkdir()
    (other / "CMakeLists.txt").touch()
    (other / "run_tests.sh").write_text("exit 0\n", encoding="utf-8")

    result = run_smoke(tmp_path, "spotrf", "sgetri", "spotrf", "sgetri")
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.findall(r"==== smoke execute: (\w+) ====", result.stdout) == [
        "spotrf",
        "sgetri",
    ]
    build_args = (tmp_path / "build-invocation.txt").read_text().split()
    assert build_args[-1] == "--ops=spotrf,sgetri"


def test_pr_filelist_selects_only_changed_operator_and_selftest(tmp_path):
    make_smoke_repository(tmp_path)
    filelist = tmp_path / "changes.txt"
    filelist.write_text("scripts/ci/run_smoke.sh\n", encoding="utf-8")
    result = run_smoke(tmp_path, str(filelist))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "reason=selected, ops=spotrf" in result.stdout


def test_unexpected_missing_binary_fails(tmp_path):
    make_smoke_repository(tmp_path, binary_mode="missing")
    result = run_smoke(tmp_path, "spotrf")
    assert result.returncode != 0
    assert "expected test executable is missing" in result.stderr


def test_declared_soc_gate_is_the_only_missing_binary_skip(tmp_path):
    make_smoke_repository(
        tmp_path,
        binary_mode="missing",
        build_log="spotrf tests require Atlas A2/A3, skipping on ascend910b",
    )
    result = run_smoke(tmp_path, "spotrf")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "declared unsupported" in result.stdout


def test_unconditional_warning_with_target_requires_binary(tmp_path):
    make_smoke_repository(
        tmp_path,
        binary_mode="missing",
        target_dir=True,
        build_log="spotrf tests require Atlas A2/A3, skipping on ascend910b",
    )
    result = run_smoke(tmp_path, "spotrf")
    assert result.returncode != 0
    assert "expected test executable is missing" in result.stderr


def test_all_selection_runs_discovered_operators(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "sgetrf", subnormal=True)
    result = run_smoke(tmp_path, "all")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "reason=all" in result.stdout
    assert "[PASS] sgetrf" in result.stdout
    assert "[PASS] spotrf" in result.stdout


def test_all_selection_fails_closed_when_discovery_breaks(tmp_path):
    make_smoke_repository(tmp_path)
    (tmp_path / "tests/spotrf/CMakeLists.txt").unlink()
    result = run_smoke(tmp_path, "all")
    assert result.returncode == 2
    assert "refusing to report success" in result.stderr
    assert not (tmp_path / "build-invocation.txt").exists()


def test_test_failure_is_not_masked_by_verification(tmp_path):
    make_smoke_repository(tmp_path, binary_mode="fail")
    result = run_smoke(tmp_path, "spotrf")
    assert result.returncode == 7
    assert "Smoke failed with exit code 7" in result.stderr


def test_document_only_changes_skip_device_smoke(tmp_path):
    make_smoke_repository(tmp_path)
    filelist = tmp_path / "changes.txt"
    filelist.write_text("README.md\ndocs/QUICKSTART.md\n", encoding="utf-8")
    result = run_smoke(tmp_path, str(filelist))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No device smoke test is needed" in result.stdout
    assert not (tmp_path / "build-invocation.txt").exists()


def test_relative_filelist_from_caller_directory(tmp_path):
    filelist = tmp_path / "changes.txt"
    filelist.write_text("docs/QUICKSTART.md\n", encoding="utf-8")
    python = tmp_path / "local python"
    python.write_bytes(b'#!/bin/sh\nexec "$TEST_PYTHON" "$@"\n')
    python.chmod(0o700)
    result = subprocess.run(
        [_bash(), ROOT / "scripts/ci/run_smoke.sh", filelist.name],
        env=dict(os.environ, PYTHON="./local python", TEST_PYTHON=sys.executable),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "reason=none" in result.stdout


def test_per_operator_timeout_is_enforced(tmp_path):
    make_smoke_repository(tmp_path, sleep_seconds=10)
    result = run_smoke(tmp_path, "spotrf")
    assert result.returncode in {124, 137}, result.stdout + result.stderr
    assert "exceeded" in result.stderr


def add_operator(directory, op, data_scripts=False, subnormal=False):
    """Add an executable-recording suite to the minimal repository fixture."""
    test_dir = directory / "tests" / op
    (test_dir / "data").mkdir(parents=True)
    (test_dir / "CMakeLists.txt").write_text("# fixture\n", encoding="utf-8")
    recorder = (
        '#!/bin/bash\nprintf "%s" "$0" >> execution.log\n'
        'if [ "$#" -gt 0 ]; then printf " <%s>" "$@" >> execution.log; fi\n'
        'printf "\\n" >> execution.log\n'
    )
    binary_dir = directory / "build" / "tests" / op
    binary_dir.mkdir(parents=True)
    binaries = [f"{op}_test"]
    if subnormal:
        binaries.append("sgetrf_subnormal_pivot_test")
    for name in binaries:
        binary = binary_dir / name
        binary.write_text(recorder, encoding="utf-8")
        binary.chmod(0o700)
    if data_scripts:
        for name in ("gen_data.py", "verify_result.py"):
            (test_dir / "data" / name).write_text(
                "from pathlib import Path\n"
                f"Path('execution.log').open('a').write('{name}\\n')\n",
                encoding="utf-8",
            )


def test_data_suite_without_device_argument_matches_build_sh_defaults(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "cholesky", data_scripts=True)
    result = run_smoke(tmp_path, "cholesky")
    assert result.returncode == 0, result.stdout + result.stderr
    execution = (tmp_path / "execution.log").read_text()
    assert "gen_data.py\n" in execution
    assert "cholesky_test\n" in execution
    assert "cholesky_test <" not in execution
    assert "verify_result.py\n" in execution


@pytest.mark.parametrize(
    "operator",
    [
        "cpotrf",
        "cpotrf_batched",
        "cpotri",
        "cpotrs",
    ],
)
def test_data_suite_passes_selected_device(tmp_path, monkeypatch, operator):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, operator, data_scripts=True)
    monkeypatch.delenv("NPU_DEVICE_ID", raising=False)
    monkeypatch.setenv("DEVICE_ID", "3")
    result = run_smoke(tmp_path, operator)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "execution.log").read_text().splitlines() == [
        "gen_data.py",
        f"{tmp_path}/build/tests/{operator}/{operator}_test <3>",
        "verify_result.py",
    ]


@pytest.mark.parametrize("device", ["0", "3"])
def test_real_lu_suite_passes_device_to_both_binaries(tmp_path, monkeypatch, device):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "sgetrf", subnormal=True)
    monkeypatch.delenv("NPU_DEVICE_ID", raising=False)
    monkeypatch.setenv("DEVICE_ID", device)
    result = run_smoke(tmp_path, "sgetrf")
    assert result.returncode == 0, result.stdout + result.stderr
    execution = (tmp_path / "execution.log").read_text().splitlines()
    assert execution == [
        f"{tmp_path}/build/tests/sgetrf/sgetrf_test <{device}>",
        f"{tmp_path}/build/tests/sgetrf/sgetrf_subnormal_pivot_test <{device}>",
    ]


def test_syevj_smoke_runs_the_c_api_check_without_data_scripts(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "syevj")
    result = run_smoke(tmp_path, "syevj")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[PASS] syevj" in result.stdout
    assert (tmp_path / "execution.log").read_text().splitlines() == [
        f"{tmp_path}/build/tests/syevj/syevj_test"
    ]


def test_suite_without_data_scripts_is_build_only(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "cgetrf")
    result = run_smoke(tmp_path, "cgetrf")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[WARN]" in result.stderr and "SKIPPED" in result.stderr
    assert not (tmp_path / "execution.log").exists()


def add_framework_test(directory, op, target, mode="pass"):
    """List a conformance-test executable in the CMake target list of the fixture and create it.

    mode is "pass", "fail" (exit code 7) or "missing" (listed, but not built).
    """
    with (directory / "build/solver_test_framework_targets.txt").open(
        "a", encoding="utf-8"
    ) as handle:
        handle.write(f"{op}/{target}\n")
    if mode == "missing":
        return
    binary = directory / "build/tests" / op / target
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text(
        '#!/bin/bash\nprintf "%s" "$0" >> execution.log\nprintf "\\n" >> execution.log\n'
        + ("exit 7\n" if mode == "fail" else ""),
        encoding="utf-8",
    )
    binary.chmod(0o700)


@pytest.mark.parametrize(
    "soc, needs_install",
    [
        ("ascend950", True),
        ("Ascend950PR", True),
        ("ASCEND950DT", True),
        ("Ascend910B", False),
    ],
)
def test_framework_dependencies_follow_soc_case(
    tmp_path, monkeypatch, soc, needs_install
):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "xtrtri")
    cmake = Path("tests/xtrtri/CMakeLists.txt")
    shutil.copy2(ROOT / cmake, tmp_path / cmake)
    for name, command in (("ldconfig", "exit 0"), ("apt-get", "touch install.log")):
        tool = tmp_path / name
        tool.write_text(f"#!/bin/bash\n{command}\n", encoding="utf-8")
        tool.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    result = run_smoke(tmp_path, "xtrtri", soc=soc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "install.log").exists() == needs_install
    assert f"--soc={soc}" in (tmp_path / "build-invocation.txt").read_text()


@pytest.mark.parametrize("op", ["sgetrf", "cgetrf", "syevj"])
def test_lapack_test_of_an_existing_operator_runs_without_data_scripts(tmp_path, op):
    """The LAPACK comparison runs alongside the operator's original test."""
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, op, subnormal=op == "sgetrf")
    add_framework_test(tmp_path, op, f"{op}_lapack_test")
    result = run_smoke(tmp_path, op, soc="ascend950")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"[PASS] {op}_lapack_test" in result.stdout
    execution = (tmp_path / "execution.log").read_text().splitlines()
    assert execution.count(f"{tmp_path}/build/tests/{op}/{op}_lapack_test") == 1
    if op == "syevj":
        assert execution.count(f"{tmp_path}/build/tests/syevj/syevj_test") == 1


def test_new_operator_main_test_runs_once_and_is_not_reported_as_build_only(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "newop")
    add_framework_test(tmp_path, "newop", "newop_test")
    result = run_smoke(tmp_path, "newop")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SKIPPED" not in result.stderr
    assert (tmp_path / "execution.log").read_text().splitlines() == [
        f"{tmp_path}/build/tests/newop/newop_test"
    ]


def test_failing_lapack_test_fails_the_smoke_run(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "sgetrf", subnormal=True)
    add_framework_test(tmp_path, "sgetrf", "sgetrf_lapack_test", mode="fail")
    result = run_smoke(tmp_path, "sgetrf")
    assert result.returncode == 7
    assert "sgetrf_lapack_test failed (exit=7" in result.stderr
    assert not (tmp_path / "execution.log").read_text().count("sgetrf_test")


def test_listed_lapack_test_binary_must_exist(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "sgetrf", subnormal=True)
    add_framework_test(tmp_path, "sgetrf", "sgetrf_lapack_test", mode="missing")
    result = run_smoke(tmp_path, "sgetrf")
    assert result.returncode != 0
    assert "framework test executable is missing" in result.stderr


def test_lapack_test_of_another_operator_is_not_run(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "cgetrf")
    add_framework_test(tmp_path, "sgetrf", "sgetrf_lapack_test")
    result = run_smoke(tmp_path, "cgetrf")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "execution.log").exists()


def test_complex_solver_requires_ascend950(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "complex_solver")
    result = run_smoke(tmp_path, "complex_solver", soc="ascend910b3")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "complex_solver requires Ascend950" in result.stdout
    assert not (tmp_path / "execution.log").exists()


def test_complex_solver_rejects_binary_without_panel_regression(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "complex_solver")
    result = run_smoke(tmp_path, "complex_solver", soc="ascend950")
    assert result.returncode != 0
    assert "does not support --panel-regression" in result.stderr


def test_complex_solver_help_preflight_sets_build_ld_library_path(tmp_path):
    make_smoke_repository(tmp_path)
    add_operator(tmp_path, "complex_solver")
    build_dir = tmp_path / "build"
    binary = build_dir / "tests/complex_solver/complex_solver_test"
    execution_log = tmp_path / "execution.log"
    binary.write_text(
        f"""#!/usr/bin/env bash
case "${{LD_LIBRARY_PATH:-}}" in
    "{build_dir}"|"{build_dir}":*) ;;
    *)
        echo "libops_solver.so: cannot open shared object file" >&2
        exit 127
        ;;
esac
if [[ "${{1:-}}" == "--help" ]]; then
    echo "Usage: complex_solver_test --panel-regression"
    exit 0
fi
if [[ "${{1:-}}" == "--panel-regression" ]]; then
    echo "--panel-regression" >> "{execution_log}"
    exit 0
fi
exit 2
""",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    result = run_smoke(tmp_path, "complex_solver", soc="ascend950")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[PASS] complex_solver" in result.stdout
    assert (tmp_path / "execution.log").read_text(encoding="utf-8").splitlines() == [
        "--panel-regression"
    ]


def test_complex_solver_help_preflight_preserves_failure_and_timeout_exit_code(
    tmp_path,
):
    fail_repo = tmp_path / "fail"
    make_smoke_repository(fail_repo)
    add_operator(fail_repo, "complex_solver")
    fail_bin = fail_repo / "build/tests/complex_solver/complex_solver_test"
    fail_bin.write_text(
        '#!/usr/bin/env bash\necho "missing shared library" >&2\nexit 127\n',
        encoding="utf-8",
    )
    fail_bin.chmod(0o755)
    fail_res = run_smoke(fail_repo, "complex_solver", soc="ascend950")
    assert fail_res.returncode == 127, fail_res.stdout + fail_res.stderr
    assert "--help preflight failed (exit=127" in fail_res.stderr
    assert "missing shared library" in fail_res.stderr

    timeout_repo = tmp_path / "timeout"
    make_smoke_repository(timeout_repo)
    add_operator(timeout_repo, "complex_solver")
    timeout_bin = timeout_repo / "build/tests/complex_solver/complex_solver_test"
    timeout_bin.write_text("#!/usr/bin/env bash\nsleep 10\n", encoding="utf-8")
    timeout_bin.chmod(0o755)
    timeout_res = run_smoke(timeout_repo, "complex_solver", soc="ascend950")
    assert timeout_res.returncode in {124, 137}, timeout_res.stdout + timeout_res.stderr
    assert "--help preflight failed" in timeout_res.stderr


@pytest.mark.parametrize("contents", ["", "\n \r\n\t\n", "\ufeff", "\ufeff \t\r\n"])
def test_empty_pr_filelist_fails_instead_of_passing(tmp_path, contents):
    make_smoke_repository(tmp_path)
    filelist = tmp_path / "changes.txt"
    filelist.write_text(contents, encoding="utf-8")
    result = run_smoke(tmp_path, str(filelist))
    assert result.returncode == 2
    assert "changed-file list is empty" in result.stderr
    assert not (tmp_path / "build-invocation.txt").exists()


def test_run_host_ut_collects_all_host_suites_without_python_files_filter(tmp_path):
    """run_host_ut.sh must not filter by python_files=test_host_*.py and must ignore test_runtime_failures.py."""
    bash_bin = shutil.which("bash")
    if not bash_bin:
        pytest.skip("bash is required")
    recorded = tmp_path / "pytest-args.txt"
    fake_python = tmp_path / "fake_python.sh"
    fake_python.write_text(
        "#!/bin/bash\n"
        'if [ "${1:-}" = "-c" ]; then\n'
        "    exit 0\n"
        "fi\n"
        'printf "%s\\n" "$@" > "${RECORDED_ARGS}"\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o700)
    env = dict(
        os.environ,
        PYTHON=str(fake_python),
        RECORDED_ARGS=str(recorded),
        UT_TIMEOUT_SECONDS="30",
    )
    result = subprocess.run(
        [bash_bin, str(ROOT / "scripts/ci/run_host_ut.sh"), "--skip-install"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    args = recorded.read_text(encoding="utf-8").splitlines()
    assert not any("python_files=" in arg for arg in args)
    assert "tests/" in args
    assert "--ignore=tests/cholesky/test_runtime_failures.py" in args
    doc = (ROOT / "docs/zh/ci_tests.md").read_text(encoding="utf-8")
    assert "python_files=test_host_" not in doc
    assert "tests/cholesky/test_runtime_failures.py" in doc


@pytest.mark.parametrize("separator", [" ", ",", "\n", "\r\n"])
def test_perf_checks_every_selected_operator(separator):
    script = ROOT / "scripts/ci/run_perf.sh"
    result = subprocess.run(
        [_bash(), str(script)],
        env=dict(os.environ, PERF_OPS=f"unknown_first{separator}unknown_second"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "[ERROR] unknown_first:" in result.stderr
    assert "[ERROR] unknown_second:" in result.stderr
    assert "[PASS] perf suite" not in result.stdout


def test_perfsweep_passes_staged_manifest(tmp_path, cmake_binary):
    ops = ("sgeqrf", "sorgqr", "sormqr", "sgels")
    script = tmp_path / "scripts/ci/run_perf.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/ci/run_perf.sh", script)
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.16)
project(perfsweep_probe C)
set(BUILD_TEST ON)
set(SOLVER_TEST_ARCH arch35)
add_subdirectory("${SOLVER_ROOT}/tests" tests)
foreach(op IN LISTS TEST_NAMES)
    set_target_properties(${op}_test PROPERTIES
        SOURCES "${CMAKE_SOURCE_DIR}/probe.c" LINK_LIBRARIES "")
endforeach()
""",
        encoding="utf-8",
    )
    (tmp_path / "probe.c").write_text(
        r"""#include <stdio.h>
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    printf("%s %s\n", argv[1], argv[2]);
}
""",
        encoding="utf-8",
    )
    build = tmp_path / "build"
    subprocess.run(
        [
            cmake_binary,
            "-S",
            tmp_path,
            "-B",
            build,
            f"-DSOLVER_ROOT={ROOT.as_posix()}",
            f"-DTEST_NAMES={';'.join(ops)}",
        ],
        check=True,
    )
    subprocess.run([cmake_binary, "--build", build], check=True)
    command = [_bash(), str(script), *ops]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    manifests = [build / "tests" / op / "data" / f"{op}_cases.txt" for op in ops]
    for manifest in manifests:
        assert manifest.stat().st_size > 0
        assert f"perfsweep {manifest}" in result.stdout.splitlines()
        manifest.unlink()

    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 1
    for manifest in manifests:
        assert f"missing or empty case list: {manifest}" in result.stderr


def test_selector_ignores_documentation_when_selecting_smoke():
    assert select_module.select_ops(["tests/common/README.md"], AVAILABLE) == (
        [],
        "none",
    )
    assert select_module.select_ops(
        [
            "src/new_operator/README.md",
            "tests/common/README.md",
            "src/sgetri/sgetri_host.cpp",
        ],
        AVAILABLE,
    ) == (["sgetri"], "selected")


@pytest.mark.parametrize(
    "op, soc, required",
    [("spotrf", "ascend950", "Atlas A2/A3"), ("cgeqrf", "ascend910b", "Ascend950")],
)
def test_runner_respects_unsupported_soc(tmp_path, op, soc, required):
    make_smoke_repository(
        tmp_path,
        binary_mode="missing",
        build_log=f"{op} tests require {required}, skipping on {soc}",
    )
    directory = tmp_path / "tests" / op
    directory.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "tests" / op / "CMakeLists.txt", directory)
    result = run_smoke(tmp_path, op, soc=soc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"declared unsupported on {soc}" in result.stdout


# smoke timeout argument range is covered by the CI smoke entry tests.


@pytest.mark.parametrize("source", ["arch35/sorgqr_host.cpp", "kernel/orgqr_mix.hpp"])
def test_sorgqr_implementation_selects_sormqr_reference_path(source):
    path = f"src/sorgqr/{source}"
    assert (ROOT / path).is_file()
    available = {"sorgqr", "sormqr", "sgels", "spotrf"}
    assert select_module.select_ops([path], available) == (
        ["sgels", "sorgqr", "sormqr"],
        "selected",
    )
    assert select_module.select_ops([path], {"sorgqr"}) == (["sorgqr"], "selected")
    assert select_module.select_ops(["tests/sorgqr/st/cases.json"], available) == (
        ["sorgqr"],
        "selected",
    )


@pytest.mark.parametrize("op", ["sgeqrf", "sormqr"])
def test_sgels_smoke_for_qr_implementations(op):
    available = {op, "sgels", "spotrf"}
    source = f"src/{op}/arch35/{op}_host.cpp"
    assert (ROOT / source).is_file()
    assert select_module.select_ops([source], available) == (
        sorted([op, "sgels"]),
        "selected",
    )
    assert select_module.select_ops([source], {op}) == ([op], "selected")
    assert select_module.select_ops([f"tests/{op}/CMakeLists.txt"], available) == (
        [op],
        "selected",
    )


@pytest.mark.parametrize(
    "header",
    [
        "real_lu_adapter_impl.h",
        "real_lu_adapter_types.h",
        "real_lu_test_common.h",
        "real_lu_test_impl.h",
        "solver_adapter.h",
    ],
)
def test_shared_real_lu_test_headers_select_each_consumer(header):
    consumers = {"sgetrf", "sgetri", "sgetri_batched", "smatinv_batched"}
    selected = select_module.select_ops(
        [f"tests/sgetrf/{header}"], consumers | {"spotrf"}
    )
    assert selected == (sorted(consumers), "selected")


def test_sgetrf_only_test_file_does_not_select_other_consumers():
    assert select_module.select_ops(
        ["tests/sgetrf/sgetrf_test.cpp"], {"sgetrf", "sgetri", "sgetri_batched"}
    ) == (["sgetrf"], "selected")


CI_DOC_PAIR = ("docs/zh/ci_tests.md", "docs/en/ci_tests.md")
# 机制词元：zh/en 两份 ci_tests 文档都必须出现的稳定锚点（脚本、公共头、门控与旋钮名）。
# select_ops 的消费者展开规则与冒烟机制曾在单侧更新（en 镜像缺 MIX 头、requires_arch、
# runner.py；cholesky 与实数 LU 两条展开规则两侧都缺），这里固化词元清单防再分叉。
CI_DOC_PARITY_TOKENS = (
    "scripts/ci/select_ops.py",
    "scripts/ci/run_host_ut.sh",
    "scripts/ci/run_smoke.sh",
    "scripts/ci/prepare_makeself.sh",
    "tests/<op>/CMakeLists.txt",
    "src/CMakeLists.txt",
    "deps_*",
    "test_deps_*",
    "tests/sgetrf/",
    "SOLVER_TEST_ARCH",
    "requires_arch",
    "UT_TIMEOUT_SECONDS",
    "SMOKE_TIMEOUT_SECONDS",
    "SMOKE_TEST_TIMEOUT_SECONDS",
    "tests/common/solver_smoke/runner.py",
    "reason=none",
)


def test_ci_docs_share_mechanism_tokens():
    """zh/en 两份 ci_tests 文档必须包含同一组机制词元，单侧滞后即红。"""
    missing = []
    for name in CI_DOC_PAIR:
        text = (ROOT / name).read_text(encoding="utf-8")
        absent = []
        for token in CI_DOC_PARITY_TOKENS:
            if token not in text:
                absent.append(token)
        if absent:
            missing.append((name, absent))
    assert not missing, f"ci_tests 文档机制词元不同步：{missing}"


def make_declared_smoke_repository(directory, op, runner_code):
    """Prepare a smoke repository fixture with a declared suite stub."""
    make_smoke_repository(directory)
    op_dir = directory / "tests" / op
    (op_dir / "st").mkdir(parents=True, exist_ok=True)
    (op_dir / "CMakeLists.txt").write_text("# fixture\n", encoding="utf-8")
    (op_dir / "st/cases.json").write_text("{}\n", encoding="utf-8")
    solver_smoke = directory / "tests/common/solver_smoke"
    solver_smoke.mkdir(parents=True, exist_ok=True)
    (solver_smoke / "runner.py").write_text(runner_code, encoding="utf-8")


def test_declared_suite_timeout_and_exit_code_are_preserved(tmp_path):
    timeout_repo = tmp_path / "timeout"
    make_declared_smoke_repository(
        timeout_repo, "spotrf", "import time\ntime.sleep(10)\n"
    )
    timeout_res = run_smoke(timeout_repo, "spotrf")
    assert timeout_res.returncode in {124, 137}, timeout_res.stdout + timeout_res.stderr
    assert "declared smoke suite failed" in timeout_res.stderr
    assert "exceeded" in timeout_res.stderr

    exit_repo = tmp_path / "exit_code"
    make_declared_smoke_repository(exit_repo, "spotrf", "import sys\nsys.exit(7)\n")
    exit_res = run_smoke(exit_repo, "spotrf")
    assert exit_res.returncode == 7, exit_res.stdout + exit_res.stderr
    assert "declared smoke suite failed" in exit_res.stderr
    assert "Smoke failed with exit code 7" in exit_res.stderr


def test_declared_suite_followup_runners_preserve_exit_code(tmp_path):
    sgetri_repo = tmp_path / "sgetri"
    make_declared_smoke_repository(sgetri_repo, "sgetri", "import sys\nsys.exit(0)\n")
    binary = sgetri_repo / "build/tests/sgetri/sgetri_test"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/bash\nexit 9\n", encoding="utf-8")
    binary.chmod(0o700)
    sgetri_res = run_smoke(sgetri_repo, "sgetri")
    assert sgetri_res.returncode == 9, sgetri_res.stdout + sgetri_res.stderr
    assert "basic-mode self-check failed" in sgetri_res.stderr
    assert "Smoke failed with exit code 9" in sgetri_res.stderr

    cgeqrf_repo = tmp_path / "cgeqrf"
    make_declared_smoke_repository(cgeqrf_repo, "cgeqrf", "import sys\nsys.exit(0)\n")
    pkg_runner = cgeqrf_repo / "tests/cgeqrf/run_tests.sh"
    pkg_runner.write_text("#!/bin/bash\nexit 11\n", encoding="utf-8")
    pkg_runner.chmod(0o700)
    cgeqrf_res = run_smoke(cgeqrf_repo, "cgeqrf")
    assert cgeqrf_res.returncode == 11, cgeqrf_res.stdout + cgeqrf_res.stderr
    assert "complex_qr package runner failed" in cgeqrf_res.stderr
    assert "Smoke failed with exit code 11" in cgeqrf_res.stderr


@pytest.mark.parametrize("variable", ["DEVICE_ID", "NPU_DEVICE_ID"])
@pytest.mark.parametrize("device_value", ["", "-1", "abc", "1.5", "2x"])
def test_invalid_device_selection_fails_before_smoke(
    tmp_path, monkeypatch, variable, device_value
):
    make_declared_smoke_repository(tmp_path, "sgetri", "import sys\nsys.exit(0)\n")
    monkeypatch.delenv("NPU_DEVICE_ID", raising=False)
    monkeypatch.delenv("DEVICE_ID", raising=False)
    monkeypatch.setenv(variable, device_value)
    result = run_smoke(tmp_path, "sgetri")
    assert result.returncode == 2, result.stdout + result.stderr
    assert (
        "DEVICE_ID/NPU_DEVICE_ID must be a non-negative decimal integer"
        in result.stderr
    )
    assert not (tmp_path / "build-invocation.txt").exists()


@pytest.mark.parametrize(
    "op",
    [
        "sgetri",
        "sgetri_batched",
        "smatinv_batched",
        "sgeqrf",
        "sorgqr",
        "sormqr",
        "ccgesv",
    ],
)
@pytest.mark.parametrize(
    ("device_environment", "expected_device"),
    [
        ({"NPU_DEVICE_ID": "7", "DEVICE_ID": "3"}, "7"),
        ({"DEVICE_ID": "0"}, ""),
        ({}, ""),
    ],
)
def test_basic_device_selection(
    tmp_path, monkeypatch, op, device_environment, expected_device
):
    make_declared_smoke_repository(tmp_path, op, "import sys\nsys.exit(0)\n")
    monkeypatch.delenv("NPU_DEVICE_ID", raising=False)
    monkeypatch.delenv("DEVICE_ID", raising=False)
    for name, value in device_environment.items():
        monkeypatch.setenv(name, value)
    binary = tmp_path / "build/tests" / op / f"{op}_test"
    binary.parent.mkdir(parents=True)
    binary.write_text('#!/bin/bash\necho "$@" > basic.log\n', encoding="utf-8")
    binary.chmod(0o700)
    result = run_smoke(tmp_path, op)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = (
        expected_device
        if op in {"sgetri", "sgetri_batched", "smatinv_batched", "ccgesv"}
        else ""
    )
    assert (tmp_path / "basic.log").read_text().strip() == expected


def test_cgetrf_selects_complex_panel_regression():
    # The factorization feeds the complex panel regression. CCgesv has its own factorization.
    changed = ["src/cgetrf/cgetrf_host.cpp"]
    available = select_module.discover_ops(ROOT)
    assert select_module.select_ops(changed, available) == (
        ["cgetrf", "cgetri", "cgetri_batched", "complex_solver"],
        "selected",
    )
    assert select_module.select_ops(changed, {"cgetrf"}) == (["cgetrf"], "selected")


def test_ccgesv_follows_no_other_operator_sources():
    """CCgesv has its own LU factorization and back substitution: no change under another operator selects it."""
    available = {"cgetrf", "ccgels", "ccgesv", "cungqr"}
    # path -> operators whose smoke tests must run when the path changes
    consumers = {
        "src/ccgels/arch35/ccgels_internal.h": {"ccgels", "cungqr"},
        "src/cungqr/arch35/cungqr_internal.h": {"ccgels", "cungqr"},
        "src/ccgels/arch35/ccgels_kernel.cpp": {"ccgels", "cungqr"},
        "src/cgetrf/cgetrf_kernel.cpp": {"cgetrf"},
    }
    for path, expected in consumers.items():
        selected, reason = select_module.select_ops([path], available)
        assert reason == "selected" and set(selected) == expected, path
    # Without a CCgesv test directory the mapping falls back to the owning operator.
    fallback = select_module.select_ops(
        ["src/ccgels/arch35/ccgels_kernel.cpp"], {"ccgels"}
    )
    assert fallback == (["ccgels"], "selected")


def test_bidiagonal_shared_sources():
    available = select_module.discover_ops(ROOT)
    br = {"sgebrd", "cgebrd", "sorgbr", "cungbr"}
    svd = {"sgesvda_strided_batched", "cgesvda_strided_batched"}
    for path, expected in [
        ("sgebrd/arch35/bidiagonal_device.h", br | {"gebrd"}),
        ("sgebrd/arch35/bidiagonal_host.h", br | svd | {"gebrd"}),
        ("sgesvda_strided_batched/arch35/gesvda_device.h", svd | {"gebrd"}),
        (
            "sgesvda_strided_batched/arch35/gesvda_workspace.h",
            br | svd | {"gebrd"},
        ),
    ]:
        assert select_module.select_ops(["src/" + path], available) == (
            sorted(expected),
            "selected",
        )
    private_consumers = {
        "sgebrd": {"gebrd", "sgebrd", "sorgbr"},
        "cgebrd": {"cgebrd", "cungbr", "gebrd"},
        "sorgbr": {"gebrd", "sgebrd", "sorgbr"},
        "cungbr": {"cgebrd", "cungbr", "gebrd"},
        "sgesvda_strided_batched": {"gebrd", "sgesvda_strided_batched"},
        "cgesvda_strided_batched": {"cgesvda_strided_batched", "gebrd"},
    }
    for op, expected in private_consumers.items():
        path = f"src/{op}/arch35/{op}_kernel.cpp"
        assert select_module.select_ops([path], available) == (
            sorted(expected),
            "selected",
        )


@pytest.mark.parametrize(
    "op",
    sorted(
        {"gebrd"}
        | {
            "sgebrd",
            "cgebrd",
            "sorgbr",
            "cungbr",
            "sgesvda_strided_batched",
            "cgesvda_strided_batched",
        }
    ),
)
@pytest.mark.parametrize("arch", ["arch22", "arch20", "arch35", "unknown", ""])
def test_bidiagonal_runner_arch_gate(tmp_path, op, arch):
    cache = tmp_path / "CMakeCache.txt"
    cache.write_text(f"SOLVER_TEST_ARCH:INTERNAL={arch}\n" if arch else "")
    # A failing pytest must still fail the supported architecture's smoke job.
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\necho "$@"\nexit 17\n')
    python.chmod(0o755)
    result = subprocess.run(
        [ROOT / "tests" / op / "run_tests.sh", tmp_path],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    if arch == "arch35":
        assert result.returncode == 17
        assert "check_gebrd.py" in result.stdout
        assert (" -k " in result.stdout) == (op != "gebrd")
    elif arch in {"arch22", "arch20"}:
        assert result.returncode == 0
        assert "[SKIP]" in result.stdout
    else:
        assert result.returncode == 1
        assert "SOLVER_TEST_ARCH" in result.stderr


@pytest.mark.parametrize(
    "op,changed_file",
    [
        ("cgetri", "src/cgetri/cgetri_host.cpp"),
        ("cgetri_batched", "src/cgetri_batched/cgetri_batched_host.cpp"),
        ("cmatinv_batched", "src/cmatinv_batched/cmatinv_batched_host.cpp"),
    ],
)
def test_complex_inverse_entries_select_complex_solver(op, changed_file):
    available = select_module.discover_ops(ROOT)
    expected = [op, "complex_solver"]
    if op == "cgetri":
        expected = ["cgetri", "cgetri_batched", "complex_solver"]
    assert select_module.select_ops([changed_file], available) == (
        expected,
        "selected",
    )
    assert select_module.select_ops([changed_file], {op}) == ([op], "selected")
