# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

""".pre-commit-config.yaml 与 tests/README.md 的一致性守卫（issue #762）。

#653（hook 漏挂已合入测试、README hook 列为「—」）与 #699（files 正则漏 cgetri，
只改该脚本时 hook 被跳过）两次靠人工审计才发现；这里把一致性规则固化为回归。
"""

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / ".pre-commit-config.yaml"
README = ROOT / "tests" / "README.md"
SKIP_DIRS = {
    ".git",
    "__pycache__",
    "build",
    "build_out",
    ".pytest_cache",
    ".ruff_cache",
}


def _hooks():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return [hook for repo in config.get("repos", []) for hook in repo.get("hooks", [])]


def _repo_files():
    files = []
    for directory, subdirs, names in os.walk(ROOT):
        subdirs[:] = [name for name in subdirs if name not in SKIP_DIRS]
        files.extend(Path(directory) / name for name in names)
    return files


def _readme_rows():
    rows = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\| (tests/[\w/]+/test_host_\w+\.py) \|(.*)\|$", line)
        if match:
            rows[match.group(1)] = match.group(2)
    return rows


def _host_tests():
    return sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").rglob("test_host_*.py")
    )


def test_hook_entry_files_exist():
    missing = []
    for hook in _hooks():
        for token in hook.get("entry", "").split():
            token = token.strip("'\"")
            if token.endswith(".py") and "/" in token and not (ROOT / token).exists():
                missing.append((hook["id"], token))
    assert not missing, f"hook entry 引用的文件不存在：{missing}"


def test_hook_files_regex_matches_at_least_one_file():
    repo_files = _repo_files()
    stale = []
    for hook in _hooks():
        pattern = hook.get("files")
        if pattern and not any(
            re.search(pattern, path.relative_to(ROOT).as_posix()) for path in repo_files
        ):
            stale.append((hook["id"], pattern))
    assert not stale, f"hook files 正则匹配不到任何文件（锚漂移）：{stale}"


def test_every_host_test_has_readme_row():
    rows = _readme_rows()
    missing = [name for name in _host_tests() if name not in rows]
    assert not missing, f"tests/README.md 缺少登记行：{missing}"


def test_readme_hook_ids_exist_in_config():
    ids = {hook["id"] for hook in _hooks()}
    readme = README.read_text(encoding="utf-8")
    dangling = []
    for line in readme.splitlines():
        if not line.startswith("| tests/"):
            continue
        for candidate in re.findall(r"\b([a-z][a-z0-9-]*-tests?)\b", line):
            if candidate not in ids:
                dangling.append(candidate)
    assert not dangling, (
        f"README 引用的 hook id 在 .pre-commit-config.yaml 中不存在：{sorted(set(dangling))}"
    )


def test_every_host_test_runs_under_a_hook_or_is_declared_unhooked():
    rows = _readme_rows()
    entries = " ".join(hook.get("entry", "") for hook in _hooks())
    unhooked_undeclared = [
        name
        for name in _host_tests()
        if name not in entries and "未挂接" not in rows.get(name, "")
    ]
    assert not unhooked_undeclared, (
        f"以下测试既未被任何 hook 运行，README 也未标注「未挂接」：{unhooked_undeclared}"
    )


def test_readme_full_run_covers_non_test_host_suites():
    # 全量命令若按 test_host_*.py 过滤，会漏掉 5 个同样纯 Host、已挂 pre-commit 的校验套件
    # 共 21 项（tests/cholesky/test_data_verify.py 等不按 test_host_*.py 命名）；唯一需要
    # torch_npu 设备环境的 pytest 套件必须显式排除，不能靠文件名过滤顺带排除。
    commands = [
        line
        for line in README.read_text(encoding="utf-8").splitlines()
        if line.startswith("env -u LD_LIBRARY_PATH python3 -m pytest")
    ]
    assert len(commands) == 1, f"README 应恰有一条全量命令，实际：{commands}"
    command = commands[0]
    assert "python_files=" not in command, (
        "README 全量命令不得按 python_files 过滤，否则会漏跑非 test_host_*.py 的 Host 套件："
        + command
    )
    assert "--ignore=tests/cholesky/test_runtime_failures.py" in command, (
        "README 全量命令须显式排除唯一需要 torch_npu 的 pytest 套件：" + command
    )


def test_readme_count_hook_anchors_every_script_it_counts():
    # cholesky_lapack_residual 的 add_test 命令行引用的每个 .py 都被用例计数测试消费，
    # 必须被 cholesky-readme-count-tests 的 files 匹配，否则改动这些脚本不会触发计数守卫
    cmake = (ROOT / "tests" / "cholesky" / "CMakeLists.txt").read_text(encoding="utf-8")
    block = re.search(
        r"add_test\(NAME cholesky_lapack_residual\b.*?COMMAND(.*?)\)", cmake, re.S
    )
    assert block, "CMakeLists 缺少 cholesky_lapack_residual 的 add_test 命令"
    patterns = []
    for hook in _hooks():
        if hook["id"] == "cholesky-readme-count-tests":
            patterns.append(hook["files"])
    assert len(patterns) == 1, "cholesky-readme-count-tests hook 缺失或重复"
    pattern = patterns[0]
    for name in re.findall(r"(\w+\.py)", block.group(1)):
        assert re.search(pattern, "tests/cholesky/" + name), (
            f"改动 {name} 不会触发 cholesky-readme-count-tests"
        )


def test_readme_count_anchor_guard_runs_when_cholesky_cmake_changes():
    # 上一条用例读取 tests/cholesky/CMakeLists.txt：只改这个文件时，必须有运行本文件的
    # hook 被触发，否则往 add_test 里追加一个未锚定的脚本时，提交门禁不会运行这条守卫
    path = "tests/cholesky/CMakeLists.txt"
    runners = []
    for hook in _hooks():
        if "test_host_pre_commit_hooks.py" in hook.get("entry", ""):
            runners.append(hook)
    assert runners, "没有 hook 运行 tests/common/test_host_pre_commit_hooks.py"
    triggering = []
    for hook in runners:
        if hook.get("files") and re.search(hook["files"], path):
            triggering.append(hook["id"])
    assert triggering, (
        f"改动 {path} 不会触发任何运行 test_host_pre_commit_hooks.py 的 hook"
    )


# 运行测试的 hook → 该测试以字符串字面量引用的 src/ 源文件所在测试
HOOKS_GUARDING_QUOTED_SOURCES = (
    ("doc-line-references-tests", "tests/common/test_host_doc_line_references.py"),
    ("getrf-verify-gemm-tests", "tests/utils/test_host_getrf_verify_gemm.py"),
)


def _quoted_source_paths(test):
    """Return the repo-relative src/ paths a test file spells out as quoted literals."""
    text = (ROOT / test).read_text(encoding="utf-8")
    paths = []
    for path in re.findall(r'"(src/[^"\\\s]+)"', text):
        if "{op}" not in path:
            paths.append(path)
            continue
        # f-string 模板（如 src/{op}/arch35/{op}_host.cpp）不是字面路径：{op} 只会取本文件里写成引号字面量（单/双引号）的名字，
        # 逐个展开成实际存在的文件再核对；一个都没展开出来时必须报错，否则守卫会空过
        expanded_paths = []
        for name in sorted(set(re.findall(r'["\'](\w+)["\']', text))):
            expanded = path.replace("{op}", name)
            if (ROOT / expanded).is_file():
                expanded_paths.append(expanded)
        assert expanded_paths, (
            f"{path} 未按引号字面量展开出任何实际文件，守卫无法核对它的触发锚"
        )
        paths.extend(expanded_paths)
    segments = re.findall(r'"src" / "(\w+)" / "([\w.]+)"', text)
    for folder, name in segments:
        paths.append("src/" + folder + "/" + name)
    return sorted(set(paths))


def test_hooks_anchor_every_quoted_source_their_tests_consume():
    # 这两个测试分别按「文件:行号」引用、在 Host 整文件编译 src/sgetrf、sgetri 的 *_host.cpp；
    # hook 的 files 必须匹配这些源文件，否则只改它们时守卫不会在提交期运行
    missed = []
    for hook_id, test in HOOKS_GUARDING_QUOTED_SOURCES:
        patterns = []
        for hook in _hooks():
            if hook["id"] == hook_id:
                patterns.append(hook["files"])
        assert len(patterns) == 1, f"{hook_id} hook 缺失或重复"
        paths = _quoted_source_paths(test)
        assert paths, f"{test} 不再以字符串字面量引用 src/ 源文件，请同步本测试"
        for path in paths:
            if not re.search(patterns[0], path):
                missed.append(f"改动 {path} 不会触发 {hook_id}")
    assert not missed, missed


def test_getrs_hook_anchors_the_test_programs_it_builds():
    # test_host_getrs_cleanup.py 在 Host 上编译 tests/{sgetrs,cgetrs} 下的 *_test.cpp，
    # 二者都包含 tests/utils/test_utils.h；hook 的 files 必须匹配这些源文件，
    # 否则只改它们时该守卫不会在提交期运行
    hook_id = "getrs-cleanup-host-tests"
    patterns = []
    for hook in _hooks():
        if hook["id"] == hook_id:
            patterns.append(hook["files"])
    assert len(patterns) == 1, f"{hook_id} hook 缺失或重复"
    sources = (
        "tests/sgetrs/sgetrs_test.cpp",
        "tests/cgetrs/cgetrs_test.cpp",
        "tests/utils/test_utils.h",
    )
    missed = []
    for path in sources:
        if not re.search(patterns[0], path):
            missed.append(f"改动 {path} 不会触发 {hook_id}")
    assert not missed, missed


def test_env_fallback_hook_anchors_the_catlass_fetch_cmake_it_includes():
    # test_host_cmake_test_env_fallback.py 在探针工程里 include 仓库的
    # cmake/third_party/catlass-fetch.cmake 与 tests/complex_qr/adapter.cmake；
    # hook 的 files 必须匹配这些文件，否则只改它们时该守卫不会在提交期运行
    hook_id = "test-cmake-env-fallback-tests"
    patterns = []
    for hook in _hooks():
        if hook["id"] == hook_id:
            patterns.append(hook["files"])
    assert len(patterns) == 1, f"{hook_id} hook 缺失或重复"
    for path in (
        "cmake/third_party/catlass-fetch.cmake",
        "tests/complex_qr/adapter.cmake",
    ):
        assert re.search(patterns[0], path), f"{path} 改动不会触发 {hook_id}"


def test_hooks_anchor_all_non_src_and_batched_real_lu_sources():
    # getrf-verify-gemm-tests 执行 scripts/generate_real_lu_fixed_vf.py，
    # cholesky-vector-blocks-tests 编译 sgetri_batched / smatinv_batched Host 入口及 real_lu_common.h，
    # 对应 hook 的 files 必须匹配这些被守卫的源文件。
    expected = (
        ("getrf-verify-gemm-tests", ("scripts/generate_real_lu_fixed_vf.py",)),
        (
            "cholesky-vector-blocks-tests",
            (
                "src/sgetri_batched/sgetri_batched_host.cpp",
                "src/smatinv_batched/smatinv_batched_host.cpp",
                "src/utils/real_lu_common.h",
            ),
        ),
    )
    missed = []
    for hook_id, paths in expected:
        patterns = [hook["files"] for hook in _hooks() if hook["id"] == hook_id]
        assert len(patterns) == 1, f"{hook_id} hook 缺失或重复"
        for path in paths:
            if not re.search(patterns[0], path):
                missed.append(f"改动 {path} 不会触发 {hook_id}")
    assert not missed, missed


def test_cpack_hook_makeself_pin_matches_fetch_cmake():
    """cpack hook 内嵌的 makeself URL/SHA256 须与 cmake 定义一致。"""
    fetch = (ROOT / "cmake" / "third_party" / "makeself-fetch.cmake").read_text(
        encoding="utf-8"
    )
    url = re.search(r'set\(MAKESELF_URL "([^"]+)"\)', fetch)
    digest = re.search(r"URL_HASH SHA256=([0-9a-f]{64})", fetch)
    assert url and digest, "makeself-fetch.cmake 缺少 URL / URL_HASH"
    entries = []
    for hook in _hooks():
        if hook["id"] == "cpack-run-registration-tests":
            entries.append(hook["entry"])
    assert len(entries) == 1
    assert 'u="' + url.group(1) + '"' in entries[0], (
        "cpack hook 的 makeself URL 与 cmake 定义不一致"
    )
    assert digest.group(1) in entries[0], (
        "cpack hook 的 makeself SHA256 与 cmake 定义不一致"
    )


def test_config_hook_anchors_the_readme_and_its_registered_sources():
    # README 登记行写明本 hook 由 tests/README.md 触发：只改登记行（新增测试、改 hook id）时，
    # 一致性守卫必须在提交期运行；本文件与守卫用例读取的另外两个测试文件同样要触发
    hook_id = "pre-commit-config-tests"
    patterns = []
    for hook in _hooks():
        if hook["id"] == hook_id:
            patterns.append(hook["files"])
    assert len(patterns) == 1, f"{hook_id} hook 缺失或重复"
    sources = (
        ".pre-commit-config.yaml",
        "cmake/third_party/makeself-fetch.cmake",
        "tests/README.md",
        "tests/common/test_host_pre_commit_hooks.py",
        "tests/common/test_host_doc_line_references.py",
        "tests/utils/test_host_getrf_verify_gemm.py",
    )
    missed = []
    for path in sources:
        if not re.search(patterns[0], path):
            missed.append(f"改动 {path} 不会触发 {hook_id}")
    assert not missed, missed


def test_config_hook_anchors_the_tests_its_quoted_source_guard_reads():
    # 上面的守卫按 HOOKS_GUARDING_QUOTED_SOURCES 读取这两个测试文件；只改它们（例如新增被引用的源文件）时，
    # 运行本文件的 hook 也必须触发，否则漏锚只能靠人工发现
    hook_id = "pre-commit-config-tests"
    patterns = []
    for hook in _hooks():
        if hook["id"] == hook_id:
            patterns.append(hook["files"])
    assert len(patterns) == 1, f"{hook_id} hook 缺失或重复"
    missed = []
    for _, test in HOOKS_GUARDING_QUOTED_SOURCES:
        if not re.search(patterns[0], test):
            missed.append(f"改动 {test} 不会触发 {hook_id}")
    assert not missed, missed


# 守卫某份文档的测试 → 运行它的 hook 与该测试读取的文件（文档及其说明的行为来源）
README_GUARDING_HOOKS = (
    (
        "complex-qr-readme-build-type-tests",
        "tests/complex_qr/ut/test_host_complex_qr_readme_build_type.py",
        ("CMakeLists.txt", "tests/complex_qr/README.md"),
    ),
    (
        "cgeqrf-readme-run-behavior-tests",
        "tests/cgeqrf/ut/test_host_cgeqrf_readme_run_behavior.py",
        ("build.sh", "tests/cgeqrf/README.md", "tests/cgeqrf/run_tests.sh"),
    ),
)


def test_readme_guard_hooks_anchor_the_documents_they_guard():
    # hook 的 files 必须匹配这些文件与测试自身，否则文档被改回旧说明、行为来源变了
    # 而文档未同步（或只改测试）时，守卫不会在提交期运行
    missed = []
    for hook_id, test, documents in README_GUARDING_HOOKS:
        patterns = []
        entries = []
        for hook in _hooks():
            if hook["id"] == hook_id:
                patterns.append(hook["files"])
                entries.append(hook.get("entry", ""))
        assert len(patterns) == 1, f"{hook_id} hook 缺失或重复"
        assert test in entries[0], f"{hook_id} 的 entry 未运行 {test}"
        for path in documents + (test,):
            if not re.search(patterns[0], path):
                missed.append(f"改动 {path} 不会触发 {hook_id}")
    assert not missed, missed


# 1efa9bd4 把 Host 测试与夹具挪进 ut/ 后，两个 hook 的 files 仍留着迁移前的死分支
# （sgels-accuracy-verdict-host-tests 与 complex-solver-range-host-tests 各一处；
# 那两行已 242/232 列，就地修改会形成超 120 列的新增行而被 CodeCheck 拦截，!882 教训），
# 于是只改这些测试或其夹具时，运行对应测试的 hook 都不会被触发。窄锚点 hook 补齐锚点，
# 本用例固化该行为：每个被迁移的输入都必须被某个运行其测试的 hook 锚定。
UT_MIGRATION_ANCHOR_CASES = (
    (
        "tests/sgels/ut/test_host_sgels_accuracy_verdict.py",
        "tests/sgels/ut/sgels_accuracy/acl/acl.h",
    ),
    (
        "tests/complex_solver/ut/test_host_complex_divide_range.py",
        "tests/complex_solver/ut/test_host_complex_divide_range.py",
    ),
    (
        "tests/complex_solver/ut/test_host_complex_divide_range.py",
        "tests/complex_solver/ut/complex_divide_range.cpp",
    ),
    (
        "tests/complex_solver/ut/test_host_complex_pivot_range.py",
        "tests/complex_solver/ut/test_host_complex_pivot_range.py",
    ),
    (
        "tests/complex_solver/ut/test_host_complex_pivot_range.py",
        "tests/complex_solver/ut/complex_pivot_range.cpp",
    ),
)


def test_ut_migration_inputs_are_anchored_by_a_hook_running_their_test():
    missed = []
    for test, path in UT_MIGRATION_ANCHOR_CASES:
        runners = []
        for hook in _hooks():
            if test in hook.get("entry", ""):
                runners.append(hook)
        assert runners, f"没有 hook 运行 {test}"
        anchored = False
        for hook in runners:
            if hook.get("files") and re.search(hook["files"], path):
                anchored = True
        if not anchored:
            missed.append(f"改动 {path} 不会触发任何运行 {test} 的 hook")
    assert not missed, missed


def test_every_host_test_is_anchored_by_a_hook_running_it():
    # 约定：运行某测试的 hook 必须在 files 里锚定该测试自身路径，否则只改这个测试时
    # 没有 hook 会复跑它（pre-commit-config-tests 虽锚定全部 test_host_*.py，但它运行
    # 的是守卫套件本身）。ut/ 迁移留下的两处死分支与 complex-solver-verdict-finiteness-tests
    # 从未生效的 ut/ 分支（$ 锚下匹配不到任何文件）都曾造成这类缺口，本用例固化约定。
    unanchored = []
    for name in _host_tests():
        runners = []
        for hook in _hooks():
            if name in hook.get("entry", ""):
                runners.append(hook)
        if not runners:
            continue
        anchored = False
        for hook in runners:
            if hook.get("files") and re.search(hook["files"], name):
                anchored = True
        if not anchored:
            unanchored.append(name)
    assert not unanchored, (
        f"以下测试未被任何运行它的 hook 锚定（只改测试自身不会复跑）：{unanchored}"
    )
