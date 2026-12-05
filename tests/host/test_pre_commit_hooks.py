# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

""".pre-commit-config.yaml 与 tests/host README 的一致性守卫（issue #762）。

#653（hook 漏挂已合入测试、README hook 列为「—」）与 #699（files 正则漏 cgetri，
只改该脚本时 hook 被跳过）两次靠人工审计才发现；这里把一致性规则固化为回归。
"""

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / ".pre-commit-config.yaml"
README = ROOT / "tests" / "host" / "README.md"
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
        match = re.match(r"^\| (test_[a-z0-9_]+\.py) \|(.*)\|$", line)
        if match:
            rows[match.group(1)] = match.group(2)
    return rows


def _host_tests():
    return sorted(path.name for path in (ROOT / "tests" / "host").glob("test_*.py"))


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
    assert not missing, f"tests/host/README.md 缺少登记行：{missing}"


def test_readme_hook_ids_exist_in_config():
    ids = {hook["id"] for hook in _hooks()}
    readme = README.read_text(encoding="utf-8")
    dangling = []
    for line in readme.splitlines():
        if not line.startswith("| test_"):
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


def test_readme_count_hook_anchors_every_script_it_counts():
    # cholesky_lapack_residual 的 add_test 命令行引用的每个 .py 都被用例计数测试消费，
    # 必须被 cholesky-readme-count-tests 的 files 匹配，否则改动这些脚本不会触发计数守卫
    cmake = (ROOT / "test" / "cholesky" / "CMakeLists.txt").read_text(encoding="utf-8")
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
        assert re.search(pattern, "test/cholesky/" + name), (
            f"改动 {name} 不会触发 cholesky-readme-count-tests"
        )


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
