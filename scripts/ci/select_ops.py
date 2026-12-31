#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Select a small, relevant set of device smoke tests from changed paths.

Operators are discovered from tests/<op>/CMakeLists.txt. Cross-operator header
dependencies are discovered from the repository include graph, and shared
implementation dependencies come from the build dependency declarations in
src/CMakeLists.txt (deps_* / test_deps_*). In changed_only mode (used by the
compile-only gate), only operators directly changed under src/<op>/ or
tests/<op>/ are returned without consumer expansion or full fallback.

Unknown src/<op> or tests/<op> directories and invalid build dependency
declarations fail the configuration instead of silently skipping coverage.
Paths outside any known operator that are not recognized by the path rules
still fall back to the full smoke set.
"""

import argparse
import logging
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Set, Tuple

CI_SELFTEST_OP = "spotrf"
COMMON_TEST_PREFIXES = ("tests/utils/", "tests/common/")
BUILD_SYSTEM_FILES = {"build.sh", "CMakeLists.txt", "tests/CMakeLists.txt"}
BUILD_SYSTEM_PREFIXES = ("cmake/", "include/")
HARMLESS_PREFIXES = ("docs/",)
HARMLESS_SUFFIXES = (".md",)
IGNORED_OPERATORS = {"utils", "common"}
INCLUDE_SUFFIXES = {".h", ".hpp", ".cpp", ".cc", ".c", ".inc", ".cuh", ".asc"}
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
CMAKE_SET_RE = re.compile(r"^\s*set\((\w+)\s+([^)]*)\)\s*$")
CMAKE_VAR_RE = re.compile(r"\$\{(\w+)\}")
SIMPLE_CMAKE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_${}]+$")

_INCLUDE_GRAPH_CACHE: Dict[str, Dict[str, Set[str]]] = {}
_CMAKE_DEP_CACHE: Dict[str, Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]] = {}


def discover_ops(root: Path) -> Set[str]:
    test_root = root / "tests"
    return {
        path.parent.name
        for path in test_root.glob("*/CMakeLists.txt")
        if path.parent.name not in IGNORED_OPERATORS
    }


def _mapping_ops(paths: List[str]) -> Set[str]:
    result = set()
    for path in paths:
        parts = PurePosixPath(path).parts
        if len(parts) > 2 and parts[0] in {"src", "tests"}:
            result.add(parts[1])
    return result


def _normalize_path(path: str) -> str:
    path = path.strip()
    while path.startswith("./"):
        path = path[2:]
    return path


def _is_harmless(path: str) -> bool:
    """Recognized documentation-only paths that cannot affect device tests."""
    return path.startswith(HARMLESS_PREFIXES) or path.endswith(HARMLESS_SUFFIXES)


def _direct_ops(paths: List[str], available: Set[str]) -> Set[str]:
    """Operators edited in this PR, without smoke consumers or global fallbacks."""
    changed = _mapping_ops(paths) - IGNORED_OPERATORS
    unknown = sorted(changed - available)
    if unknown:
        raise ValueError(
            f"no test CMakeLists.txt for changed operators: {', '.join(unknown)}"
        )
    return changed


def _provider_parts(path: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    parts = PurePosixPath(path).parts
    if len(parts) < 3 or parts[0] not in {"src", "tests"}:
        return None, None, None
    return parts[0], parts[1], PurePosixPath(*parts[2:]).as_posix()


def _cmake_set_values(root: Path) -> Dict[str, Set[str]]:
    cmake_path = root / "src" / "CMakeLists.txt"
    if not cmake_path.is_file():
        return {}
    variables: Dict[str, Set[str]] = {}
    for line in cmake_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.split("#", 1)[0].strip()
        match = CMAKE_SET_RE.match(line)
        if not match:
            continue
        name, raw_value = match.groups()
        tokens = raw_value.split()
        if not tokens or not all(
            SIMPLE_CMAKE_TOKEN_RE.match(token) for token in tokens
        ):
            continue
        if (
            name.startswith(("deps_", "test_deps_"))
            or name == "complex_cholesky"
            or name.startswith("SOLVER_")
        ):
            variables.setdefault(name, set()).update(tokens)
    return variables


def _resolve_cmake_token(
    token: str, variables: Dict[str, Set[str]], stack: Set[str]
) -> Set[str]:
    if "${" not in token:
        return {token}
    match = CMAKE_VAR_RE.fullmatch(token)
    if not match:
        raise ValueError(f"unsupported CMake dependency token: {token}")
    variable = match.group(1)
    if variable in stack or variable not in variables:
        raise ValueError(f"unresolved CMake dependency variable: {variable}")
    resolved: Set[str] = set()
    for value in variables[variable]:
        resolved.update(_resolve_cmake_token(value, variables, stack | {variable}))
    return resolved


def _cmake_dependencies(root: Path) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    key = str(root.resolve())
    if key in _CMAKE_DEP_CACHE:
        return _CMAKE_DEP_CACHE[key]
    variables = _cmake_set_values(root)
    deps: Dict[str, Set[str]] = {}
    test_deps: Dict[str, Set[str]] = {}
    for name, tokens in variables.items():
        values: Set[str] = set()
        for token in tokens:
            values.update(_resolve_cmake_token(token, variables, set()))
        if name.startswith("deps_"):
            deps[name[5:]] = values
        elif name.startswith("test_deps_"):
            test_deps[name[10:]] = values
    result = (deps, test_deps)
    _CMAKE_DEP_CACHE[key] = result
    return result


def _reverse_source_dependencies(
    root: Path, available: Set[str]
) -> Dict[str, Set[str]]:
    deps, test_deps = _cmake_dependencies(root)
    reverse: Dict[str, Set[str]] = {}
    for test in available:
        pending = [test, *test_deps.get(test, set())]
        visited: Set[str] = set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            reverse.setdefault(node, set()).add(test)
            pending.extend(deps.get(node, set()))
    return reverse


def _include_search_roots(root: Path) -> List[Path]:
    roots = [
        root,
        root / "src",
        root / "tests",
        root / "include",
        root / "src" / "utils",
        root / "tests" / "utils",
        root / "tests" / "common",
        root / "tests" / "common" / "irs_params",
    ]
    tests_root = root / "tests"
    if tests_root.is_dir():
        roots.extend(
            sorted(path for path in tests_root.rglob("include") if path.is_dir())
        )
    return roots


def _resolve_include(
    root: Path, source: Path, name: str, search_roots: List[Path]
) -> Optional[str]:
    for candidate in [source.parent / name, *(item / name for item in search_roots)]:
        try:
            if candidate.is_file():
                return candidate.resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            continue
    return None


def _record_includes(
    root: Path, source: Path, search_roots: List[Path], reverse: Dict[str, Set[str]]
) -> None:
    try:
        text = source.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return
    including = source.relative_to(root).as_posix()
    for name in INCLUDE_RE.findall(text):
        target = _resolve_include(root, source, name, search_roots)
        if target is not None:
            reverse.setdefault(target, set()).add(including)


def _include_graph(root: Path) -> Dict[str, Set[str]]:
    root_key = str(root.resolve())
    if root_key in _INCLUDE_GRAPH_CACHE:
        return _INCLUDE_GRAPH_CACHE[root_key]
    resolved_root = root.resolve()
    search_roots = _include_search_roots(resolved_root)
    reverse: Dict[str, Set[str]] = {}
    for location in ("src", "tests"):
        base = resolved_root / location
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in INCLUDE_SUFFIXES:
                _record_includes(resolved_root, path, search_roots, reverse)
    _INCLUDE_GRAPH_CACHE[root_key] = reverse
    return reverse


def _add_include_consumers(
    root: Path, changed_paths: List[str], available: Set[str], selected: Set[str]
) -> None:
    reverse = _include_graph(root)
    pending = list(changed_paths)
    visited = set(changed_paths)
    while pending:
        current = pending.pop()
        for including in reverse.get(current, set()):
            provider_root, provider, _ = _provider_parts(including)
            if provider_root is not None and provider in available:
                selected.add(provider)
            if including not in visited and including in reverse:
                visited.add(including)
                pending.append(including)


def _apply_changed_path(
    path: str,
    root: Path,
    available: Set[str],
    selected: Set[str],
    unknown: Set[str],
    reverse_deps: Dict[str, Set[str]],
) -> bool:
    if path.startswith((".gitcode/workflows/", "scripts/ci/")):
        if CI_SELFTEST_OP not in available:
            raise ValueError(f"CI self-test operator is unavailable: {CI_SELFTEST_OP}")
        selected.add(CI_SELFTEST_OP)
        return False
    parts = PurePosixPath(path).parts
    owner = parts[1] if len(parts) > 2 and parts[0] in {"src", "tests"} else None
    if owner is not None:
        if owner in available:
            selected.add(owner)
        elif owner not in IGNORED_OPERATORS and not reverse_deps.get(owner):
            unknown.add(owner)
    if owner is not None and path.startswith("src/"):
        selected.update(
            test for test in reverse_deps.get(owner, set()) if test in available
        )
    if owner is not None and owner not in available and owner not in IGNORED_OPERATORS:
        return False
    return not (_mapping_ops([path]) & available)


def select_ops(
    paths: List[str],
    available: Set[str],
    *,
    changed_only: bool = False,
    root: Optional[Path] = None,
) -> Tuple[List[str], str]:
    """Return sorted tests and a stable reason: selected, all or none."""
    root = Path(__file__).resolve().parents[2] if root is None else root
    normalized = {_normalize_path(path) for path in paths}
    paths = sorted(path for path in normalized if path and not _is_harmless(path))
    if not paths:
        return [], "none"
    if changed_only:
        changed = sorted(_direct_ops(paths, available))
        return changed, "selected" if changed else "none"
    if any(path.startswith(("src/utils/",) + COMMON_TEST_PREFIXES) for path in paths):
        return sorted(available), "all"
    selected: Set[str] = set()
    unknown: Set[str] = set()
    needs_full_smoke = False
    reverse_deps = _reverse_source_dependencies(root, available)
    for path in paths:
        if _apply_changed_path(path, root, available, selected, unknown, reverse_deps):
            needs_full_smoke = True
    if unknown:
        raise ValueError(
            f"no test CMakeLists.txt for changed operators: {', '.join(sorted(unknown))}"
        )
    if any(
        path in BUILD_SYSTEM_FILES or path.startswith(BUILD_SYSTEM_PREFIXES)
        for path in paths
    ):
        return sorted(available), "all"
    _add_include_consumers(root, paths, available, selected)
    if needs_full_smoke:
        return sorted(available), "all"
    if selected:
        return sorted(selected & available), "selected"
    return sorted(available), "all"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "filelist", type=Path, help="one repository-relative path per line"
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--changed-only",
        action="store_true",
        help="select only operators directly changed under src/ or tests/ for compilation",
    )
    args = parser.parse_args()
    try:
        paths = args.filelist.read_text(encoding="utf-8-sig").splitlines()
        if not any(path.strip() for path in paths):
            parser.exit(2, f"[ERROR] PR changed-file list is empty: {args.filelist}\n")
        available = discover_ops(args.root)
        selected, reason = select_ops(
            paths,
            available,
            changed_only=args.changed_only,
            root=args.root,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"[ERROR] {error}\n")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.info("reason=%s", reason)
    logging.info("ops=%s", ",".join(selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
