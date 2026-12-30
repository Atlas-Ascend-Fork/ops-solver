#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Select operator builds and device smoke tests from changed paths."""

import argparse
import logging
import sys
from pathlib import Path, PurePosixPath
from typing import List, Set, Tuple

CI_SELFTEST_OP = "spotrf"
# Each consumer depends on changes anywhere under the listed source directories.
SOURCE_PREFIXES_BY_CONSUMER = {
    # Sgels queries and executes both QR stages in its solve path.
    "sgels": ("src/sgeqrf/", "src/sormqr/"),
    # Sormqr's file cases use Sorgqr to construct the explicit reference Q.
    "sormqr": ("src/sorgqr/",),
    # The complex_solver regression suite calls aclsolverCgetrf, aclsolverCgetri,
    # aclsolverCgetri_bufferSize, aclsolverCgetriBatched, and aclsolverCmatinvBatched.
    "complex_solver": (
        "src/cgetrf/",
        "src/cgetri/",
        "src/cgetri_batched/",
        "src/cmatinv_batched/",
    ),
    # The batched eigensolver shares the Host tiling code and device kernels.
    "syevj_batched": ("src/syevj/",),
    # The dedicated 950 fixture suite exercises the arch35 Cpotrf implementation.
    "cpotrf_950": ("src/cpotrf/arch35/",),
}
COMPLEX_QR_OPS = {"cgeqrf", "cungqr", "cunmqr", "ccgels"}
# Cross-operator includes in the arch35 complex QR sources.
COMPLEX_QR_CONSUMERS = {
    "src/cgeqrf/arch35/cgeqrf_internal.h": {"ccgels"},
    "src/cungqr/arch35/cungqr_internal.h": {"ccgels", "cunmqr"},
    "src/cunmqr/arch35/complex_qr_algorithms.h": {"ccgels", "cgeqrf", "cungqr"},
    "src/cunmqr/arch35/complex_qr_matmul.h": {"ccgels", "cgeqrf", "cungqr"},
    "src/cunmqr/arch35/complex_qr_panel_simd.h": {"cgeqrf"},
    "src/cunmqr/arch35/cunmqr_apply_helpers.h": {"cgeqrf"},
    "src/cunmqr/arch35/cunmqr_internal.h": {"ccgels", "cungqr"},
    "src/cunmqr/arch35/cunmqr_launch.h": {"ccgels", "cgeqrf", "cungqr"},
    "src/ccgels/arch35/ccgels_internal.h": {"ccgels"},
}
# Shared arch35 kernels live under cpotrf, including the solve and inverse paths.
CHOLESKY_SOLVE_OPS = {"cpotri", "cpotrs", "cpotrs_batched"}
CHOLESKY_SHARED_OPS = CHOLESKY_SOLVE_OPS | {"cpotrf_batched"}
CHOLESKY_CONSUMERS = {
    "src/cpotrf/arch35/cpotrf.cpp": {"cpotri"},
    "src/cpotrf/arch35/cholesky_device.h": CHOLESKY_SHARED_OPS,
    "src/cpotrf/arch35/cholesky_kernels.cpp": CHOLESKY_SHARED_OPS,
    "src/cpotrf/arch35/cholesky_schur.cpp": CHOLESKY_SHARED_OPS,
    "src/cpotrf/arch35/cholesky_native.cpp": CHOLESKY_SOLVE_OPS,
    "src/cpotrf/arch35/cholesky_factor.cpp": {"cpotrf_batched"},
    "src/cpotrf/arch35/cholesky_panel.cpp": {"cpotrf_batched"},
}
# Shared cgetri kernels are called by cgetri_batched and exercised by complex_solver.
CGETRI_SHARED_OPS = {"cgetri_batched", "complex_solver"}
CGETRI_KERNEL_SOURCES = {
    "src/cgetri/cgetri_kernel.cpp",
    "src/cgetri/cgetri_blocked_kernel.cpp",
}
BIDIAGONAL_OPS = {"sgebrd", "cgebrd", "sorgbr", "cungbr"}
GESVDA_OPS = {"sgesvda_strided_batched", "cgesvda_strided_batched"}
GESVDJ_OPS = {"sgesvdj", "cgesvdj", "sgesvdj_batched", "cgesvdj_batched"}
GESVDJ_SHARED_HEADERS = {
    "src/sgesvdj/arch35/gesvdj_host.h",
    "src/sgesvdj/arch35/gesvdj_launch.h",
    "src/sgesvdj/arch35/gesvdj_kernel.inc",
    "src/sgesvdj/arch35/gesvdj_device.h",
    "src/sgesvdj/arch35/gesvdj_parallel.h",
    "src/sgesvdj/arch35/gesvdj_finish.h",
    "src/sgesvdj/arch35/gesvdj_grid.h",
    "src/sgesvdj/arch35/gesvdj_tall.h",
    "src/sgesvdj/arch35/gesvdj_scalar.h",
}
REAL_QR_MIX_OPS = {"sgels", "sgeqrf", "sorgqr", "sormqr", "xlarft"}
# The five MIX kernels include mix_common.hpp and its three local headers.
REAL_QR_MIX_HEADERS = {
    "src/sgeqrf/kernel/mix_common.hpp",
    "src/sgeqrf/kernel/householder.hpp",
    "src/sgeqrf/kernel/larfb_plan.hpp",
    "src/sgeqrf/kernel/t_rowparallel.hpp",
}
# These test-only headers are included by the real LU inverse smoke binaries.
SHARED_REAL_LU_TEST_HEADERS = {
    "tests/sgetrf/real_lu_adapter_impl.h",
    "tests/sgetrf/real_lu_adapter_types.h",
    "tests/sgetrf/real_lu_test_common.h",
    "tests/sgetrf/real_lu_test_impl.h",
    "tests/sgetrf/solver_adapter.h",
}
REAL_LU_INVERSE_TEST_OPS = {"sgetri", "sgetri_batched", "smatinv_batched"}
COMMON_TEST_PREFIXES = ("tests/utils/", "tests/common/")
BUILD_SYSTEM_FILES = {"build.sh", "CMakeLists.txt", "tests/CMakeLists.txt"}
BUILD_SYSTEM_PREFIXES = ("cmake/", "include/")
HARMLESS_PREFIXES = ("docs/",)
HARMLESS_SUFFIXES = (".md",)


def discover_ops(root: Path) -> Set[str]:
    test_root = root / "tests"
    return {
        path.parent.name
        for path in test_root.glob("*/CMakeLists.txt")
        if path.parent.name not in {"utils", "common"}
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
    changed = _mapping_ops(paths) - {"utils", "common"}
    unknown = sorted(changed - available)
    if unknown:
        raise ValueError(
            f"no test CMakeLists.txt for changed operators: {', '.join(unknown)}"
        )
    return changed


def _add_source_consumers(
    paths: List[str], available: Set[str], selected: Set[str]
) -> None:
    for consumer in SOURCE_PREFIXES_BY_CONSUMER.keys() & available:
        prefixes = SOURCE_PREFIXES_BY_CONSUMER[consumer]
        if any(path.startswith(prefixes) for path in paths):
            selected.add(consumer)
    changed = set(paths)
    for consumers in (COMPLEX_QR_CONSUMERS, CHOLESKY_CONSUMERS):
        for source in consumers.keys() & changed:
            selected.update(consumers[source] & available)
    if (
        "src/sgesvdj/arch35/gesvdj_device.h" in paths
        or "src/sgesvdj/arch35/gesvdj_scalar.h" in paths
        or "src/sgebrd/arch35/bidiagonal_host.h" in paths
    ):
        selected.update((BIDIAGONAL_OPS | GESVDA_OPS) & available)
    if "src/sgebrd/arch35/bidiagonal_device.h" in paths:
        selected.update(BIDIAGONAL_OPS & available)
    if (
        "src/sgesvda_strided_batched/arch35/gesvda_workspace.h" in paths
        or "src/sgesvda_strided_batched/arch35/gesvda_device.h" in paths
        or "src/sgesvdj/arch35/gesvdj_parallel.h" in paths
    ):
        selected.update(GESVDA_OPS & available)
    if GESVDJ_SHARED_HEADERS.intersection(paths):
        selected.update(GESVDJ_OPS & available)
    if REAL_QR_MIX_HEADERS.intersection(paths):
        selected.update(REAL_QR_MIX_OPS & available)
    if CGETRI_KERNEL_SOURCES.intersection(paths):
        selected.update(CGETRI_SHARED_OPS & available)


def select_ops(
    paths: List[str],
    available: Set[str],
    *,
    changed_only: bool = False,
) -> Tuple[List[str], str]:
    """Return sorted tests and a stable reason: selected, all or none."""
    normalized = {_normalize_path(path) for path in paths}
    paths = sorted(path for path in normalized if path and not _is_harmless(path))
    if not paths:
        return [], "none"

    if changed_only:
        changed = sorted(_direct_ops(paths, available))
        return changed, "selected" if changed else "none"

    if any(path.startswith(("src/utils/",) + COMMON_TEST_PREFIXES) for path in paths):
        return sorted(available), "all"
    selected = _direct_ops(paths, available)
    _add_source_consumers(paths, available, selected)
    if SHARED_REAL_LU_TEST_HEADERS.intersection(paths):
        selected.update(REAL_LU_INVERSE_TEST_OPS & available)
    if any(
        path in BUILD_SYSTEM_FILES or path.startswith(BUILD_SYSTEM_PREFIXES)
        for path in paths
    ):
        # Public API changes affect every implementation; keep the full smoke set bounded by its deadlines.
        return sorted(available), "all"
    needs_full_smoke = False
    for path in paths:
        if path.startswith(("tests/complex_qr/", "tests/complex_solver/")):
            selected.update(
                (COMPLEX_QR_OPS | {"complex_qr", "complex_solver"}) & available
            )
        if path.startswith((".gitcode/workflows/", "scripts/ci/")):
            if CI_SELFTEST_OP not in available:
                raise ValueError(
                    f"CI self-test operator is unavailable: {CI_SELFTEST_OP}"
                )
            selected.add(CI_SELFTEST_OP)
        elif not _mapping_ops([path]) & available:
            needs_full_smoke = True
    if needs_full_smoke:
        return sorted(available), "all"
    if selected:
        return sorted(selected & available), "selected"
    # Run all smoke tests for unrecognized paths that could affect execution.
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
        selected, reason = select_ops(
            paths, discover_ops(args.root), changed_only=args.changed_only
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"[ERROR] {error}\n")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.info("reason=%s", reason)
    logging.info("ops=%s", ",".join(selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
