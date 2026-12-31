# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the actual CMake source selection without an Ascend compiler or device."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBE = """cmake_minimum_required(VERSION 3.16)
project(selection NONE)
set(ARCH_SPECIFIC_DIRS arch35 arch20)
add_subdirectory("${SOLVER_ROOT}/src" src)
file(WRITE "${CMAKE_BINARY_DIR}/sources" "${ALL_SOLVER_SRC_FILES}")
file(WRITE "${CMAKE_BINARY_DIR}/catlass" "${SOLVER_NEEDS_CATLASS}")
file(WRITE "${CMAKE_BINARY_DIR}/configs" "${SOLVER_TARGET_CONFIGS}")
"""


def select(tmp_path, cmake_binary, ops, arch="arch35", tests=True, root=ROOT):
    (tmp_path / "CMakeLists.txt").write_text(PROBE, encoding="utf-8")
    build = tmp_path / "build"
    run = subprocess.run(
        [
            cmake_binary,
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            f"-DSOLVER_ROOT={root}",
            f"-DSOC_ARCH_DIRS={arch}",
            f"-DSOLVER_OPS={ops}",
            f"-DTEST_NAMES={ops}",
            "-DBUILD_TEST=" + ("ON" if tests else "OFF"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    paths = (build / "sources").read_text(encoding="utf-8").split(";")
    assert len(paths) == len(set(paths))
    return {Path(path).relative_to(root / "src").as_posix() for path in paths}


def test_arch_directory_above_checkout_does_not_filter_sources(tmp_path, cmake_binary):
    root = tmp_path / "arch35" / "solver"
    for path in (
        "CMakeLists.txt",
        "sgetrs/sgetrs_host.cpp",
        "utils/aclsolver_auxiliary.cpp",
    ):
        target = root / "src" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "src" / path, target)
    sources = select(tmp_path, cmake_binary, "sgetrs", arch="", root=root)
    assert "sgetrs/sgetrs_host.cpp" in sources
    assert "utils/aclsolver_auxiliary.cpp" in sources


def test_single_operator_excludes_unrelated_kernels(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "sgetrs", arch="")
    assert sources == {
        "sgetrs/sgetrs_host.cpp",
        "sgetrs/sgetrs_kernel.cpp",
        "utils/aclsolver_auxiliary.cpp",
        "utils/aclsolver_logger.cpp",
        "utils/aclsolver_params.cpp",
        "utils/aclsolver_scratch.cpp",
    }


@pytest.mark.parametrize("tests", [False, True])
def test_gesvdj_info_only_builds_host_helpers(tmp_path, cmake_binary, tests):
    sources = select(tmp_path, cmake_binary, "gesvdj_info", tests=tests)
    assert sources == {
        "utils/aclsolver_auxiliary.cpp",
        "utils/aclsolver_logger.cpp",
        "utils/aclsolver_params.cpp",
        "utils/aclsolver_scratch.cpp",
        "utils/gesvdj/aclsolver_gesvdj_info.cpp",
    }
    assert (tmp_path / "build/catlass").read_text(encoding="utf-8") == "OFF"


def test_gesvdj_info_with_another_operator(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "sgetrs;gesvdj_info")
    assert "utils/gesvdj/aclsolver_gesvdj_info.cpp" in sources
    assert "sgetrs/sgetrs_host.cpp" in sources


@pytest.mark.parametrize(
    "ops,expected",
    [
        ("sgetrf", "sgetrf"),
        ("sgetri_batched;sgetri", "sgetrf sgetri sgetri_batched"),
        ("sgetrs;cgetrs", "sgetrs cgetrs"),
        ("cgetri_batched", "cgetrf cgetri cgetri_batched"),
        ("complex_solver", "cgetrf cgetri cgetri_batched cmatinv_batched"),
        ("cungqr", "ccgels cgeqrf cungqr cunmqr"),
        ("complex_qr", "ccgels cgeqrf cungqr cunmqr"),
        ("ccgesv", "ccgesv"),
        ("cpotrf_950", "cpotrf cpotrs cpotri cpotrf_batched cpotrs_batched"),
        ("sgels", "sgels sgeqrf sormqr sorgqr xlarft"),
        ("cholesky", "cholesky cpotrf cpotrs cpotrs_batched"),
    ],
)
def test_selection_includes_link_dependencies(tmp_path, cmake_binary, ops, expected):
    sources = select(tmp_path, cmake_binary, ops)
    assert {path.split("/")[0] for path in sources} == {"utils", *expected.split()}


@pytest.mark.parametrize(
    "ops,expected",
    [
        ("sgetrs", set()),
        ("spotrf", {"cholesky"}),
        ("cpotrs", {"cpotrf"}),
        ("sgetrf", {"sgetrf"}),
        ("sgetri_batched", {"sgetrf", "sgetri"}),
        ("spotrf;cpotri", {"cholesky", "cpotrf"}),
    ],
)
def test_only_selected_operators_load_local_rules(
    tmp_path, cmake_binary, ops, expected
):
    select(tmp_path, cmake_binary, ops, tests=False)
    configs = (tmp_path / "build/configs").read_text(encoding="utf-8").split(";")
    assert len(configs) == len(set(configs))
    assert {Path(path) for path in configs} == {
        ROOT / "src" / op / "CMakeLists.txt" for op in {"utils", *expected}
    }


@pytest.fixture
def solver_tree(tmp_path):
    root = tmp_path / "solver"
    (root / "src").mkdir(parents=True)
    shutil.copyfile(ROOT / "src/CMakeLists.txt", root / "src/CMakeLists.txt")
    return root


def test_local_rules_use_only_the_selected_cmakelists(
    tmp_path, cmake_binary, solver_tree
):
    src = solver_tree / "src"
    for op in ("plain", "custom", "unselected"):
        (src / op).mkdir()
        (src / op / "source.cpp").touch()
    (src / "custom/CMakeLists.txt").touch()
    (src / "custom/cmake").mkdir()
    (src / "custom/cmake/helper.cmake").touch()
    (src / "unselected/CMakeLists.txt").touch()

    sources = select(tmp_path, cmake_binary, "plain;custom", root=solver_tree)
    assert sources == {"plain/source.cpp", "custom/source.cpp"}
    configs = (tmp_path / "build/configs").read_text(encoding="utf-8")
    assert configs == str(src / "custom/CMakeLists.txt")


def test_direct_inverse_only_uses_the_shared_info_kernel(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "cmatinv_batched")
    assert {path.split("/")[0] for path in sources} == {"cmatinv_batched", "utils"}
    assert "cmatinv_batched/cmatinv_batched_kernel.cpp" in sources
    assert "utils/complex_solver_kernel.cpp" in sources
    assert "utils/complex_solver_cube.cpp" not in sources


@pytest.mark.parametrize(
    "ops,expected",
    [
        ("sgetrs", False),
        ("syevj", True),
        ("sgetrs;sygvj", True),
        ("syevj_batched", True),
        ("syevj;syevj_batched;sygvj", True),
        ("", True),
    ],
)
@pytest.mark.parametrize("arch", ["", "arch35"])
def test_jacobi_info_is_shared_only_by_its_solvers(
    tmp_path, cmake_binary, arch, ops, expected
):
    sources = select(tmp_path, cmake_binary, ops, arch=arch, tests=False)
    assert ("utils/jacobi/syevj_info.cpp" in sources) == expected


@pytest.mark.parametrize("arch", ["", "arch20", "arch35"])
def test_cheevj_device_api_is_arch35_only(tmp_path, cmake_binary, arch):
    sources = select(tmp_path, cmake_binary, "cheevj", arch=arch, tests=False)
    assert "cheevj/arch22/cheevj_host.cpp" in sources
    assert ("utils/jacobi/syevj_info.cpp" in sources) == (arch == "arch35")
    assert not any(path.startswith("syevj/") for path in sources)
    device = {path for path in sources if path.startswith("cheevj/arch35/")}
    if arch == "arch35":
        assert device == {
            "cheevj/arch35/cheevj_host.cpp",
            "cheevj/arch35/cheevj_kernel.cpp",
        }
    else:
        assert not device


@pytest.mark.parametrize("arch", ["", "arch20", "arch35"])
@pytest.mark.parametrize("ops", ["cheevj_batched", "cheevj;cheevj_batched"])
def test_cheevj_batched_shares_only_the_arch35_complex_solver(
    tmp_path, cmake_binary, arch, ops
):
    sources = select(tmp_path, cmake_binary, ops, arch=arch, tests=False)
    assert not any(path.startswith(("syevj/", "syevj_batched/")) for path in sources)
    assert ("utils/jacobi/syevj_info.cpp" in sources) == (arch == "arch35")
    compute = {
        path
        for path in sources
        if path.startswith(("cheevj/arch35/", "cheevj_batched/"))
    }
    if arch == "arch35":
        assert compute == {
            "cheevj/arch35/cheevj_host.cpp",
            "cheevj/arch35/cheevj_kernel.cpp",
            "cheevj_batched/arch35/cheevj_batched_host.cpp",
        }
    else:
        assert not compute


@pytest.mark.parametrize("arch", ["", "arch20", "arch35"])
@pytest.mark.parametrize("ops", ["syevj", "syevj_batched", "syevj;syevj_batched"])
def test_syevj_compute_sources_are_arch35_only(tmp_path, cmake_binary, arch, ops):
    sources = select(tmp_path, cmake_binary, ops, arch=arch, tests=False)
    assert "utils/jacobi/syevj_info.cpp" in sources
    compute = {
        path for path in sources if path.startswith(("syevj/", "syevj_batched/"))
    }
    if arch == "arch35":
        expected = {
            "syevj/arch35/ssyevj_host.cpp",
            "syevj/arch35/ssyevj_kernel.cpp",
        }
        if "syevj_batched" in ops:
            expected.add("syevj_batched/arch35/ssyevj_batched_host.cpp")
        assert compute == expected
    else:
        assert not compute


@pytest.mark.parametrize(
    "ops",
    [
        "sgesvdj",
        "cgesvdj",
        "sgesvdj_batched",
        "cgesvdj_batched",
        "syevj",
        "cgesvdj;syevj",
        "sgesvdj;cgesvdj;sgesvdj_batched;cgesvdj_batched",
    ],
)
def test_jacobi_info_families_are_independent(tmp_path, cmake_binary, ops, solver_tree):
    gesvdj_ops = {"sgesvdj", "cgesvdj", "sgesvdj_batched", "cgesvdj_batched"}
    for op in (*gesvdj_ops, "syevj", "utils/jacobi", "utils/gesvdj"):
        directory = solver_tree / "src" / op
        directory.mkdir(parents=True)
        (directory / "source.cpp").touch()
    sources = select(tmp_path, cmake_binary, ops, root=solver_tree)
    selected = set(ops.split(";"))
    assert ("utils/gesvdj/source.cpp" in sources) == bool(selected & gesvdj_ops)
    assert ("utils/jacobi/source.cpp" in sources) == ("syevj" in selected)


@pytest.mark.parametrize(
    "ops,arch,expected",
    [
        ("cmatinv_batched", "arch35", "OFF"),
        ("sgetrs", "arch35", "OFF"),
        ("cgeqrf", "arch35", "OFF"),
        ("sgeqrf", "arch35", "ON"),
        ("cmatinv_batched;cpotrs", "arch35", "ON"),
        ("cholesky", "", "OFF"),
        ("", "arch35", "ON"),
    ],
)
def test_catlass_follows_selected_sources(tmp_path, cmake_binary, ops, arch, expected):
    select(tmp_path, cmake_binary, ops, arch, tests=False)
    assert (tmp_path / "build/catlass").read_text(encoding="utf-8") == expected


def test_get_property_standalone(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "get_property")
    assert sources == {"get_property/get_property.cpp"}
    assert (tmp_path / "build/catlass").read_text(encoding="utf-8") == "OFF"


def test_get_property_with_matrix_operator(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "sgetrs;get_property")
    assert "get_property/get_property.cpp" in sources
    assert "sgetrs/sgetrs_host.cpp" in sources
    assert "utils/aclsolver_auxiliary.cpp" in sources


def test_get_version_standalone(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "get_version")
    assert sources == {"get_version/get_version.cpp"}
    assert (tmp_path / "build/catlass").read_text(encoding="utf-8") == "OFF"


def test_get_version_with_matrix_operator(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "sgetrs;get_version")
    assert "get_version/get_version.cpp" in sources
    assert "sgetrs/sgetrs_host.cpp" in sources
    assert "utils/aclsolver_auxiliary.cpp" in sources


def test_library_only_omits_test_dependencies(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "cgetri", tests=False)
    assert "utils/complex_solver_cube.cpp" in sources
    assert "utils/complex_solver_kernel.cpp" in sources
    assert not any(path.startswith("cgetrf/") for path in sources)


def test_library_only_resolves_complex_qr_cycle(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "cungqr", tests=False)
    assert {path.split("/")[0] for path in sources} == {"utils", "cungqr", "cunmqr"}


def test_non_950_uses_stub_and_legacy_implementation(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "spotrf", arch="")
    assert "cholesky/cholesky_unsupported.cpp" in sources
    assert "spotrf/spotrf_host.cpp" in sources
    assert not any("/arch35/" in path for path in sources)


IRS_APIS = (
    "irs_params_create",
    "irs_params_destroy",
    "irs_params_set_solver_precisions",
    "irs_params_set_refinement_solver",
    "irs_params_set_tol",
    "irs_params_set_tol_inner",
    "irs_params_set_max_iters",
    "irs_params_set_max_iters_inner",
    "irs_params_get_max_iters",
)


@pytest.mark.parametrize(
    "ops,names,expected",
    [
        ("", "get_version", {"get_version"}),
        ("", "irs_params_set_tol", {"irs_params_set_tol"}),
        (
            "irs_params_set_tol;irs_params_set_tol_inner",
            "irs_params_set_tol",
            {"irs_params_set_tol"},
        ),
        (
            "irs_params_create;irs_params_destroy",
            "",
            {"irs_params_create", "irs_params_destroy"},
        ),
        ("", "irs_params_create;irs_params_create", {"irs_params_create"}),
        ("", "", {*IRS_APIS, "get_property", "get_version"}),
    ],
)
def test_irs_test_selection(tmp_path, cmake_binary, ops, names, expected):
    """Exercise the real test registration independently of library source selection."""
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.16)
project(test_selection LANGUAGES CXX)
set(OPS_SOLVER ops_solver)
add_library(ops_solver SHARED IMPORTED)
set_target_properties(ops_solver PROPERTIES IMPORTED_LOCATION "${CMAKE_BINARY_DIR}/libops_solver.so")
include("${SOLVER_ROOT}/cmake/version.cmake")
add_subdirectory("${SOLVER_ROOT}/tests" tests)
get_property(suites DIRECTORY "${SOLVER_ROOT}/tests" PROPERTY SUBDIRECTORIES)
file(WRITE "${CMAKE_BINARY_DIR}/suites" "${suites}")
""",
        encoding="utf-8",
    )
    build = tmp_path / "build"
    subprocess.run(
        [
            cmake_binary,
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            f"-DSOLVER_ROOT={ROOT.as_posix()}",
            "-DBUILD_TEST=ON",
            f"-DSOLVER_OPS={ops}",
            f"-DTEST_NAMES={names}",
        ],
        check=True,
    )
    suites = (build / "suites").read_text(encoding="utf-8").split(";")
    assert {Path(path).name for path in suites} == expected


@pytest.mark.parametrize("op", IRS_APIS)
def test_single_irs_api(tmp_path, cmake_binary, op):
    assert select(tmp_path, cmake_binary, op) == {f"{op}/{op}.cpp"}


def test_irs_multi_selection(tmp_path, cmake_binary):
    ops = ["irs_params_create", "irs_params_set_tol", "irs_params_destroy"]
    sources = select(tmp_path, cmake_binary, ";".join(ops))
    assert sources == {f"{op}/{op}.cpp" for op in ops}


def test_irs_with_matrix_operator(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "sgetrs;irs_params_create")
    assert "sgetrs/sgetrs_host.cpp" in sources
    assert "utils/aclsolver_auxiliary.cpp" in sources
    assert {p for p in sources if p.startswith("irs_params_")} == {
        "irs_params_create/irs_params_create.cpp"
    }


def test_no_selection_builds_all_operators(tmp_path, cmake_binary):
    sources = select(tmp_path, cmake_binary, "")
    assert "utils/gesvdj/aclsolver_gesvdj_info.cpp" in sources
    assert "cheevj/arch22/cheevj_host.cpp" in sources
    assert "sgetri/sgetri_kernel.cpp" in sources
    assert "cholesky/arch35/cholesky_host.cpp" in sources
    assert "utils/complex_solver_kernel.cpp" in sources
    assert {p for p in sources if p.startswith("irs_params_")} == {
        f"{op}/{op}.cpp" for op in IRS_APIS
    }


@pytest.mark.parametrize(
    "op,peer",
    [
        ("sgebrd", "sorgbr"),
        ("cgebrd", "cungbr"),
        ("sorgbr", "sgebrd"),
        ("cungbr", "cgebrd"),
        ("sgesvda_strided_batched", None),
        ("cgesvda_strided_batched", None),
    ],
)
def test_bidiagonal_build_selection(tmp_path, cmake_binary, op, peer):
    library = select(tmp_path, cmake_binary, op, tests=False)
    assert f"{op}/arch35/{op}_kernel.cpp" in library
    assert f"{op}/{op}_unsupported.cpp" not in library
    suite = select(tmp_path, cmake_binary, op)
    if peer:
        kernel = f"{peer}/arch35/{peer}_kernel.cpp"
        assert kernel not in library and kernel in suite
    else:
        assert suite == library
    fallback = select(tmp_path, cmake_binary, op, arch="", tests=False)
    assert f"{op}/{op}_unsupported.cpp" in fallback
    assert not any("/arch35/" in path for path in fallback)
