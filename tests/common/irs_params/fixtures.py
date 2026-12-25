# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the production IRS parameter functions without a CANN runtime."""

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="session")
def irs_host_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("irs_params")
    acl = folder / "acl"
    acl.mkdir()
    (acl / "acl_rt.h").write_text(
        "#pragma once\ntypedef int aclError;\ntypedef void* aclrtStream;\n",
        encoding="utf-8",
    )
    (acl / "acl.h").write_text(
        """#pragma once
#include "acl_rt.h"
#define ACLSOLVER_IRS_MOCK_ACL
using aclrtContext = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 2;
constexpr int ACL_MEM_LOCATION_TYPE_UNREGISTERED = 3;
struct aclrtPtrAttributes { struct { int type; } location; };
inline int contextToken;
struct MockAcl {
    int calls = 0;
    aclError contextStatus = ACL_SUCCESS;
    aclrtContext context = &contextToken;
    const char* soc = "Ascend950PR";
    aclError pointerStatus = ACL_SUCCESS;
    int location = ACL_MEM_LOCATION_TYPE_HOST;
};
inline MockAcl mockAcl;
inline aclError aclrtGetCurrentContext(aclrtContext* context)
{
    ++mockAcl.calls;
    *context = mockAcl.context;
    return mockAcl.contextStatus;
}
inline const char* aclrtGetSocName()
{
    ++mockAcl.calls;
    return mockAcl.soc;
}
inline aclError aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* attributes)
{
    ++mockAcl.calls;
    attributes->location.type = mockAcl.location;
    return mockAcl.pointerStatus;
}
""",
        encoding="utf-8",
    )
    return folder


@pytest.fixture
def check_irs_signature(irs_host_dir, tmp_path):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("C compiler required")

    def check(api, arguments):
        probe = tmp_path / "probe.c"
        probe.write_text(
            '#include "cann_ops_solver.h"\n'
            "typedef aclsolverDnIRSParams_t Params;\n"
            f"aclsolverStatus_t (*query)({arguments}) = {api};\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                compiler,
                "-std=c11",
                "-Werror",
                f"-I{irs_host_dir}",
                f"-I{ROOT / 'include'}",
                "-c",
                str(probe),
                "-o",
                str(tmp_path / "probe.o"),
            ],
            check=True,
        )

    return check


@pytest.fixture(scope="session")
def irs_compiler(irs_host_dir):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler required")
    return [
        compiler,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{irs_host_dir}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src'}",
        f"-I{Path(__file__).resolve().parent}",
    ]


# Extra real APIs used by each case, in addition to its own entry point and
# the shared driver's Create/Destroy calls. Do not pull in other cases' dependencies.
CASE_DEPENDENCIES = {
    "destroy": ("set_max_iters", "get_max_iters"),
    "set_tol": ("set_solver_precisions",),
    "set_tol_inner": ("set_solver_precisions",),
    "set_max_iters": ("set_max_iters_inner", "get_max_iters"),
    "set_max_iters_inner": ("set_max_iters",),
    "get_max_iters": ("set_max_iters", "set_max_iters_inner"),
}


@pytest.fixture(scope="session")
def irs_compile(irs_compiler, irs_host_dir):
    @lru_cache(maxsize=None)
    def compile_source(source, ascend950):
        build = irs_host_dir / ("ascend950" if ascend950 else "unsupported")
        build.mkdir(exist_ok=True)
        defines = ["-DOPS_SOLVER_IRS_ASCEND950=1"] if ascend950 else []
        obj = build / (source.stem + ".o")
        subprocess.run([*irs_compiler, *defines, "-c", source, "-o", obj], check=True)
        return obj

    return compile_source


@pytest.fixture(scope="module")
def irs_link_case(request, irs_compiler, irs_host_dir, irs_compile):
    op_dir = Path(request.module.__file__).resolve().parents[1]
    source = op_dir / f"{op_dir.name}_test.cpp"
    case = irs_host_dir / (source.stem + ".o")
    subprocess.run([*irs_compiler, "-c", source, "-o", case], check=True)

    api = op_dir.name.partition("irs_params_")[2]
    required = {"create", "destroy", api, *CASE_DEPENDENCIES.get(api, ())}
    sources = [Path(__file__).with_name("irs_params_test_main.cpp")]
    for name in sorted(required):
        op = f"irs_params_{name}"
        sources.append(ROOT / "src" / op / f"{op}.cpp")

    def link(ascend950):
        objects = [irs_compile(path, ascend950) for path in sources]
        binary = objects[0].parent / (case.stem + (".exe" if os.name == "nt" else ""))
        subprocess.run([irs_compiler[0], *objects, case, "-o", binary], check=True)
        return binary

    return link


@pytest.fixture(scope="module")
def irs_binary(irs_link_case):
    return irs_link_case(ascend950=True)


@pytest.fixture(scope="module")
def irs_unsupported_binary(irs_link_case):
    return irs_link_case(ascend950=False)


@pytest.fixture(
    params=["context_error", "context_null", "soc_null", "soc_empty", "soc_unsupported"]
)
def irs_environment(request):
    return request.param
