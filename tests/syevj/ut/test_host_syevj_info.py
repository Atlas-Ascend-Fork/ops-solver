# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("flags", [(), ("-DNDEBUG",)], ids=["default", "ndebug"])
def test_syevj_info(tmp_path, compile_and_run, flags):
    """Exercise the Jacobi parameter object and solver handle without an NPU."""
    compiler = shutil.which("g++") or pytest.skip("Host C++17 compiler required")
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(
        """#pragma once
#include "tests/common/cli_acl_stub.h"
#include "tests/common/acl_device_pointer_stub.h"
using aclrtContext = void*;
using aclrtEvent = void*;
inline int aclrtGetCurrentContext(aclrtContext* ctx) {
    static int token;
    *ctx = &token;
    return ACL_SUCCESS;
}
inline int aclrtSetCurrentContext(aclrtContext) { return ACL_SUCCESS; }
inline int aclrtSynchronizeDevice() { return ACL_SUCCESS; }
inline int aclrtSynchronizeEvent(aclrtEvent) { return ACL_SUCCESS; }
inline int aclrtDestroyEvent(aclrtEvent) { return ACL_SUCCESS; }
""",
        encoding="utf-8",
    )
    compile_and_run(
        tmp_path / "syevj_info_test",
        compiler,
        "-std=c++17",
        *flags,
        f"-I{tmp_path}",
        f"-I{ROOT}",
        f"-I{ROOT / 'include'}",
        str(ROOT / "src/utils/jacobi/syevj_info.cpp"),
        str(ROOT / "src/utils/aclsolver_auxiliary.cpp"),
        str(ROOT / "src/utils/aclsolver_scratch.cpp"),
        str(Path(__file__).with_name("syevj_info_test.cpp")),
    )
