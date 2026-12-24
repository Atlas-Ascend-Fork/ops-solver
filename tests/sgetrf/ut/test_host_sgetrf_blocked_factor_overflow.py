# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: BlockedFactorLegacy and BlockedFactor widen m before +7."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

ACL_STUB = r"""#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
using aclrtStream = void*;
using aclrtContext = void*;
using aclrtEvent = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
struct aclrtMemLocation { int type; };
struct aclrtPtrAttributes { aclrtMemLocation location; };
inline aclError aclrtGetCurrentContext(aclrtContext* c) { *c = nullptr; return 0; }
inline aclError aclrtMalloc(void**, size_t, int) { return 0; }
inline aclError aclrtMallocHost(void**, size_t) { return 0; }
inline aclError aclrtFree(void*) { return 0; }
inline aclError aclrtFreeHost(void*) { return 0; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return 0; }
inline aclError aclrtCreateEvent(aclrtEvent*) { return 0; }
inline aclError aclrtRecordEvent(aclrtEvent, aclrtStream) { return 0; }
inline aclError aclrtStreamWaitEvent(aclrtStream, aclrtEvent) { return 0; }
inline aclError aclrtGetLastError(int) { return 0; }
inline aclError aclrtPeekAtLastError(int) { return 0; }
inline aclError aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* a) {
    a->location.type = 0;
    return ACL_SUCCESS;
}
inline aclError aclrtMemGetAddressRange(void*, void**, size_t*) {
    return ACL_ERROR_INTERNAL_ERROR;
}
"""

DRIVER = r"""#include <cassert>
#include <climits>
#include "src/utils/real_lu_runtime.h"

aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* s) {
    *s = nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}

int main() {
    for (int delta = 0; delta <= 6; ++delta) {
        const int m = INT_MAX - delta;
        assert(real_lu::BlockedFactorLegacy(m, 64));
        assert(real_lu::BlockedFactor(m, 64));
    }
#if defined(REAL_LU_REGISTER_LAYOUT_950)
    assert(real_lu::BlockedFactor(INT_MAX, 16));
    assert(real_lu::BlockedFactor(INT_MAX - 6, 8));
#endif
    assert(!real_lu::BlockedFactorLegacy(64, 63));
    assert(!real_lu::BlockedFactorLegacy(64, 64));
    return 0;
}
"""


def _compile_and_run(compiler, inc_dir, drv_path, exe_path, extra_defs):
    """Compile driver with UBSan when available and execute."""
    base = [
        compiler,
        "-std=c++17",
        "-O2",
        *extra_defs,
        "-I" + str(inc_dir),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
        str(drv_path),
        "-o",
        str(exe_path),
    ]
    ubsan = ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    try:
        subprocess.run(base + ubsan, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError:
        subprocess.run(base, check=True)
    subprocess.run([str(exe_path)], check=True)


def test_blocked_factor_avoids_signed_overflow(tmp_path):
    """Verify BlockedFactorLegacy and BlockedFactor stay safe near INT_MAX."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for real_lu blocked factor overflow test")
    inc = tmp_path / "inc"
    (inc / "acl").mkdir(parents=True)
    (inc / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    drv = tmp_path / "driver.cpp"
    drv.write_text(DRIVER, encoding="utf-8")
    _compile_and_run(compiler, inc, drv, tmp_path / "legacy_bin", [])
    _compile_and_run(
        compiler,
        inc,
        drv,
        tmp_path / "arch950_bin",
        ["-DREAL_LU_REGISTER_LAYOUT_950"],
    )
