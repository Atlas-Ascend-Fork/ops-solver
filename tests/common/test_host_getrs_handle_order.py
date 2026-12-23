# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: sgetrs/cgetrs check handle and stream before ValidatePivots."""

import shutil
import subprocess
from pathlib import Path

import pytest

from test_host_getrs_cleanup import ACL_STUB

ROOT = Path(__file__).resolve().parents[2]

DRIVER = r"""#include <cassert>
#include "src/OPERATOR/OPERATOR_host.cpp"
static int g_kernels = 0, g_token = 0;
static aclError g_stream_ret = ACL_SUCCESS;
static aclrtStream g_stream_out = &g_token;
void OPERATOR_kernel_do(int, int, int, int, int, int, uint8_t*, uint8_t*,
                        uint8_t*, uint8_t*, uint8_t*, uint8_t*COMPLEX_ARG,
                        uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(
    aclsolverHandle_t, aclrtStream* s) {
    *s = g_stream_out;
    return static_cast<aclsolverStatus_t>(g_stream_ret);
}
int main() {
    static VALUE_TYPE g_a[64], g_b[64];
    int32_t ipiv[2] = {0, 1};
    int32_t info = -99;
    const int before = allocations;

    assert(API(nullptr, 0, 2, 1, g_a, 2, ipiv, g_b, 2, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(info == -99 && allocations == before && g_kernels == 0);

    g_stream_ret = ACL_SUCCESS;
    g_stream_out = nullptr;
    assert(API(&g_token, 0, 2, 1, g_a, 2, ipiv, g_b, 2, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(info == -99 && allocations == before && g_kernels == 0);

    g_stream_ret = 107;
    g_stream_out = &g_token;
    assert(API(&g_token, 0, 2, 1, g_a, 2, ipiv, g_b, 2, &info) == 107);
    assert(info == -99 && allocations == before && g_kernels == 0);

    g_stream_ret = ACL_SUCCESS;
    g_stream_out = &g_token;
    assert(API(&g_token, 0, 2, 1, g_a, 2, ipiv, g_b, 2, &info) ==
           ACL_ERROR_INVALID_PARAM);
    assert(info == -4 && allocations == before && g_kernels == 0);
    return 0;
}
"""

PLATFORM_STUB = (
    "#pragma once\n"
    "namespace platform_ascendc { struct PlatformAscendCManager {\n"
    "static PlatformAscendCManager* GetInstance() {\n"
    "static PlatformAscendCManager i; return &i; }\n"
    "unsigned GetCoreNumAic() { return 2; } }; }\n"
)

FLAVOURS = {
    "sgetrs": ("float", ""),
    "cgetrs": ("aclFloatComplex", ", uint8_t*"),
}


@pytest.mark.parametrize("op", ["sgetrs", "cgetrs"])
def test_getrs_handle_and_stream_precede_arg_checks(tmp_path, op):
    """Ensure handle and stream validation precede ValidatePivots info writes."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for getrs handle order tests")
    stubs = tmp_path / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "tiling" / "platform").mkdir(parents=True)
    (stubs / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    (stubs / "acl" / "acl_rt.h").write_text('#include "acl.h"\n', encoding="utf-8")
    (stubs / "securec.h").write_text("#pragma once\n", encoding="utf-8")
    (stubs / "tiling" / "platform" / "platform_ascendc.h").write_text(
        PLATFORM_STUB, encoding="utf-8"
    )
    val_type, cplx_arg = FLAVOURS[op]
    code = (
        DRIVER.replace("OPERATOR", op)
        .replace("API", "aclsolver" + op.capitalize())
        .replace("VALUE_TYPE", val_type)
        .replace("COMPLEX_ARG", cplx_arg)
    )
    (stubs / "driver.cpp").write_text(code, encoding="utf-8")
    exe = stubs / "handle_order_bin"
    cmd = [
        compiler, "-std=c++17", "-I" + str(stubs),
        "-I" + str(ROOT / "include"), "-I" + str(ROOT),
        str(stubs / "driver.cpp"), "-o", str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
