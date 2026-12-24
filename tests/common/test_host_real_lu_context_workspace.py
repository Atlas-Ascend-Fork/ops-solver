# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for real_lu::ContextWorkspace guard cleanliness."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_HDR = ROOT / "src" / "utils" / "real_lu_runtime.h"

STUB_ACL = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
inline aclrtContext g_ctx = nullptr;
inline aclError g_ctx_ret = ACL_SUCCESS;
inline aclError aclrtGetCurrentContext(aclrtContext* c) {
    *c = g_ctx;
    return g_ctx_ret;
}
inline aclError aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n ? n : 1);
    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}
inline aclError aclrtMallocHost(void** p, size_t n) {
    return aclrtMalloc(p, n, 0);
}
inline aclError aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline aclError aclrtCreateEvent(aclrtEvent* e) {
    *e = reinterpret_cast<void*>(0x1);
    return ACL_SUCCESS;
}
inline aclError aclrtRecordEvent(aclrtEvent, aclrtStream) {
    return ACL_SUCCESS;
}
inline aclError aclrtStreamWaitEvent(aclrtStream, aclrtEvent) {
    return ACL_SUCCESS;
}
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* a) {
    a->location.type = 0;
    return ACL_SUCCESS;
}
inline aclError aclrtMemGetAddressRange(void*, void**, size_t*) {
    return ACL_ERROR_INTERNAL_ERROR;
}
"""

DRIVER = r"""#include <cassert>
#include "real_lu_runtime.h"
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = h ? static_cast<_aclsolver_handle*>(h)->stream : nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    _real_lu_workspace* cache = nullptr;
    int dummyCtx = 1;
    g_ctx = &dummyCtx;
    g_ctx_ret = ACL_SUCCESS;
    assert(real_lu::ContextWorkspace(nullptr, cache) ==
           ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);

    _aclsolver_handle handle;
    g_ctx = nullptr;
    assert(real_lu::ContextWorkspace(&handle, cache) ==
           ACLSOLVER_STATUS_NOT_INITIALIZED);

    g_ctx = &dummyCtx;
    g_ctx_ret = ACL_ERROR_INTERNAL_ERROR;
    assert(real_lu::ContextWorkspace(&handle, cache) ==
           ACLSOLVER_STATUS_NOT_INITIALIZED);

    g_ctx_ret = ACL_SUCCESS;
    assert(real_lu::ContextWorkspace(&handle, cache) ==
           ACLSOLVER_STATUS_SUCCESS);
    assert(cache != nullptr && cache->context == &dummyCtx);

    // Metadata on a failed ContextWorkspace keeps cache == nullptr:
    // Sync must reject with INVALID_VALUE instead of writing the retained
    // staging slots through a null cache pointer (#1193), and the
    // destructor must not touch the null cache on the freeHost failure
    // branch (#1196).
    {
        real_lu::Metadata dead(nullptr, 64);
        assert(dead.ready != ACLSOLVER_STATUS_SUCCESS);
        assert(dead.data == nullptr);
        assert(dead.Sync(ACL_SUCCESS) == ACLSOLVER_STATUS_INVALID_VALUE);
    }
    return 0;
}
"""


def test_context_workspace_has_single_null_handle_check():
    """Verify ContextWorkspace does not retain duplicate dead handle checks."""
    text = RUNTIME_HDR.read_text(encoding="utf-8")
    match = re.search(
        r"^inline aclsolverStatus_t ContextWorkspace\([^;{]*\)\s*\{(.*?)^\}",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match is not None, "ContextWorkspace definition not found"
    body = match.group(1)
    assert body.count("if (handle == nullptr)") == 1
    assert "ACLSOLVER_STATUS_HANDLE_IS_NULLPTR" in body


def test_metadata_null_cache_guards():
    """Metadata 判空守卫：Sync 空 cache 返回 INVALID_VALUE，析构滞留槽写入前判空（#1193/#1196）。"""
    text = RUNTIME_HDR.read_text(encoding="utf-8")
    sync_match = re.search(
        r"aclsolverStatus_t Sync\(aclError copy, void \*flags = nullptr\)\s*\{(.*?)^\s{4}\}",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert sync_match is not None, "Metadata::Sync definition not found"
    assert "if (cache == nullptr)" in sync_match.group(1)
    dtor_match = re.search(
        r"~Metadata\(\)\s*\{(.*?)^\s{4}\}", text, re.MULTILINE | re.DOTALL
    )
    assert dtor_match is not None, "Metadata destructor not found"
    assert "cache != nullptr" in dtor_match.group(1)


def test_context_workspace_compiled_execution(tmp_path):
    """Compile real_lu_runtime.h onto minimal stubs and verify ContextWorkspace."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for ContextWorkspace Host tests")
    stubs = tmp_path / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(STUB_ACL, encoding="utf-8")
    out = tmp_path / "ctx_ws_test"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-x",
        "c++",
        "-o",
        str(out),
        "-I" + str(stubs),
        "-I" + str(ROOT / "include"),
        "-iquote",
        str(ROOT / "src" / "utils"),
        "-",
    ]
    subprocess.run(cmd, input=DRIVER, text=True, check=True)
    subprocess.run([out], check=True)
