# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile complex Cholesky Host entry points against a simulated ACL runtime."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
using V = void*; using CV = const void*; using aclError = int; using aclrtStream = V; using aclrtEvent = V;
using aclrtContext = V; constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_HOST_TO_DEVICE = 0;
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
struct aclrtPtrAttributes { struct { int type; long long id; } location; }; OK(aclrtFreeHost, (V p), std::free(p))
int g_info[4]; static int g_infoHost = 0, g_unbound = 0, g_allocs = 0; static size_t g_span = 1 << 20;
static CV g_hostPtr = nullptr;
inline int aclrtPointerGetAttributes(CV p, aclrtPtrAttributes* a) {
    *a = aclrtPtrAttributes{{(g_infoHost && p == g_info) || (g_hostPtr && p == g_hostPtr) ? 1 : ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
    return ACL_SUCCESS; }
OK(aclrtMemGetAddressRange, (V p, V* b, size_t* n), *b = p, *n = g_span) OK(aclrtGetDevice, (int* id), *id = 0)
OK(aclrtGetLastError, (int)) OK(aclrtPeekAtLastError, (int)) inline const char* aclrtGetSocName() { return "Ascend950PR"; }
OK(aclrtMemcpy, (V, size_t, CV, size_t, int)) OK(aclrtMallocHost, (V* p, size_t n), *p = std::malloc(n))
inline int aclrtMemcpyAsync(V d, size_t, CV s, size_t n, int, aclrtStream) { std::memcpy(d, s, n); return ACL_SUCCESS; }
OK(aclrtSynchronizeStream, (aclrtStream)) OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30) OK(aclrtFree, (V p), std::free(p))
inline int aclrtMalloc(void** p, size_t size, int) { ++g_allocs; *p = std::malloc(size); return *p == nullptr; }
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
    static PlatformAscendCManager instance; return &instance; } unsigned GetCoreNumAiv() { return 48; } }; }
"""


def run_entry_scenarios(directory, driver, units, scenario_count):
    compiler = shutil.which("g++") or pytest.skip("g++ required")
    for folder in ("acl", "tiling/platform"):
        (directory / folder).mkdir(parents=True)
    (directory / "acl/acl.h").write_text(ACL_STUB)
    (directory / "tiling/platform/platform_ascendc.h").write_text(
        '#include "acl/acl.h"\n'
    )
    binary = directory / "entries"
    command = [
        compiler,
        "-std=c++17",
        "-x",
        "c++",
        "-o",
        str(binary),
        "-Wl,--unresolved-symbols=ignore-all",
        "-I" + str(directory),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT),
    ]
    for unit in ("utils/aclsolver_scratch.cpp", *units):
        command.extend(["-include", str(ROOT / "src" / unit)])
    subprocess.run([*command, "-"], input=driver, text=True, check=True, timeout=600)
    run = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True, timeout=120
    )
    rows = [
        line.split() for line in run.stdout.splitlines() if line.startswith("RESULT ")
    ]
    results = {int(row[1]): " ".join(row[2:]) for row in rows}
    if len(rows) != scenario_count or len(results) != scenario_count:
        pytest.fail(run.stdout + run.stderr)
    return results
