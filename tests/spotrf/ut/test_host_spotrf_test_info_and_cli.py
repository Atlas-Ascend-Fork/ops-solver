# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile tests/spotrf/spotrf_test.cpp on Host and check INFO status and uplo validation."""

import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests/spotrf/spotrf_test.cpp"

ACL_STUB_HEADER = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <new>

using aclError = int;
using aclrtStream = void*;
enum aclrtMemcpyKind { ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1 };
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_ERROR_INVALID_PARAM = 1;
constexpr int ACL_ERROR_BAD_ALLOC = 2;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
struct aclFloat16 {
    unsigned short val;
};

inline float aclFloat16ToFloat(aclFloat16 value) { return static_cast<float>(value.val); }
inline const char* aclGetRecentErrMsg() { return nullptr; }
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
inline int aclInit(const char*) { return ACL_SUCCESS; }
inline int aclFinalize() { return ACL_SUCCESS; }
inline int aclrtSetDevice(int) { return ACL_SUCCESS; }
inline int aclrtResetDevice(int) { return ACL_SUCCESS; }
inline int aclrtCreateStream(aclrtStream* stream) {
    static int token = 0;
    *stream = &token;
    return ACL_SUCCESS;
}
inline int aclrtDestroyStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtMallocHost(void** ptr, size_t size) {
    if (ptr == nullptr || size == 0) return ACL_ERROR_INVALID_PARAM;
    *ptr = new (std::nothrow) char[size]();
    return *ptr == nullptr ? ACL_ERROR_BAD_ALLOC : ACL_SUCCESS;
}
inline int aclrtFreeHost(void* ptr) {
    delete[] static_cast<char*>(ptr);
    return ACL_SUCCESS;
}
inline int aclrtMalloc(void** ptr, size_t size, int) { return aclrtMallocHost(ptr, size == 0 ? 1 : size); }
inline int aclrtFree(void* ptr) { return aclrtFreeHost(ptr); }
inline int aclrtMemcpy(void*, size_t, const void*, size_t, int) { return ACL_SUCCESS; }
inline int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
"""

STUB_IMPL = r"""
#include "cann_ops_solver.h"
#include <cstdlib>
#include <cstring>

struct StubHandle { bool bound = false; };

aclsolverStatus_t aclsolverCreate(aclsolverHandle_t* handle) {
    *handle = new StubHandle{false};
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle) {
    delete static_cast<StubHandle*>(handle);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t handle, aclrtStream stream) {
    if (handle == nullptr || stream == nullptr) return ACLSOLVER_STATUS_INVALID_VALUE;
    static_cast<StubHandle*>(handle)->bound = true;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSpotrf(aclsolverHandle_t handle, aclsolverFillMode_t, int, float*, int,
                                  float*, int, int*) {
    if (handle == nullptr || !static_cast<StubHandle*>(handle)->bound) {
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}
aclError aclsolverSpotrf(aclsolverHandle_t handle, const char, const int64_t m, const int64_t n,
                         float*, const int64_t, int32_t* info) {
    if (handle == nullptr || !static_cast<StubHandle*>(handle)->bound) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (m <= 0 || n <= 0) {
        if (info != nullptr) *info = -1;
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    const char* mode = std::getenv("SPOTRF_STUB_INFO");
    if (mode != nullptr && std::strcmp(mode, "unwritten") == 0) {
        return ACL_SUCCESS;
    }
    if (info != nullptr) {
        *info = mode == nullptr ? 0 : std::atoi(mode);
    }
    return ACL_SUCCESS;
}
"""


def _write_stub_file(root: Path, rel_path: str, content: str) -> None:
    """Create parent directories and write a C++ stub file for the probe build."""
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build_spotrf_binary(tmp_path: Path) -> Path:
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert compiler is not None, "a C++17 host compiler is required"

    _write_stub_file(tmp_path, "acl/acl.h", ACL_STUB_HEADER)
    _write_stub_file(tmp_path, "kernel_tiling/kernel_tiling.h", "#pragma once\n")
    _write_stub_file(tmp_path, "tiling/platform/platform_ascendc.h", "#pragma once\n")
    stub_cpp = tmp_path / "stub.cpp"
    stub_cpp.write_text(STUB_IMPL, encoding="utf-8")

    # Copy spotrf_test.cpp alongside relative tests/utils/test_utils.h include resolution.
    copied_src = tmp_path / "spotrf_test.cpp"
    text = (
        SOURCE.read_text(encoding="utf-8")
        .replace(
            '"../utils/test_utils.h"',
            f'"{(ROOT / "tests/utils/test_utils.h").as_posix()}"',
        )
        .replace(
            '"../utils/acl_runtime_guard.h"',
            f'"{(ROOT / "tests/utils/acl_runtime_guard.h").as_posix()}"',
        )
    )
    copied_src.write_text(text, encoding="utf-8")

    binary = tmp_path / "spotrf_test_host"
    compile_cmd = [compiler, "-std=c++17"]
    if sys.platform == "win32":
        compat_hdr = tmp_path / "win32_compat.h"
        compat_hdr.write_text(
            "#pragma once\n#include <direct.h>\n#include <io.h>\n#define mkdir(p, m) _mkdir(p)\n",
            encoding="utf-8",
        )
        compile_cmd.extend(["-include", str(compat_hdr)])
    compile_cmd.extend(
        [
            "-I",
            str(tmp_path),
            "-I",
            str(ROOT / "include"),
            str(copied_src),
            str(stub_cpp),
            "-o",
            str(binary),
        ]
    )
    compiled = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    return binary


def prepare_input(tmp_path: Path, n: int = 4) -> tuple[Path, Path]:
    in_dir = tmp_path / "tests/spotrf/assets/data/input"
    out_dir = tmp_path / "tests/spotrf/assets/data/output"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    values = [float(i + 1) for i in range(n * n)]
    (in_dir / "A_gm.bin").write_bytes(struct.pack(f"<{n * n}f", *values))
    return out_dir / "A_gm.bin", in_dir / "A_gm.bin"


def test_spotrf_rejects_nonzero_info_and_preserves_unwritten_zero(tmp_path):
    binary = build_spotrf_binary(tmp_path)
    out_file, _ = prepare_input(tmp_path, n=4)

    for info_mode in ("2", "-3"):
        if out_file.exists():
            out_file.unlink()
        run = subprocess.run(
            [str(binary), "0", "4", "4", "L"],
            cwd=tmp_path,
            env={**os.environ, "SPOTRF_STUB_INFO": info_mode},
            capture_output=True,
            text=True,
            check=False,
        )
        output = run.stdout + run.stderr
        assert run.returncode != 0, (
            f"info={info_mode} unexpectedly succeeded:\n{output}"
        )
        assert not out_file.exists(), f"info={info_mode} wrote invalid A_gm.bin"

    # A2/A3 aclsolverSpotrf preserves caller-initialized *info=0 without writing; must succeed cleanly.
    if out_file.exists():
        out_file.unlink()
    run = subprocess.run(
        [str(binary), "0", "4", "4", "L"],
        cwd=tmp_path,
        env={**os.environ, "SPOTRF_STUB_INFO": "unwritten"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert out_file.is_file() and out_file.stat().st_size == 4 * 4 * 4


def test_spotrf_uplo_and_extra_arg_validation(tmp_path):
    binary = build_spotrf_binary(tmp_path)
    out_file, _ = prepare_input(tmp_path, n=4)

    for bad_args in (
        ["0", "4", "4", "Lower"],
        ["0", "4", "4", "Upper"],
        ["0", "4", "4", "L2"],
        ["0", "4", "4", "U "],
        ["0", "4", "4", ""],
        ["0", "4", "4", "L", "extra"],
    ):
        run = subprocess.run(
            [str(binary), *bad_args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode != 0, f"invalid args {bad_args!r} should be rejected"


def test_spotrf_valid_uplo_and_large_buffer(tmp_path):
    binary = build_spotrf_binary(tmp_path)
    out_file, _ = prepare_input(tmp_path, n=4)

    # Verify > 4 MiB allocation (n=1025 => ~4.2 MiB) succeeds cleanly without artificial stub cap.
    in_dir = tmp_path / "tests/spotrf/assets/data/input"
    if out_file.exists():
        out_file.unlink()
    (in_dir / "A_gm.bin").write_bytes(bytes(1025 * 1025 * 4))
    large_run = subprocess.run(
        [str(binary), "0", "1025", "1025", "L"],
        cwd=tmp_path,
        env={**os.environ, "SPOTRF_STUB_INFO": "0"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert large_run.returncode == 0, large_run.stdout + large_run.stderr
    assert out_file.is_file() and out_file.stat().st_size == 1025 * 1025 * 4
    prepare_input(tmp_path, n=4)

    for good_uplo in ("L", "U"):
        if out_file.exists():
            out_file.unlink()
        run = subprocess.run(
            [str(binary), "0", "4", "4", good_uplo],
            cwd=tmp_path,
            env={**os.environ, "SPOTRF_STUB_INFO": "0"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        assert out_file.is_file() and out_file.stat().st_size == 4 * 4 * 4
