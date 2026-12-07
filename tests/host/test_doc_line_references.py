# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""docs/zh 返回值表中的源码行号引用守卫（issue #763）。"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# (文档, 源文件, 引用首行, 期望子串)：子串须出现在引用行 ±TOLERANCE 行内，
# 源码插入/删除导致引用漂移超出容差即红，提示维护者同步文档。
REFERENCES = [
    (
        "docs/zh/cgetrf.md",
        "src/utils/complex_solver_host.h",
        88,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetrf.md",
        "src/utils/complex_solver_host.h",
        95,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetrf.md",
        "src/utils/complex_solver_host.h",
        116,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetri.md",
        "src/utils/complex_solver_host.h",
        88,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetri.md",
        "src/utils/complex_solver_host.h",
        116,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    ("docs/zh/cgetri.md", "src/utils/complex_solver_host.h", 141, "CompleteGetri"),
    (
        "docs/zh/cgetri_batched.md",
        "src/utils/complex_solver_host.h",
        88,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetri_batched.md",
        "src/utils/complex_solver_host.h",
        116,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetri_batched.md",
        "src/utils/complex_solver_host.h",
        293,
        "aclrtMemcpyAsync",
    ),
    (
        "docs/zh/cmatinv_batched.md",
        "src/utils/complex_solver_host.h",
        88,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cmatinv_batched.md",
        "src/utils/complex_solver_host.h",
        116,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cmatinv_batched.md",
        "src/utils/complex_solver_host.h",
        293,
        "aclrtMemcpyAsync",
    ),
    (
        "docs/zh/sgels.md",
        "src/sgels/arch35/sgels_host.cpp",
        161,
        "aclsolverSSgels_bufferSize: handle is",
    ),
    (
        "docs/zh/sgels.md",
        "src/sgels/arch35/sgels_host.cpp",
        292,
        "aclsolverSSgels: handle is nullptr",
    ),
    (
        "docs/zh/sgetrf.md",
        "src/sgetrf/sgetrf_host.cpp",
        76,
        "real_lu::Device(info) ? 0 : 7",
    ),
    (
        "docs/zh/sgetri.md",
        "src/sgetri/sgetri_host.cpp",
        61,
        "real_lu::Device(info) ? 0 : 7",
    ),
    (
        "docs/zh/sgetri_batched.md",
        "src/utils/real_lu_common.h",
        35,
        "batch > 0 && !Device(info)",
    ),
    (
        "docs/zh/smatinv_batched.md",
        "src/utils/real_lu_common.h",
        35,
        "batch > 0 && !Device(info)",
    ),
    ("docs/zh/sorgqr.md", "src/sorgqr/arch35/sorgqr_host.cpp", 146, "(void)handle"),
    ("docs/zh/sormqr.md", "src/sormqr/arch35/sormqr_host.cpp", 153, "(void)handle"),
    ("docs/zh/xlarft.md", "src/xlarft/arch35/xlarft_host.cpp", 123, "(void)handle"),
]
TOLERANCE = 2


def _reference_ids():
    """每条引用的用例 id：<文档名>:<行号>。"""
    ids = []
    for doc, _source, line, _expected in REFERENCES:
        ids.append(f"{Path(doc).stem}:{line}")
    return ids


@pytest.mark.parametrize(
    "doc, source, line, expected", REFERENCES, ids=_reference_ids()
)
def test_doc_line_reference_still_points_at_expected_code(doc, source, line, expected):
    text = (ROOT / doc).read_text(encoding="utf-8")
    name = Path(source).name
    assert name in text and f":{line}" in text, (
        f"{doc} 不再引用 {name}:{line}，请同步 REFERENCES 表"
    )
    lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
    low = max(0, line - 1 - TOLERANCE)
    window = lines[low:line + TOLERANCE]  # fmt: off
    assert any(expected in candidate for candidate in window), (
        f"{doc} 引用 {name}:{line}，但该行 ±{TOLERANCE} 行内找不到「{expected}」——源码已漂移，请更新文档行号"
    )


# ---- QR / 最小二乘族 _bufferSize 的 Lwork 归属守卫---------------------------------
# 四个 _bufferSize 整文件在 Host 编译执行（真实 host_common.h / QRHostOutput）：Lwork 落在 Device 内存时
# 返回 INVALID_VALUE 且不写入。ACL 桩中 aclrtMalloc 得到的指针即"Device 内存"，其余指针按 Host 内存对待。
LWORK_ACL_STUB = r"""#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
using aclError = int;
using aclrtStream = void *;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_DEVICE_TO_DEVICE = 2;
constexpr int ACL_RT_THREAD_LEVEL = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEM_LOCATION_TYPE_HOST = 1;
struct aclrtPtrAttributes { struct { int type; int id; } location; };
inline std::map<void *, size_t> deviceRange;  // aclrtMalloc 得到的 "Device" 内存；其余指针一律按 Host 内存对待
inline int launches = 0;
inline int aclrtMalloc(void **p, size_t n, int) { *p = std::malloc(n); deviceRange[*p] = n; return ACL_SUCCESS; }
inline int aclrtMemcpy(void *d, size_t, const void *s, size_t n, int) { std::memcpy(d, s, n); return ACL_SUCCESS; }
inline int aclrtMemcpyAsync(void *d, size_t, const void *s, size_t n, int, aclrtStream)
{ std::memcpy(d, s, n); return ACL_SUCCESS; }
inline int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline int aclrtGetDevice(int *device) { *device = 0; return ACL_SUCCESS; }
inline int aclrtPointerGetAttributes(const void *pointer, aclrtPtrAttributes *attr)
{
    attr->location.type = ACL_MEM_LOCATION_TYPE_HOST;
    if (deviceRange.count(const_cast<void *>(pointer))) attr->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attr->location.id = 0;
    return ACL_SUCCESS;
}
inline int aclrtMemGetAddressRange(void *, void **base, size_t *size)
{ *base = nullptr; *size = 0; return ACL_SUCCESS; }
inline const char *aclrtGetSocName() { return "Ascend950PR"; }
inline int aclrtMallocHost(void **p, size_t n) { *p = std::malloc(n); return ACL_SUCCESS; }
inline int aclrtFreeHost(void *p) { std::free(p); return ACL_SUCCESS; }
"""
LWORK_PLATFORM = """#pragma once
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager *GetInstance() { static PlatformAscendCManager i; return &i; }
    unsigned GetCoreNumAic() { return 24; }
    unsigned GetCoreNumAiv() { return 48; }
};
}
"""
# sgels 的 workspace 规划依赖 sgeqrf / sormqr 的查询与执行入口，这里只给出桩
LWORK_GELS_STUBS = r"""#define GELS_STUB(name, last, body, ...) \
    aclsolverStatus_t name(__VA_ARGS__, last) { body; return ACLSOLVER_STATUS_SUCCESS; }
GELS_STUB(aclsolverSgeqrf_bufferSize, int *lwork, *lwork = 1 << 10, aclsolverHandle_t, int, int, float *, int)
GELS_STUB(aclsolverSormqr_bufferSize, int *lwork, *lwork = 1 << 10, aclsolverHandle_t, aclsolverSideMode_t,
    aclsolverOperation_t, int, int, int, const float *, int, const float *, const float *, int)
GELS_STUB(aclsolverSgeqrf, int *, ++launches, aclsolverHandle_t, int, int, float *, int, float *, float *, int)
GELS_STUB(aclsolverSormqr, int *, ++launches, aclsolverHandle_t, aclsolverSideMode_t, aclsolverOperation_t, int,
    int, int, const float *, int, const float *, float *, int, float *, int)
"""
LWORK_DRIVER = r"""aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream *stream)
{
    *stream = handle;
    return ACLSOLVER_STATUS_SUCCESS;
}
// argv[1]：device = Lwork 落在 Device 内存，其余按普通 Host 指针
int main(int, char **argv)
{
    int handle = 0;
    void *lwork = std::calloc(64, 1);
    if (argv[1][0] == 'd')
    {
        std::free(lwork);
        aclrtMalloc(&lwork, 64, 0);
    }
    std::memset(lwork, 0, 64);
    aclsolverStatus_t status = aclsolverSOP_bufferSize(&handle, ARGS, (TYPE *)lwork);
    std::printf("RESULT %d %d\n", int(status), int(*(int *)lwork != 0));
    return 0;
}
"""
# op -> (launch 头名, Lwork 类型, _bufferSize 的 handle 之后参数)
LWORK_QUERIES = {
    "sgeqrf": ("geqrf", "int", "64, 32, nullptr, 64"),
    "sorgqr": ("orgqr", "int", "64, 32, 32, nullptr, 64, nullptr"),
    "sormqr": (
        "ormqr",
        "int",
        "ACLSOLVER_SIDE_LEFT, ACLSOLVER_OP_N, 64, 32, 32, nullptr, 64, nullptr, nullptr, 64",
    ),
    "sgels": (
        "trsm",
        "size_t",
        "64, 32, 4, nullptr, 64, nullptr, 64, nullptr, 32, nullptr",
    ),
}
LWORK_ENTRY = {
    "sgels": "Sgels"
}  # 入口名为 aclsolverS<LWORK_ENTRY.get(op, op[1:])>_bufferSize


@pytest.fixture(scope="module")
def lwork_binaries(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for the Lwork ownership build")
    directory = tmp_path_factory.mktemp("qr_lwork")
    stubs = directory / "stubs"
    for folder in [stubs / "acl", stubs / "tiling/platform"]:
        folder.mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(LWORK_ACL_STUB)
    (stubs / "acl/acl_rt.h").write_text('#include "acl.h"\n')
    (stubs / "tiling/platform/platform_ascendc.h").write_text(LWORK_PLATFORM)
    built = {}
    for op, (launch, kind, arguments) in LWORK_QUERIES.items():
        # kernel 入口签名取自 launch 头，避免手抄十几行的参数表
        header = ROOT / "src" / op / "kernel" / f"{launch}_launch.h"
        declaration = re.search(r"void \w+_kernel_do\([^;]*\)", header.read_text())
        unit = directory / f"{op}.cpp"
        unit.write_text(
            f'#include "src/{op}/arch35/{op}_host.cpp"\n{declaration.group()} {{ ++launches; }}\n'
            + (LWORK_GELS_STUBS if op == "sgels" else "")
            + LWORK_DRIVER.replace("OP", LWORK_ENTRY.get(op, op[1:]))
            .replace("ARGS", arguments)
            .replace("TYPE", kind)
        )
        binary = directory / op
        subprocess.run(
            [compiler, "-std=c++17", str(unit), "-o", str(binary)],
            check=True,
            env={**os.environ, "CPATH": f"{stubs}:{ROOT / 'include'}:{ROOT}"},
        )
        built[op] = binary
    return built


def lwork_query(binaries, op, mode):
    """返回驱动打印的 (status, written)；written 为 1 表示查询写入了 Lwork。"""
    out = subprocess.run(
        [str(binaries.get(op)), mode], capture_output=True, text=True, check=True
    )
    return tuple(map(int, out.stdout.split("RESULT ")[1].split()))


@pytest.mark.parametrize("op", list(LWORK_QUERIES))
def test_device_lwork_is_rejected_and_not_written(lwork_binaries, op):
    assert lwork_query(lwork_binaries, op, "device") == (3, 0), (
        f"{op}_bufferSize dereferenced a Device Lwork"
    )


@pytest.mark.parametrize("op", list(LWORK_QUERIES))
def test_host_lwork_is_written(lwork_binaries, op):
    """对照：普通 Host 指针照常写入。"""
    assert lwork_query(lwork_binaries, op, "host") == (0, 1)
