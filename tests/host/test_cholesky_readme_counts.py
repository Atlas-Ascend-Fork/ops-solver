# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""test/cholesky/README.md 用例计数守卫（issue #760）。"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from test_cholesky_scratch_stream_guard import LU_STUB

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "test" / "cholesky" / "README.md"
CMAKE = ROOT / "test" / "cholesky" / "CMakeLists.txt"
RUNNER = ROOT / "test" / "cholesky" / "runner.py"
# runner.py：每个 --sizes × (LOWER, UPPER) × 默认 5 个接口
UPLO_COUNT = 2


def _default_ops_count():
    match = re.search(r'"--ops", default="([^"]+)"', RUNNER.read_text(encoding="utf-8"))
    assert match, "runner.py 缺少 --ops 默认值"
    return len(match.group(1).split(","))


def _cmake_sizes(target):
    match = re.search(
        rf"add_test\(NAME {target}\b.*?--sizes ([0-9,]+)",
        CMAKE.read_text(encoding="utf-8"),
        re.S,
    )
    assert match, f"CMakeLists 缺少 {target} 的 --sizes"
    return len(match.group(1).split(","))


def _readme_count(target):
    row = re.search(
        rf"^\| `{target}` \|(.*)$", README.read_text(encoding="utf-8"), re.M
    )
    assert row, f"README 缺少 {target} 行"
    count = re.search(r"共 (\d+) 条", row.group(1))
    assert count, f"README {target} 行缺少「共 N 条」"
    return int(count.group(1))


@pytest.mark.parametrize(
    "target", ["cholesky_numerical_boundaries", "cholesky_numerical_large"]
)
def test_runner_case_count_matches_readme(target):
    """runner 用例数 = --sizes 个数 × LOWER/UPPER × 默认接口数，须与 README「共 N 条」一致。"""
    expected = _cmake_sizes(target) * UPLO_COUNT * _default_ops_count()
    assert _readme_count(target) == expected, (
        f"{target}: README 与 CMake/runner 参数推导不一致"
    )


def _ctest_test_function_count(target):
    """CMake add_test(<target>) 命令行引用的 pytest 文件中 def test_ 的个数。"""
    text = CMAKE.read_text(encoding="utf-8")
    block = re.search(rf"add_test\(NAME {target}\b.*?COMMAND(.*?)\)", text, re.S)
    assert block, f"CMakeLists 缺少 {target} 的 add_test 命令"
    total = 0
    for name in re.findall(r"(\w+\.py)", block.group(1)):
        source = (CMAKE.parent / name).read_text(encoding="utf-8")
        total += len(re.findall(r"^\s*def test_\w+\(", source, re.M))
    return total


def test_lapack_residual_count_matches_readme():
    """cholesky_lapack_residual 的 pytest 用例数须与 README「N 项残差计算回归」一致。"""
    total = _ctest_test_function_count("cholesky_lapack_residual")
    row = re.search(
        r"^\| `cholesky_lapack_residual` \|(.*)$",
        README.read_text(encoding="utf-8"),
        re.M,
    )
    assert row, "README 缺少 cholesky_lapack_residual 行"
    assert f"{_chinese_numeral(total)}项" in row.group(1), (
        f"lapack residual 回归实际 {total} 项，README 行：「{row.group(1)[:60]}」"
    )


def _chinese_numeral(count):
    digits = "零一二三四五六七八九"
    if count < 10:
        return digits[count]
    tens, ones = divmod(count, 10)
    head = "" if tens == 1 else digits[tens]
    return head + "十" + (digits[ones] if ones else "")


def test_destroy_regression_count_matches_readme(tmp_path, toolkit_roots):
    """按 README 的 g++ 命令编译运行 destroy 回归，其「N cases PASS」须与 README「N 项」一致。

    需要 CANN 头文件（acl/acl.h）；探测不到以 skip 结束，显式配置但路径无效仍失败。
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_complex_divide_range import _acl_include

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host C++17 compiler required")
    include = _acl_include(toolkit_roots)
    if include is None:
        pytest.skip("CANN acl/acl.h not found; set ACL_INCLUDE_PATH to run")
    binary = tmp_path / "cholesky-destroy-test"
    built = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-pthread",
            "-I",
            str(ROOT / "include"),
            "-I",
            include,
            str(ROOT / "src/utils/aclsolver_auxiliary.cpp"),
            str(ROOT / "test/cholesky/destroy_test.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert built.returncode == 0, built.stderr[-2000:]
    ran = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=120, check=False
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    passed = re.search(r"(\d+) cases PASS", ran.stdout)
    assert passed, ran.stdout
    row = re.search(
        r"^\| `cholesky_destroy_ownership` \|(.*)$",
        README.read_text(encoding="utf-8"),
        re.M,
    )
    assert row, "README 缺少 cholesky_destroy_ownership 行"
    assert f"{_chinese_numeral(int(passed.group(1)))}项" in row.group(1), (
        f"destroy 回归实际 {passed.group(1)} 项，README 行：「{row.group(1)[:60]}」"
    )


# ---------------------------------------------------------------------------
# aclsolverSetStream 的空流注入守卫（#811）：逐字抽取生产函数在 Host 编译执行。该函数是全仓
# 入口流语义的源点，与各入口的消费点守卫构成双层口径；同文件的 destroy 回归需要 CANN 头文件，
# 本用例只依赖标准库桩，无 CANN 环境也执行。
# ---------------------------------------------------------------------------
AUXILIARY_SOURCE = ROOT / "src" / "utils" / "aclsolver_auxiliary.cpp"

SETSTREAM_PREAMBLE = r"""
#include <cstdio>
using aclrtStream = void*;
using aclsolverHandle_t = void*;
using aclsolverStatus_t = int;
constexpr int ACLSOLVER_STATUS_SUCCESS = 0, ACLSOLVER_STATUS_INVALID_VALUE = 3,
              ACLSOLVER_STATUS_HANDLE_IS_NULLPTR = 9;
struct _aclsolver_handle { aclrtStream stream; };
inline _aclsolver_handle* ToInternal(aclsolverHandle_t handle) {
    return reinterpret_cast<_aclsolver_handle*>(handle);
}
namespace Cholesky {
inline aclsolverStatus_t ReportError(aclsolverStatus_t status, const char*) { return status; }
}
"""

SETSTREAM_DRIVER = r"""
int main() {
    _aclsolver_handle handle{};
    int token = 0;
    int bound = aclsolverSetStream(&handle, &token);
    int nullStream = aclsolverSetStream(&handle, nullptr);
    int nullHandle = aclsolverSetStream(nullptr, &token);
    std::printf("RESULT %d %d %d %d\n", bound, nullStream, nullHandle, handle.stream == &token);
    return 0;
}
"""


def extract_set_stream():
    """Return the aclsolverSetStream text taken verbatim from the production source."""
    text = AUXILIARY_SOURCE.read_text(encoding="utf-8")
    start = text.index("aclsolverStatus_t aclsolverSetStream(")
    end = text.index("\n    }\n", start) + len("\n    }\n")
    return text[start:end]


def test_set_stream_rejects_null_stream(tmp_path):
    """SetStream(handle, nullptr) 返回 INVALID_VALUE 且不改写已有绑定；空句柄返回 HANDLE_IS_NULLPTR。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted aclsolverSetStream")
    source = tmp_path / "set_stream.cpp"
    source.write_text(
        SETSTREAM_PREAMBLE + extract_set_stream() + SETSTREAM_DRIVER, encoding="utf-8"
    )
    binary = tmp_path / "set_stream"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True
    )
    # RESULT <正常绑定> <空流> <空句柄> <空流调用后原绑定是否保持>
    assert completed.stdout.split() == ["RESULT", "0", "3", "9", "1"], (
        completed.stdout + completed.stderr
    )


# aclsolverCreate / aclsolverGetStream 的 Host 输出指针守卫：handle 与 stream 是 Host 输出，入口会读取并
# 回写它们；指向 Device 内存时须返回 INVALID_VALUE，不在 Host 侧解引用。同上只依赖标准库桩，被测函数与
# 归属判断 helper 均逐字取自生产源文件。
HOST_POINTER_PREAMBLE = (
    "#include <new>\n"
    + SETSTREAM_PREAMBLE
    + r"""
using aclrtContext = void*;
constexpr int ACLSOLVER_STATUS_NOT_INITIALIZED = 4, ACLSOLVER_STATUS_ALLOC_FAILED = 2;
constexpr int ACL_SUCCESS = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0;
struct aclMemLocation { int type; unsigned long long id; };
struct aclrtPtrAttributes { aclMemLocation location; };
inline aclrtContext currentContext = nullptr;
// 被标记为 Device 内存的地址；其余地址按「运行时查询不到」返回错误，与真实运行时对普通 Host 内存一致
inline void* devicePointer = nullptr;
inline int aclrtPointerGetAttributes(const void* pointer, aclrtPtrAttributes* attributes) {
    if (pointer != devicePointer) return 1;
    attributes->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    return ACL_SUCCESS;
}
inline int aclrtGetCurrentContext(aclrtContext* context) { *context = currentContext; return ACL_SUCCESS; }
"""
)

HOST_POINTER_DRIVER = r"""
int main() {
    int token = 0;
    currentContext = &token;
    aclsolverHandle_t handle = nullptr;
    devicePointer = &handle;
    int createDevice = aclsolverCreate(&handle);
    _aclsolver_handle owner{};
    aclrtStream stream = nullptr;
    devicePointer = &stream;
    int getDevice = aclsolverGetStream(&owner, &stream);
    devicePointer = nullptr;
    int bound = aclsolverSetStream(&owner, &token);
    aclrtStream got = nullptr;
    int getHost = aclsolverGetStream(&owner, &got);
    int createHost = aclsolverCreate(&handle);
    int createAgain = aclsolverCreate(&handle);
    delete reinterpret_cast<_aclsolver_handle*>(handle);
    std::printf("RESULT %d %d %d %d %d %d %d\n", createDevice, getDevice, bound, getHost, got == &token,
                createHost, createAgain);
    return 0;
}
"""


def extract_auxiliary(marker, terminator="\n    }\n"):
    """Return the function text that starts at marker, taken verbatim from the production source."""
    text = AUXILIARY_SOURCE.read_text(encoding="utf-8")
    start = text.index(marker)
    end = text.index(terminator, start) + len(terminator)
    return text[start:end]


def test_create_and_get_stream_reject_device_output_pointers(tmp_path):
    """handle / stream 输出指向 Device 内存时返回 INVALID_VALUE；指向 Host 内存时行为不变。"""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip(
            "Host g++ is required to run the extracted aclsolver auxiliary functions"
        )
    source = tmp_path / "host_pointer.cpp"
    source.write_text(
        HOST_POINTER_PREAMBLE
        + extract_auxiliary("inline bool PointsToDeviceMemory(", "\n}\n")
        + extract_auxiliary("aclsolverStatus_t aclsolverCreate(")
        + extract_auxiliary("aclsolverStatus_t aclsolverSetStream(")
        + extract_auxiliary("aclsolverStatus_t aclsolverGetStream(")
        + HOST_POINTER_DRIVER,
        encoding="utf-8",
    )
    binary = tmp_path / "host_pointer"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    completed = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True
    )
    # RESULT <Create(handle 指向 Device)> <GetStream(stream 指向 Device)> <SetStream 正常绑定>
    #        <GetStream(stream 在 Host)> <取回的流是否为绑定的流> <Create(handle 在 Host)>
    #        <Create(handle 已初始化)>
    assert completed.stdout.split() == ["RESULT", "3", "3", "0", "0", "1", "0", "3"], (
        completed.stdout + completed.stderr
    )


# ---- 复数单矩阵求逆入口（aclsolverCgetri / aclsolverCgetri_bufferSize）的入参守卫（#671 / 检视 #665）----
# !916 只守护了缓冲区重叠；这里复用同一份 ACL 桩（test_cholesky_scratch_stream_guard.LU_STUB）编译 cgetri 翻译单元。
# n=4、lda=4（A / pivots / Workspace / devInfo 互不重叠，Lwork=16），每场景一行：RESULT <场景> <status> <devInfo[0]>
# <查询写回的 Lwork> <FillInfo 次数> <计算 kernel 次数>；devInfo 哨兵 -99、查询哨兵 -7 表示 Host 未回写。
CGETRI_DRIVER = r"""static aclFloatComplex g_block[1 << 12];
static int g_fills = 0, g_kernels = 0, g_unbound = 0, g_hostInfo = -99;
void ComplexSolverFillInfo(int* info, int, int value, uint32_t, void*) { ++g_fills; *info = value; }
void ComplexSolverGetri(ComplexSolverShape, const void*, const int*, const void*, int*, bool, uint32_t, void*) { ++g_kernels; }
void ComplexSolverCopyInverse(int, int, const void*, void*, const int*, uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) {
    *s = h;  // 句柄即流令牌；g_unbound 充当「已创建但未绑定流」的句柄
    if (h == &g_unbound) *s = nullptr;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main() {
    for (int mode = 0; mode < 13; ++mode) {
        g_fills = g_kernels = 0;
        g_attr.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        aclsolverHandle_t handle = &g_fills;
        auto* a = g_block;  // A [0,128)，pivots [128,144)，Workspace [256,384)
        auto* pivots = reinterpret_cast<int*>(g_block + 128);
        auto* work = g_block + 256;
        int* devInfo = reinterpret_cast<int*>(g_block + 512);
        int queried = -7;
        int* lworkOut = &queried;
        int n = 4;
        if (mode == 1 || mode == 9) handle = nullptr;  // 空句柄
        if (mode == 2 || mode == 10) handle = &g_unbound;  // 未绑定流
        if (mode == 3 || mode == 12) n = 4097;  // n 超上限
        if (mode == 11) lworkOut = nullptr;  // 查询入口的 Lwork 为空
        int lda = 4;
        if (mode == 4) lda = 3;  // lda < n
        int lwork = 16;
        if (mode == 5) lwork = 15;  // Lwork < n*n
        if (mode == 6) { g_attr.location.type = 1; devInfo = &g_hostInfo; }  // devInfo 为 Host 指针
        if (mode == 7) pivots = nullptr;  // devIpiv 可空
        if (mode == 8) { n = 0; lda = 1; lwork = 0; a = nullptr; work = nullptr; pivots = nullptr; }  // n=0
        devInfo[0] = -99;
        aclsolverStatus_t status;
        if (mode < 9) status = aclsolverCgetri(handle, n, a, lda, pivots, work, lwork, devInfo);
        else status = aclsolverCgetri_bufferSize(handle, n, a, lda, lworkOut);
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), devInfo[0], queried, g_fills, g_kernels);
    }
}
"""


@pytest.fixture(scope="module")
def cgetri_guards(tmp_path_factory):
    """Compile the cgetri Host translation unit against LU_STUB and map every scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    stubs = tmp_path_factory.mktemp("cgetri_guards")
    for name in ["acl", "tiling/platform"]:
        (stubs / name).mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(LU_STUB, encoding="utf-8")
    for name in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (stubs / name).write_text('#include "acl/acl.h"\n', encoding="utf-8")
    out = stubs / "cgetri"
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(out)]
    cmd += ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd += ["-include", str(ROOT / "src" / "cgetri" / "cgetri_host.cpp"), "-"]
    subprocess.run(cmd, input=CGETRI_DRIVER, text=True, check=True)
    run = subprocess.run([str(out)], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines()]
    results = {int(row[1]): " ".join(row[2:]) for row in rows}
    assert len(results) == 13, run.stdout + run.stderr
    return results, dict(enumerate(CGETRI_EXPECTED.split("|")))


# 场景 → 期望的 RESULT 字段。0：正向对照（devInfo 由计算 kernel 回写，桩不模拟）；1：空句柄；2：未绑定流；3：n 超上限
# 回写 -1；4：lda<n 回写 -3；5：Lwork<n*n 回写 -6；6：devInfo 为 Host 指针，不下发；7：devIpiv 可空，照常下发；8：n=0
# 回写 0；9~12：查询入口——空句柄同样拒绝，未绑定流的 handle 可用并写回 Lwork=n*n，Lwork 为空 / 形状非法返回
# INVALID_VALUE 且不写回。
CGETRI_EXPECTED = (
    "0 -99 -7 0 2|9 -99 -7 0 0|3 -99 -7 0 0|3 -1 -7 1 0|3 -3 -7 1 0|3 -6 -7 1 0|3 -99 -7 0 0|0 -99 -7 0 2|"
    "0 0 -7 1 0|9 -99 -7 0 0|0 -99 16 0 0|3 -99 -7 0 0|3 -99 -7 0 0"
)


@pytest.mark.parametrize("mode", range(13))
def test_cgetri_entry_guards(cgetri_guards, mode):
    # 守卫被回退时：越界形状 / 不足的工作区不再回写 -1 / -3 / -6，Host 指针的 devInfo 与未绑定流的 handle 被放行。
    results, expected = cgetri_guards
    assert results.get(mode) == expected.get(mode)
