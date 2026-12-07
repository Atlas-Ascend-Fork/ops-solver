# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：cholesky 的 NPU CTest 必须把构建库目录前置到 LD_LIBRARY_PATH。"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CMAKE_FILE = ROOT / "test" / "cholesky" / "CMakeLists.txt"
# 这五个用例都按路径加载 build/libops_solver.so：主库依赖同目录的 libcholesky_simt.so，
# 而主库不带 RUNPATH，加载器不会到主库所在目录解析它的依赖
NPU_TESTS = (
    "cholesky_c_api_smoke",
    "cholesky_numerical_boundaries",
    "cholesky_numerical_large",
    "cholesky_contracts",
    "cholesky_runtime_failures",
)
LOADER_VARIABLE = "CHOLESKY_TEST_LD_LIBRARY_PATH"


def cmake_binary():
    """Return a cmake executable, skipping when none is installed."""
    try:
        from cmake import CMAKE_BIN_DIR

        candidate = Path(CMAKE_BIN_DIR) / "cmake"
        if candidate.is_file():
            return str(candidate)
    except ImportError:
        pass
    found = shutil.which("cmake")
    if found is None:
        pytest.skip("cmake not found; install requirements.txt or add it to PATH")
    return found


def environment_property(test_name):
    """Return the ENVIRONMENT property of the CTest, or None when absent."""
    text = CMAKE_FILE.read_text(encoding="utf-8")
    for call in re.findall(r"set_tests_properties\((.*?)\)\n", text, re.S):
        names = re.findall(r"\bcholesky_[a-z_]+\b", call.split("PROPERTIES")[0])
        if test_name not in names:
            continue
        match = re.search(r'ENVIRONMENT "([^"]*)"', call)
        return match.group(1) if match else None
    return None


@pytest.mark.parametrize("test_name", NPU_TESTS)
def test_npu_test_prepends_build_library_directory(test_name):
    environment = environment_property(test_name)
    assert environment is not None, test_name + " has no ENVIRONMENT property"
    prefix = "LD_LIBRARY_PATH=${" + LOADER_VARIABLE + "}"
    assert environment.startswith(prefix), environment


@pytest.mark.parametrize(
    "caller_path,expected_suffix",
    [
        (None, ""),
        ("", ""),
        ("/extra/lib", ":/extra/lib"),
    ],
)
def test_loader_path_has_no_trailing_empty_entry(
    tmp_path, caller_path, expected_suffix
):
    # 对齐 build.sh --run 的做法：调用方已设置 LD_LIBRARY_PATH 时接在其前，否则只有构建库目录；
    # 尾随空项会被加载器解释为当前目录
    text = CMAKE_FILE.read_text(encoding="utf-8")
    start = text.index("if(DEFINED ENV{LD_LIBRARY_PATH}")
    end = text.index("endif()", start) + len("endif()")
    output = tmp_path / "loader_path.txt"
    probe = tmp_path / "probe.cmake"
    # 探针以脚本模式执行：先把主库目标名固定为 ops_solver，再执行被测代码块并写出结果
    probe.write_text(
        "set(OPS_SOLVER ops_solver)\n"
        + text[start:end]
        + '\nfile(WRITE "${OUTPUT_FILE}" "${%s}")\n' % LOADER_VARIABLE,
        encoding="utf-8",
    )
    env = {}
    for key, value in os.environ.items():
        if key != "LD_LIBRARY_PATH":
            env[key] = value
    if caller_path is not None:
        env["LD_LIBRARY_PATH"] = caller_path
    subprocess.run(
        [cmake_binary(), "-DOUTPUT_FILE=" + str(output), "-P", str(probe)],
        check=True,
        env=env,
    )
    expected = "$<TARGET_FILE_DIR:ops_solver>" + expected_suffix
    assert output.read_text(encoding="utf-8") == expected


def test_arch_mismatch_stubs_keep_contract_on_host(tmp_path, toolkit_roots):
    """非 950 构建的 cholesky_arch_mismatch CTest（#987）的 Host 版。

    桩与真机测试源码都只依赖公开头文件，不调用 ACL 运行时：在 Host 上直接编译运行，
    断言十四个入口的架构状态码与输出未被改写。需要 CANN 头文件（acl/acl.h），
    探测不到以 skip 结束。
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_complex_divide_range import _acl_include

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host C++17 compiler required")
    include = _acl_include(toolkit_roots)
    if include is None:
        pytest.skip("CANN acl/acl.h not found; set ACL_INCLUDE_PATH to run")
    binary = tmp_path / "cholesky-arch-mismatch-test"
    built = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-I",
            str(ROOT / "include"),
            "-I",
            include,
            str(ROOT / "src/cholesky/cholesky_unsupported.cpp"),
            str(ROOT / "test/cholesky/unsupported_test.cpp"),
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
    assert "[PASS] fourteen Cholesky symbols" in ran.stdout, ran.stdout


def test_cpu_ctests_keep_their_registration():
    """destroy 回归的 CTest 注册与 runtime_faults 的 LD_PRELOAD 注入不得丢失。"""
    text = CMAKE_FILE.read_text(encoding="utf-8")
    # cholesky_destroy_test 仍会被编译；删掉注册后 ctest 只是少跑这组 Host 销毁回归，Host 侧无任何报错
    expected = "add_test(NAME cholesky_destroy_ownership COMMAND cholesky_destroy_test)"
    assert expected in text
    # 不注入 cholesky_runtime_faults 时 test_runtime_failures.py 取不到 choleskyTestArm，该 CTest 启动即中断
    faults = re.search(
        r"add_test\(NAME cholesky_runtime_failures\s+COMMAND(.*?)--output", text, re.S
    )
    assert faults, "CMakeLists 缺少 cholesky_runtime_failures 的注册"
    assert 'env "LD_PRELOAD=$<TARGET_FILE:cholesky_runtime_faults>"' in faults.group(1)


# ---- 复数 Cholesky 三角求解入口（src/cpotrs/arch35/cpotrs.cpp）的入参守卫 ----
# Host 翻译单元与 src/utils/aclsolver_scratch.cpp（ReportError / AcquireScratch，含空流守卫）用 -include 整体编译到精简
# ACL 桩上：SolveArg / DeviceSpan / LaunchStatus / AcquireScratch 为真实实现，仅设备侧 TU 的 Finish（空 info 拒绝、否则
# 预写 info[0] = -argument）与 Solve 换成计数桩。RESULT 各列：场景 / status / info[0] / 预写 / kernel / 分配次数。
CPLX_ACL_STUB = r"""#pragma once
#include <cstdio>
#include <cstdlib>
using V = void*; using CV = const void*; using aclError = int; using aclrtStream = V; using aclrtEvent = V;
using aclrtContext = V; constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_HOST_TO_DEVICE = 0;
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
struct aclrtPtrAttributes { struct { int type; long long id; } location; }; OK(aclrtFreeHost, (V p), std::free(p))
int g_info[4]; static int g_infoHost = 0, g_unbound = 0, g_allocs = 0; static size_t g_span = 1 << 20;
inline int aclrtPointerGetAttributes(CV p, aclrtPtrAttributes* a) {
    *a = aclrtPtrAttributes{{g_infoHost && p == g_info ? 1 : ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
    return ACL_SUCCESS; }
OK(aclrtMemGetAddressRange, (V p, V* b, size_t* n), *b = p, *n = g_span) OK(aclrtGetDevice, (int* id), *id = 0)
OK(aclrtPeekAtLastError, (int)) inline const char* aclrtGetSocName() { return "Ascend950PR"; }
OK(aclrtMemcpy, (V, size_t, CV, size_t, int)) OK(aclrtMallocHost, (V* p, size_t n), *p = std::malloc(n))
OK(aclrtMemcpyAsync, (V, size_t, CV, size_t, int, aclrtStream)) OK(aclrtSynchronizeStream, (aclrtStream))
OK(aclrtGetMemInfo, (int, size_t* f, size_t* t), *f = *t = 1 << 30) OK(aclrtFree, (V p), std::free(p))
inline int aclrtMalloc(void** p, size_t size, int) { ++g_allocs; *p = std::malloc(size); return *p == nullptr; }
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
    static PlatformAscendCManager instance; return &instance; } unsigned GetCoreNumAiv() { return 48; } }; }
"""
CPLX_DRIVER = r"""using C = aclsolverFloatComplex; static C g_a[1 << 14], g_b[1 << 12];
static int g_writes = 0, g_kernels = 0;
namespace Cholesky {
aclsolverStatus_t Finish(aclsolverHandle_t, int* info, int argument) {
    if (!info) return ACLSOLVER_STATUS_INVALID_VALUE;
    *info = -argument; ++g_writes;
    return argument ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS; }
void Solve(aclrtStream, bool, int, int, const C*, const C* const*, int, C*, C**, int, int, C*) { ++g_kernels; }
bool UseBufferedSolve(int, int, int) { return false; }
}  // namespace Cholesky
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = g_unbound ? nullptr : h;
    return ACLSOLVER_STATUS_SUCCESS; }
int main() { for (int mode = 0; mode < 13; ++mode) {
    g_writes = g_kernels = g_allocs = g_infoHost = g_unbound = 0; g_info[0] = -99;
    _aclsolver_handle st; aclsolverHandle_t handle = &st; aclsolverFillMode_t uplo = ACLSOLVER_FILL_MODE_UPPER;
    int n = 200, nrhs = 1; int* info = g_info; C* a = g_a; C* b = g_b;
    if (mode == 1) n = 4097; if (mode == 9 || mode == 10) n = 4; if (mode == 10) n = 0;
    int lda = n > 0 ? n : 1, ldb = lda; if (mode == 0) uplo = aclsolverFillMode_t(2); if (mode == 2) nrhs = 129;
    if (mode == 3) a = nullptr; if (mode == 4) lda = 1; if (mode == 5) b = nullptr; if (mode == 6) ldb = 1;
    if (mode == 7) info = nullptr; if (mode == 8) g_infoHost = 1; if (mode == 9 || mode == 10) nrhs = 2;
    if (mode == 11) nrhs = 0; if (mode == 12) g_unbound = 1;
    aclsolverStatus_t status = aclsolverCpotrs(handle, uplo, n, nrhs, a, lda, b, ldb, info);
    std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), g_info[0], g_writes, g_kernels, g_allocs);
} }
"""


@pytest.fixture(scope="module")
def complex_cholesky_solve_binary(tmp_path_factory):
    """Compile the complex Cholesky solve Host TU onto a stub and map scenarios to RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("g++ required")
    stubs = tmp_path_factory.mktemp("complex_cholesky_solve")
    for folder in ["acl", "tiling/platform"]:
        (stubs / folder).mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(CPLX_ACL_STUB)
    (stubs / "tiling/platform/platform_ascendc.h").write_text('#include "acl/acl.h"\n')
    cmd = [compiler, "-std=c++17", "-x", "c++", "-o", str(stubs / "entries")]
    cmd += ["-Wl,--unresolved-symbols=ignore-all", "-I" + str(stubs)]
    cmd += ["-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    for unit in ["utils/aclsolver_scratch", "cpotrs/arch35/cpotrs"]:
        cmd += ["-include", str(ROOT / "src" / (unit + ".cpp"))]
    subprocess.run(cmd + ["-"], input=CPLX_DRIVER, text=True, check=True)
    run = subprocess.run(
        [str(stubs / "entries")], capture_output=True, text=True, check=True
    )
    rows = [line.split() for line in run.stdout.splitlines() if line[0] == "R"]
    assert len(rows) == 13, run.stdout + run.stderr
    return {int(row[1]): " ".join(row[2:]) for row in rows}


# 场景 → 期望的 RESULT 字段（哨兵 -99 = 未回写）。0~6：SolveArg 的 uplo 非法 / n 超上限 / nrhs 超上限（128）/ A 缺失 /
# lda 下界 / B 缺失 / ldb 下界；7 / 8：info 缺失 / info 为 Host 指针（不预写不下发）；9：正向对照（分配 scratch 下发）；
# 10 / 11：n=0 / nrhs=0 只预写 0 不取流；12：未绑定流在 AcquireScratch 被拒、不分配不下发。
CPLX_SOLVE_EXPECTED = (
    "3 -1 1 0 0|3 -2 1 0 0|3 -3 1 0 0|3 -4 1 0 0|3 -5 1 0 0|3 -6 1 0 0|3 -7 1 0 0|3 -99 0 0 0|3 -99 0 0 0|"
    "0 0 1 1 1|0 0 1 0 0|0 0 1 0 0|3 0 1 0 0"
)


@pytest.mark.parametrize("mode", range(13))
def test_complex_cholesky_solve_entry_guards(complex_cholesky_solve_binary, mode):
    expected = dict(enumerate(CPLX_SOLVE_EXPECTED.split("|")))
    assert complex_cholesky_solve_binary.get(mode) == expected.get(mode)
