# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""tests/xlarft/xlarft_test.cpp 参数校验段同步目标的守卫，以及 XlarftVerify 对非有限输出的裁决。"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "tests" / "xlarft" / "xlarft_test.cpp"


def _function(name):
    """返回 name 对应函数的形参表与函数体（按花括号配对截取）。"""
    text = SOURCE.read_text(encoding="utf-8")
    match = re.search(r"\b" + name + r"\s*\(([^)]*)\)\s*\{", text)
    assert match, f"{SOURCE.name} 中找不到函数 {name}"
    depth = 1
    end = match.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        end += 1
    start, stop = match.end(), end - 1
    return match.group(1), text[start:stop]


def _stream_parameter(parameters):
    """形参表中 aclrtStream 形参的名字；没有则返回 None。"""
    match = re.search(r"aclrtStream\s+(\w+)", parameters)
    return match.group(1) if match else None


def test_workspace_pointer_checks_synchronize_handle_stream():
    """合法调用下发后同步的必须是 handle 绑定的 stream，而不是 nullptr（另一条流）。"""
    parameters, body = _function("CheckWorkspaceAndPointers")
    stream = _stream_parameter(parameters)
    assert stream, "CheckWorkspaceAndPointers 没有接收 handle 绑定的 stream"
    targets = re.findall(r"aclrtSynchronizeStream\(\s*([^)]*?)\s*\)", body)
    assert targets, "合法调用之后没有 aclrtSynchronizeStream"
    assert all(target == stream for target in targets), (
        f"同步目标不是 handle 绑定的 stream：{targets}"
    )


def test_run_bad_params_forwards_the_handle_stream():
    """RunBadParams 须把自己拿到的 stream 传给 CheckWorkspaceAndPointers，main 须传入绑定到 handle 的 stream。"""
    parameters, body = _function("RunBadParams")
    stream = _stream_parameter(parameters)
    assert stream, "RunBadParams 没有接收 handle 绑定的 stream"
    call = re.search(r"CheckWorkspaceAndPointers\(([^;]*?)\);", body, re.S)
    assert call, "RunBadParams 没有调用 CheckWorkspaceAndPointers"
    arguments = [argument.strip() for argument in call.group(1).split(",")]
    assert len(arguments) > 1 and arguments[1] == stream, (
        f"传给 CheckWorkspaceAndPointers 的第 2 个实参不是 {stream}：{arguments}"
    )
    _, main_body = _function("main")
    main_call = re.search(r"RunBadParams\(\s*handle\s*,\s*stream\s*\)", main_body)
    assert main_call, "main 没有把绑定到 handle 的 stream 传给 RunBadParams"


# ---- aclsolverXlarft 执行 / 查询入口（src/xlarft/arch35/xlarft_host.cpp）的形状、枚举、dtype 与工作区守卫----
# Host 翻译单元与精简 ACL 桩一起编译链接，kernel 为计数桩；每个场景依次过查询入口与执行入口，打印一行
# RESULT <场景> <查询 status> <Device 字节> <Host 字节> <执行 status> <kernel 次数>（未回写的查询值记为 -1）。
# 场景 0~19 依次为 k > n、k < 0、ldv / ldt 过小、direct / storev / params 非法、n / k 超上限、ldv / ldt 超 int32、
# 空问题（n = k = 0、k = 0）、handle 为空、工作区不足、dtype 非法、方阵 V、BACKWARD、ldv / ldt 富余、合法基准。
XL_ACL_STUB = r"""#pragma once
#include <cstdlib>
#define OK(name, arguments, ...) inline int name arguments { __VA_ARGS__; return ACL_SUCCESS; }
using aclError = int; using aclrtStream = void*; inline const char* aclrtGetSocName() { return "Ascend950PR"; }
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_HOST_TO_DEVICE = 0; OK(aclrtGetDevice, (int* id), *id = 0)
struct aclrtPtrAttributes { struct { int type; long long id; } location; };
constexpr int ACL_MEM_LOCATION_TYPE_HOST = 1;
extern const void* workspaceDeviceSize;
extern const void* workspaceHostSize;
OK(aclrtMemcpy, (void* d, size_t, const void* s, size_t, int), __builtin_memcpy(d,s,4)) OK(aclrtGetLastError, (int)) OK(aclrtPeekAtLastError, (int))
OK(aclrtMemGetAddressRange, (void* p, void** b, size_t* n), *b = p, *n = 1 << 30)
OK(aclrtPointerGetAttributes, (const void* p, aclrtPtrAttributes* a),
   a->location.type = p == workspaceDeviceSize || p == workspaceHostSize ? ACL_MEM_LOCATION_TYPE_HOST
                                                                       : ACL_MEM_LOCATION_TYPE_DEVICE;
   a->location.id = 0)
int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream), aclrtSynchronizeStream(aclrtStream);
int aclrtMallocHost(void**, size_t), aclrtFreeHost(void*);  // 只给声明：本驱动的调用路径不申请 / 释放 Host 暂存
namespace platform_ascendc { struct PlatformAscendCManager { static PlatformAscendCManager* GetInstance() {
static PlatformAscendCManager i; return &i; } int GetCoreNumAic() { return 8; } int GetCoreNumAiv() { return 48; } }; }
"""
XL_DRIVER = r"""#include "cann_ops_solver.h"
#include <cstdio>
static float g_v[1 << 14], g_tau[1 << 10], g_t[1 << 16], g_w[1 << 20];
static int g_kernels = 0, g_h;
const void* workspaceDeviceSize;
const void* workspaceHostSize;
using I = int32_t; using L = int64_t; using U = uint32_t; using G = uint8_t*;  // G 与 utils/gm_addr.h 的 GM_ADDR 一致
void xlarft_kernel_do(U, void*, G, G, G, G, I, I, I, I, I, U, L, L, L, L) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* s) { *s = h; return {}; }
int main() {
    for (int m = 0; m < 24; ++m) {
        aclsolverHandle_t h = &g_h; aclsolverParams_t params = nullptr; void* buf = g_w; size_t ws = 1 << 30;
        L n = 8, k = 4, ldv = 8, ldt = 4; aclsolverDataType_t dt = ACLSOLVER_R_32F;
        auto direct = ACLSOLVER_DIRECT_FORWARD; auto storev = ACLSOLVER_STOREV_COLUMNWISE;
        switch (m) {
            case 0: n = 3; break; case 1: k = -1; break; case 2: ldv = 1; break; case 3: ldt = 1; break;
            case 4: direct = aclsolverDirectMode_t(7); break; case 5: storev = aclsolverStorevMode_t(1); break;
            case 6: params = &g_h; break; case 7: n = ldv = 4097; break; case 8: n = k = ldv = ldt = 257; break;
            case 9: ldv = 1LL << 32; break; case 10: ldt = 1LL << 32; break; case 11: n = k = 0; break;
            case 12: k = 0; break; case 13: h = nullptr; break; case 14: ws = 4; break;
            case 15: dt = ACLSOLVER_C_32F; break; case 16: k = n; ldt = 8; break;
            case 17: direct = ACLSOLVER_DIRECT_BACKWARD; break; case 18: ldv = 16; ldt = 8; break;
        }
        g_kernels = 0; size_t dev = SIZE_MAX, host = SIZE_MAX;
        // 20/21: null size outputs. 22/23: let the ACL stub report one output as Device memory.
        workspaceDeviceSize = m == 22 ? nullptr : &dev;
        workspaceHostSize = m == 23 ? nullptr : &host;
        aclsolverStatus_t qs = aclsolverXlarft_bufferSize(h, params, direct, storev, n, k, dt, g_v, ldv, dt,
                                                          g_tau, dt, g_t, ldt, dt, m == 20 ? nullptr : &dev,
                                                          m == 21 ? nullptr : &host);
        aclsolverStatus_t xs = aclsolverXlarft(h, params, direct, storev, n, k, dt, g_v, ldv, dt, g_tau,
                                               dt, g_t, ldt, dt, buf, ws, nullptr, 0);
        std::printf("RESULT %d %d %zd %zd %d %d\n", m, int(qs), dev, host, int(xs), g_kernels);
    }
}
"""
XL_GXX = ("-I", "include", "-Wl,--unresolved-symbols=ignore-all")
XL_HOST = "src/xlarft/arch35/xlarft_host.cpp"
XL_CASES = (
    "0 3 -1 -1 3 0|1 3 -1 -1 3 0|2 3 -1 -1 3 0|3 3 -1 -1 3 0|4 3 -1 -1 3 0|5 3 -1 -1 3 0|"
    "6 3 -1 -1 3 0|7 7 -1 -1 7 0|8 7 -1 -1 7 0|9 3 -1 -1 3 0|10 3 -1 -1 3 0|11 0 0 0 0 0|"
    "12 0 0 0 0 0|13 0 3584 0 9 0|14 0 3584 0 3 0|15 7 -1 -1 7 0|16 0 10752 0 0 1|"
    "17 0 3584 0 0 1|18 0 3584 0 0 1|19 0 3584 0 0 1|"
    "20 3 -1 -1 0 1|21 3 -1 -1 0 1|22 3 -1 -1 0 1|23 3 -1 -1 0 1"
)


@pytest.fixture(scope="module")
def xlarft_entries(tmp_path_factory):
    """Compile the real xlarft Host TU onto a minimal ACL stub and map each scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("g++ required")
    tmp = tmp_path_factory.mktemp("xlarft_host")
    (tmp / "acl").mkdir()
    (tmp / "tiling/platform").mkdir(parents=True)
    (tmp / "acl/acl.h").write_text(XL_ACL_STUB)
    for rel in ["acl/acl_rt.h", "tiling/platform/platform_ascendc.h"]:
        (tmp / rel).write_text('#include "acl/acl.h"')
    drv, binary = str(tmp / "xl_driver.cpp"), str(tmp / "xl_entries")
    Path(drv).write_text(XL_DRIVER)
    cmd = [compiler, "-std=c++17", *XL_GXX, "-I" + str(tmp), drv, XL_HOST, "-o", binary]
    subprocess.run(cmd, cwd=SOURCE.parents[2], check=True)
    run = subprocess.run([binary], capture_output=True, text=True, check=True)
    return {" ".join(line.split()[1:]) for line in run.stdout.splitlines()}


@pytest.mark.parametrize("case", XL_CASES.split("|"))
def test_xlarft_host_entry_guards(xlarft_entries, case):
    """非法形状 / 枚举 / dtype / 工作区被拒绝且不下发 kernel；空问题与合法形状照常返回且至多下发一次。"""
    assert case in xlarft_entries, case


# CPU 传输桩：xlarft_test.cpp 及其工具头用到的 ACL 声明。裁决用例不执行任何运行时调用，
# 未用到的会话类接口只给声明，链接时由 --gc-sections 回收
NONFINITE_ACL_STUB = r"""#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_ERROR_INVALID_PARAM = 100000;
struct aclFloat16 { unsigned short val; };
inline float aclFloat16ToFloat(aclFloat16) { return 0.0f; }
inline int aclrtMalloc(void** p, size_t n, int)
{
    *p = std::malloc(n ? n : 1);
    return *p ? 0 : 1;
}
inline int aclrtFree(void* p) { std::free(p); return 0; }
inline int aclrtMemcpy(void* d, size_t capacity, const void* s, size_t n, int)
{
    if (!d || !s || n > capacity) return 1;
    std::copy_n(static_cast<const unsigned char*>(s), n,
                static_cast<unsigned char*>(d));
    return 0;
}
inline int aclrtMemset(void* d, size_t capacity, int v, size_t n) {
    if (!d || n > capacity) return 1;
    std::fill_n(static_cast<unsigned char*>(d), n, static_cast<unsigned char>(v));
    return 0;
}
inline int aclrtSynchronizeStream(aclrtStream) { return 0; }
inline int aclrtMallocHost(void** p, size_t n)
{
    *p = std::malloc(n ? n : 1);
    return *p ? 0 : 1;
}
inline int aclrtFreeHost(void* p) { std::free(p); return 0; }
inline const char* aclGetRecentErrMsg() { return nullptr; }
int aclInit(const char*);
int aclFinalize();
int aclrtSetDevice(int);
int aclrtResetDevice(int);
int aclrtCreateStream(aclrtStream*);
int aclrtDestroyStream(aclrtStream);
int aclrtMemsetAsync(void*, size_t, int, size_t, aclrtStream);
int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream);
"""
# XlarftVerify 在匿名命名空间里，整文件包含后直接调用；main 改名以免重名
NONFINITE_VERDICT_TEST = r"""#include <limits>
#include <acl/acl.h>
#define main original_xlarft_main
#include "xlarft_test.cpp"
#undef main

namespace
{
int cases = 0;
int failures = 0;

void Check(bool got, bool expected, const char *label)
{
    ++cases;
    if (got != expected)
    {
        ++failures;
        std::printf("FAILED %s\n", label);
    }
}

bool Referenced(const XCase &c, int r, int col)
{
    return c.backward ? (r >= col) : (r <= col);
}

// 被引用三角取参考值（舍入到 float），三角外保留投毒值：与内核正确写回后的 T 一致
std::vector<float> DeviceLikeT(const XCase &c, const std::vector<double> &Tref)
{
    std::vector<float> T(Tref.size());
    for (int col = 0; col < c.k; ++col)
    {
        for (int r = 0; r < c.k; ++r)
        {
            const size_t idx = static_cast<size_t>(col) * c.ldt + r;
            T[idx] = Referenced(c, r, col) ? static_cast<float>(Tref[idx]) : kPoison;
        }
    }
    return T;
}
}  // namespace

int main()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (bool backward : {false, true})
    {
        const XCase c{backward, 16, 6, 16, 8};
        std::vector<float> Vh, tauH;
        MakeInput(backward, 16, 6, 16, 1, Vh, tauH);
        std::vector<double> Tref;
        std::vector<float> Tf32;
        XlarftReference(c, Vh, tauH, &Tref, &Tf32);
        const std::vector<float> good = DeviceLikeT(c, Tref);
        Check(XlarftVerify(c, good, Tref, Tf32, false), true, "reference T passes");
        for (float bad : {nan, inf, -inf})
        {
            // 单个非有限值：其余误差再小也不能把它从 max 归约里丢掉
            std::vector<float> broken = good;
            broken[0] = bad;
            Check(XlarftVerify(c, broken, Tref, Tf32, false), false, "single non-finite T fails");
            std::vector<float> whole = good;
            for (int col = 0; col < c.k; ++col)
            {
                for (int r = 0; r < c.k; ++r)
                {
                    const size_t idx = static_cast<size_t>(col) * c.ldt + r;
                    if (Referenced(c, r, col)) whole[idx] = bad;
                }
            }
            Check(XlarftVerify(c, whole, Tref, Tf32, false), false, "all non-finite T fails");
        }
    }
    std::printf("cases=%d failures=%d\n", cases, failures);
    return failures != 0;
}
"""


def test_nonfinite_device_output_fails_the_verdict(tmp_path):
    """被测 T 的被引用三角含 NaN / Inf 时 XlarftVerify 须判失败，参考值（舍入到 float）仍判通过。"""
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++17 compiler required")
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(NONFINITE_ACL_STUB)
    (tmp_path / "verdict_test.cpp").write_text(NONFINITE_VERDICT_TEST)
    binary = tmp_path / "verdict"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-fno-fast-math",
            "-ffunction-sections",
            "-fdata-sections",
            "-I" + str(tmp_path),
            "-I" + str(SOURCE.parents[2] / "include"),
            "-I" + str(SOURCE.parents[0]),
            str(tmp_path / "verdict_test.cpp"),
            "-Wl,--gc-sections",
            "-o",
            str(binary),
        ],
        check=True,
    )
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "FAILED" not in run.stdout, run.stdout
    assert "cases=14 failures=0" in run.stdout, run.stdout
