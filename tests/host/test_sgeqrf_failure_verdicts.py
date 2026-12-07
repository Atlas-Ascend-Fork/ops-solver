# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""sgeqrf_test 的失败路径：SQRT01 对非有限 tau/输出的裁决、perf 模式内核失败的退出码。"""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
# CPU 传输桩：sgeqrf_test.cpp 及其工具头用到的 ACL 声明。判据用例不执行任何运行时调用，
# 未用到的会话类接口只给声明，链接时由 --gc-sections 回收
ACL_STUB = r"""#pragma once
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
// 故障开关：g_failSync 非零时流同步失败
inline int g_failSync = 0;
inline int aclrtSynchronizeStream(aclrtStream) { return g_failSync; }
inline int aclrtMallocHost(void** p, size_t n)
{
    *p = std::malloc(n ? n : 1);
    return *p ? 0 : 1;
}
inline int aclrtFreeHost(void* p) { std::free(p); return 0; }
inline const char* aclGetRecentErrMsg() { return nullptr; }
inline int aclInit(const char*) { return 0; }
inline int aclFinalize() { return 0; }
inline int aclrtSetDevice(int) { return 0; }
inline int aclrtResetDevice(int) { return 0; }
inline int aclrtCreateStream(aclrtStream* stream)
{
    static int token = 0;
    *stream = &token;
    return 0;
}
inline int aclrtDestroyStream(aclrtStream) { return 0; }
int aclrtMemsetAsync(void*, size_t, int, size_t, aclrtStream);
int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream);
"""
# SQRT01 判据与两个裁决入口都在匿名命名空间里，整文件包含后直接调用；main 改名以免重名
VERDICT_TEST = r"""#include <limits>
#include <acl/acl.h>
#define main original_sgeqrf_main
#include "sgeqrf_test.cpp"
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
}  // namespace

int main()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // 与 RunSweep 一样现场生成输入，CPU geqr2 的输出当作「被测输出」
    const int m = 16, n = 12, lda = 16;
    const int k = std::min(m, n);
    std::vector<float> Ah(static_cast<size_t>(lda) * n);
    FillMatrix(Ah, 20261015u, 0);
    const std::vector<double> Aorig(Ah.begin(), Ah.end());
    std::vector<float> Aref = Ah, tauRef(std::max(k, 1), 0.0f);
    QrCore::Geqr2(m, n, Aref.data(), lda, tauRef.data());
    bool exact = false;
    const double ratioCpu = Sqrt01(m, n, lda, Aorig, Aref, tauRef, 48, &exact);
    Check(std::isfinite(ratioCpu), true, "cpu reference ratio is finite");
    for (float bad : {nan, inf, -inf})
    {
        // tau 含非有限值：Sqrt01 不得把它从 max 归约里丢掉后仍给出有限 ratio
        std::vector<float> badTau = tauRef;
        badTau[0] = bad;
        Check(std::isfinite(Sqrt01(m, n, lda, Aorig, Aref, badTau)), false, "Sqrt01 rejects non-finite tau");
        // A 的被引用三角含非有限值
        std::vector<float> badA = Aref;
        badA[0] = bad;
        Check(std::isfinite(Sqrt01(m, n, lda, Aorig, badA, tauRef)), false, "Sqrt01 rejects non-finite A");
        for (int which = 0; which < 2; ++which)
        {
            const std::vector<float> &badOutA = which == 0 ? Aref : badA;
            const std::vector<float> &badOutTau = which == 0 ? badTau : tauRef;
            std::vector<float> outA[2] = {badOutA, badOutA}, outTau[2] = {badOutTau, badOutTau};
            Check(GeqrfSweepVerify(m, n, lda, k, 48, Ah, Aorig, outA, outTau, 0, &exact), false,
                  "sweep verify rejects non-finite output");
            GeqrfRepState state;
            bool ok = true;
            GeqrfJudgeRep(m, n, lda, k, Aorig, badOutA, badOutTau, Aref, tauRef, 1.0e30, 0, &state, &ok);
            Check(ok, false, "judge rep rejects non-finite output");
        }
    }
    // 对照：参考输出在两个裁决入口都判通过
    {
        std::vector<float> outA[2] = {Aref, Aref}, outTau[2] = {tauRef, tauRef};
        Check(GeqrfSweepVerify(m, n, lda, k, 48, Ah, Aorig, outA, outTau, 0, &exact), true,
              "sweep verify passes the reference");
        GeqrfRepState state;
        bool ok = true;
        GeqrfJudgeRep(m, n, lda, k, Aorig, Aref, tauRef, Aref, tauRef, 1.0e30, 0, &state, &ok);
        Check(ok, true, "judge rep passes the reference");
    }
    std::printf("cases=%d failures=%d\n", cases, failures);
    return failures != 0;
}
"""


def test_nonfinite_tau_and_outputs_fail_the_sqrt01_verdict(tmp_path):
    """tau 或被测 A 含 NaN / Inf 时 SQRT01 判据须判失败（ratio 非有限），CPU 参考输出仍判通过。"""
    run = _run_host_program(tmp_path, "verdict", VERDICT_TEST)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "cases=21 failures=0" in run.stdout, run.stdout + run.stderr


# RunPerf 在匿名命名空间外（非 static），整文件包含后直接调用；会话与执行入口打桩，执行入口按开关返回错误
PERF_TEST = r"""#include <acl/acl.h>
#define main original_sgeqrf_main
#include "sgeqrf_test.cpp"
#undef main

namespace
{
aclsolverStatus_t g_execStatus = ACLSOLVER_STATUS_SUCCESS;
}  // namespace

aclsolverStatus_t aclsolverCreate(aclsolverHandle_t *handle)
{
    *handle = new int(1);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle)
{
    delete static_cast<int *>(handle);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t, aclrtStream) { return ACLSOLVER_STATUS_SUCCESS; }
aclsolverStatus_t aclsolverSgeqrf_bufferSize(aclsolverHandle_t, int, int, float *, int, int *Lwork)
{
    *Lwork = 64;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSgeqrf(aclsolverHandle_t, int, int, float *, int, float *, float *, int, int *)
{
    return g_execStatus;
}

int main()
{
    int failures = 0;
    if (RunPerf(8, 8, 8, 1) != 0)
    {
        ++failures;
        std::printf("FAILED perf returns 0 when the kernel succeeds\n");
    }
    g_execStatus = ACLSOLVER_STATUS_EXECUTION_FAILED;
    if (RunPerf(8, 8, 8, 1) == 0)
    {
        ++failures;
        std::printf("FAILED perf must return non-zero when the kernel fails\n");
    }
    g_execStatus = ACLSOLVER_STATUS_SUCCESS;
    g_failSync = 1;
    if (RunPerf(8, 8, 8, 1) == 0)
    {
        ++failures;
        std::printf("FAILED perf must return non-zero when the stream sync fails\n");
    }
    g_failSync = 0;
    std::printf("failures=%d\n", failures);
    return failures != 0;
}
"""


def _run_host_program(tmp_path, name, source):
    """把 C++ 源码 source 以 ACL 头桩在 Host 编译为 tmp_path/name 并运行，返回结果。"""
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++17 compiler required")
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(ACL_STUB)
    (tmp_path / f"{name}.cpp").write_text(source)
    binary = tmp_path / name
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-fno-fast-math",
            "-ffunction-sections",
            "-fdata-sections",
            "-I" + str(tmp_path),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "test" / "sgeqrf"),
            str(tmp_path / f"{name}.cpp"),
            "-Wl,--gc-sections",
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return subprocess.run([str(binary)], capture_output=True, text=True, check=False)


def test_perf_mode_fails_when_the_kernel_fails(tmp_path):
    """perf 模式下执行入口返回错误或流同步失败时 RunPerf 须返回非 0，内核成功时返回 0。"""
    run = _run_host_program(tmp_path, "perf", PERF_TEST)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "failures=0" in run.stdout, run.stdout + run.stderr
