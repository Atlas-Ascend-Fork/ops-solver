# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""sormqr_test 的 SQRT03 判据对非有限输出的裁决：整个测试 TU 在 Host 编译，直接调用判据函数。"""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
# CPU 传输桩：sormqr_test.cpp 及其工具头用到的 ACL 声明。判据用例不执行任何运行时调用，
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
# sormqr_test.cpp 的判据函数在匿名命名空间里，整文件包含后直接调用；main 改名以免重名
VERDICT_TEST = r"""#include <limits>
#include <acl/acl.h>
#define main original_sormqr_main
#include "sormqr_test.cpp"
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
    // side = LEFT，op(Q) 为 8 阶；A / tau 与 RunShape 一样取自 CPU geqrf
    const MCase c{ACLSOLVER_SIDE_LEFT, ACLSOLVER_OP_N, 8, 4, 3, 8, 8};
    std::vector<float> A, tau, C0;
    MakeInput(true, c.m, c.n, c.k, c.lda, c.ldc, 1, A, tau, C0);
    std::vector<float> reference = C0;
    OrmqrCpu(true, false, c.m, c.n, c.k, A, c.lda, tau, reference, c.ldc);
    std::vector<float> Q;
    OrmqrPackQInput(c, A, &Q);
    QrCore::Org2r(c.Nq(), c.Nq(), c.k, Q.data(), c.Nq(), tau.data());
    double ratio = 0.0;
    const bool passed = OrmqrJudge(c, A, tau, C0, reference, Q, 0, 0, false, &ratio);
    Check(passed, true, "CPU reference passes");
    for (float bad : {nan, inf, -inf})
    {
        // 单个非有限值：与它同列的其余误差再大也被整列丢弃
        std::vector<float> broken = reference;
        broken[0] = bad;
        const bool single = OrmqrJudge(c, A, tau, C0, broken, Q, 0, 0, false, &ratio);
        Check(single, false, "single non-finite op1 fails");
        std::vector<float> whole(static_cast<size_t>(c.m) * c.n, bad);
        const bool every = OrmqrJudge(c, A, tau, C0, whole, Q, 0, 0, false, &ratio);
        Check(every, false, "all non-finite op1 fails");
        std::vector<float> brokenQ = Q;
        brokenQ[0] = bad;
        Check(OrmqrJudge(c, A, tau, C0, reference, brokenQ, 0, 0, false, &ratio), false,
              "non-finite explicit Q fails");
    }
    std::printf("cases=%d failures=%d\n", cases, failures);
    return failures != 0;
}
"""


def test_nonfinite_outputs_fail_the_sqrt03_verdict(tmp_path):
    """op1（被测 Sormqr 的输出）或显式 Q 含 NaN / Inf 时 OrmqrJudge 须判失败，CPU 参考输出仍判通过。"""
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++17 compiler required")
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text(ACL_STUB)
    (tmp_path / "verdict_test.cpp").write_text(VERDICT_TEST)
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
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "test" / "sormqr"),
            str(tmp_path / "verdict_test.cpp"),
            "-Wl,--gc-sections",
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "cases=10 failures=0" in run.stdout, run.stdout + run.stderr
