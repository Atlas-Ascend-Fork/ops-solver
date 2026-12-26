# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""sormqr_test 的 SQRT03 裁决、BuildQ 回读拒绝、RunEmpty 释放与函数规模守卫。"""

from pathlib import Path

from common.qr_verdict import run_qr_program

ROOT = Path(__file__).resolve().parents[3]

# sormqr_test.cpp 的判据函数在匿名命名空间里，整文件包含后直接调用；main 改名以免重名
VERDICT_TEST = r"""#include <limits>
#include <acl/acl.h>
#define main original_sormqr_main
#include "sormqr_test.cpp"
#undef main

#include "qr_verdict_checks.h"

int main()
{
    QrVerdictChecks checks;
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
    checks.Check(passed, true, "CPU reference passes");
    for (float bad : {nan, inf, -inf})
    {
        // 单个非有限值：与它同列的其余误差再大也被整列丢弃
        std::vector<float> broken = reference;
        broken[0] = bad;
        const bool single = OrmqrJudge(c, A, tau, C0, broken, Q, 0, 0, false, &ratio);
        checks.Check(single, false, "single non-finite op1 fails");
        std::vector<float> whole(static_cast<size_t>(c.m) * c.n, bad);
        const bool every = OrmqrJudge(c, A, tau, C0, whole, Q, 0, 0, false, &ratio);
        checks.Check(every, false, "all non-finite op1 fails");
        std::vector<float> brokenQ = Q;
        brokenQ[0] = bad;
        checks.Check(OrmqrJudge(c, A, tau, C0, reference, brokenQ, 0, 0, false, &ratio), false,
              "non-finite explicit Q fails");
    }
    // A zero tau makes Q the identity even when k = 1.
    const MCase small{ACLSOLVER_SIDE_LEFT, ACLSOLVER_OP_N, 4, 1, 1, 4, 4};
    const std::vector<float> factor{1, 0, 0, 0}, zeroTau{0}, zeros(4, 0);
    const std::vector<float> tiny{std::numeric_limits<float>::min(), 0, 0, 0};
    const std::vector<float> identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    auto judge = [&](const std::vector<float> &input, const std::vector<float> &output) {
        return OrmqrJudge(small, factor, zeroTau, input, output, identity, 0, 0, false, &ratio);
    };
    checks.Check(judge(tiny, tiny), true, "preserve the smallest normal input");
    checks.Check(judge(tiny, zeros), false, "reject a dropped normal input");
    checks.Check(judge(zeros, zeros), true, "preserve zero input");
    checks.Check(judge(zeros, tiny), false, "reject nonzero output for zero input");
    std::printf("cases=%d failures=%d\n", checks.cases, checks.failures);
    return checks.failures != 0;
}
"""


def test_nonfinite_outputs_fail_the_sqrt03_verdict(tmp_path, compile_and_run):
    """op1（被测 Sormqr 的输出）或显式 Q 含 NaN / Inf 时 OrmqrJudge 须判失败，CPU 参考输出仍判通过。"""
    output = run_qr_program(tmp_path, compile_and_run, "sormqr", VERDICT_TEST)
    assert "cases=14 failures=0" in output, output


# OrmqrBuildQ / RunEmpty 在匿名命名空间里，整文件包含后直接调用；sorgqr / sormqr 入口打桩为成功，
# 用桩的故障开关让指定方向的拷贝失败
BUILD_Q_TEST = r"""#include <acl/acl.h>
#define main original_sormqr_main
#include "sormqr_test.cpp"
#undef main

aclsolverStatus_t aclsolverSorgqr(aclsolverHandle_t, int, int, int, float*, int, const float*, float*, int, int*)
{
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSormqr_bufferSize(aclsolverHandle_t, aclsolverSideMode_t, aclsolverOperation_t, int, int,
                                             int, const float*, int, const float*, const float*, int, int* lwork)
{
    *lwork = 0;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSormqr(aclsolverHandle_t, aclsolverSideMode_t, aclsolverOperation_t, int, int, int,
                                  const float*, int, const float*, float*, int, float*, int, int*)
{
    return ACLSOLVER_STATUS_SUCCESS;
}

int main()
{
    int failures = 0;
    const MCase c{ACLSOLVER_SIDE_LEFT, ACLSOLVER_OP_N, 8, 4, 3, 8, 8};
    std::vector<float> A, tau, C0;
    MakeInput(true, c.m, c.n, c.k, c.lda, c.ldc, 1, A, tau, C0);
    const int nq = c.Nq();
    Buffers buf;
    if (!AllocFor(buf, A.size(), tau.size(), C0.size(), static_cast<size_t>(nq) * nq, 64))
    {
        std::printf("alloc failed\n");
        return 2;
    }
    std::vector<float> Q;
    if (!OrmqrBuildQ(nullptr, nullptr, c, buf, A, 64, &Q))
    {
        ++failures;
        std::printf("FAILED build Q succeeds without fault\n");
    }
    // 显式 Q 回读（D2H）失败：不得把没读回来的 Q 当作有效结果交给判据
    g_failMemcpyDir = ACL_MEMCPY_DEVICE_TO_HOST;
    if (OrmqrBuildQ(nullptr, nullptr, c, buf, A, 64, &Q))
    {
        ++failures;
        std::printf("FAILED build Q must fail when the D2H copy fails\n");
    }
    // 对照：上传（H2D）失败同样被拒绝
    g_failMemcpyDir = ACL_MEMCPY_HOST_TO_DEVICE;
    if (OrmqrBuildQ(nullptr, nullptr, c, buf, A, 64, &Q))
    {
        ++failures;
        std::printf("FAILED build Q must fail when the H2D copy fails\n");
    }
    g_failMemcpyDir = -1;
    buf.Free();
    // RunEmpty：devInfo 上传失败时返回 false，且已分配的 info 必须释放（不留设备内存泄漏）
    g_failMemcpyDir = ACL_MEMCPY_HOST_TO_DEVICE;
    if (RunEmpty(nullptr, 0, 0, 0))
    {
        ++failures;
        std::printf("FAILED empty problem must fail when the info upload fails\n");
    }
    if (!g_liveAllocations.empty())
    {
        ++failures;
        std::printf("FAILED empty problem leaks %zu device allocation(s) after the upload failure\n",
                    g_liveAllocations.size());
    }
    g_failMemcpyDir = -1;
    std::printf("failures=%d\n", failures);
    return failures != 0;
}
"""


def test_build_q_rejects_failed_readback(tmp_path, compile_and_run):
    """OrmqrBuildQ 上传/回读失败须拒绝；RunEmpty 失败不遗留设备分配。"""
    output = run_qr_program(tmp_path, compile_and_run, "sormqr", BUILD_Q_TEST)
    assert "failures=0" in output, output


def test_tiny_case_measurement_stays_within_function_size_limit():
    """把单次设备执行与测量编排分开，避免 codecheck 的 NBNC > 50 回归。"""
    lines = (ROOT / "tests/sormqr/sormqr_test.cpp").read_text().splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if line.startswith("int MeasureSingleTinyCase(")
    )
    depth = 0
    end = start
    for end in range(start, len(lines)):
        depth += lines[end].count("{") - lines[end].count("}")
        if depth == 0 and end > start:
            break
    body_start = start + 1
    body = [
        line
        for line in lines[body_start:end]
        if line.strip() and not line.strip().startswith("//")
    ]
    assert len(body) <= 50
    assert any(
        "RunTinyCaseOnce(handle, stream, t, buf, lwork)" in line for line in body
    )
    assert any(line.startswith("bool RunTinyCaseOnce(") for line in lines[:start])
