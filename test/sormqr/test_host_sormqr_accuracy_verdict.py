# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""sormqr_test 的 SQRT03 判据对非有限输出的裁决：整个测试 TU 在 Host 编译，直接调用判据函数。"""

from common.qr_verdict import run_qr_program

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
    std::printf("cases=%d failures=%d\n", checks.cases, checks.failures);
    return checks.failures != 0;
}
"""


def test_nonfinite_outputs_fail_the_sqrt03_verdict(tmp_path, compile_and_run):
    """op1（被测 Sormqr 的输出）或显式 Q 含 NaN / Inf 时 OrmqrJudge 须判失败，CPU 参考输出仍判通过。"""
    output = run_qr_program(tmp_path, compile_and_run, "sormqr", VERDICT_TEST)
    assert "cases=10 failures=0" in output, output
