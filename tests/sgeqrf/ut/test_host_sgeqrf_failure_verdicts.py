# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""sgeqrf_test 的失败路径：SQRT01 对非有限 tau/输出的裁决、perf 模式内核失败的退出码、
perfsweep 对空清单与跑不动行的裁决。
"""

from common.qr_verdict import run_qr_program

# SQRT01 判据与两个裁决入口都在匿名命名空间里，整文件包含后直接调用；main 改名以免重名
VERDICT_TEST = r"""#include <limits>
#include <acl/acl.h>
#define main original_sgeqrf_main
#include "sgeqrf_test.cpp"
#undef main

#include "qr_verdict_checks.h"

int main()
{
    QrVerdictChecks checks;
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
    checks.Check(std::isfinite(ratioCpu), true, "cpu reference ratio is finite");
    for (float bad : {nan, inf, -inf})
    {
        // tau 含非有限值：Sqrt01 不得把它从 max 归约里丢掉后仍给出有限 ratio
        std::vector<float> badTau = tauRef;
        badTau[0] = bad;
        checks.Check(std::isfinite(Sqrt01(m, n, lda, Aorig, Aref, badTau)), false, "Sqrt01 rejects non-finite tau");
        // A 的被引用三角含非有限值
        std::vector<float> badA = Aref;
        badA[0] = bad;
        checks.Check(std::isfinite(Sqrt01(m, n, lda, Aorig, badA, tauRef)), false, "Sqrt01 rejects non-finite A");
        for (int which = 0; which < 2; ++which)
        {
            const std::vector<float> &badOutA = which == 0 ? Aref : badA;
            const std::vector<float> &badOutTau = which == 0 ? badTau : tauRef;
            std::vector<float> outA[2] = {badOutA, badOutA}, outTau[2] = {badOutTau, badOutTau};
            checks.Check(GeqrfSweepVerify(m, n, lda, k, 48, Ah, Aorig, outA, outTau, 0, &exact), false,
                  "sweep verify rejects non-finite output");
            GeqrfRepState state;
            bool ok = true;
            GeqrfJudgeRep(m, n, lda, k, Aorig, badOutA, badOutTau, Aref, tauRef, 1.0e30, 0, &state, &ok);
            checks.Check(ok, false, "judge rep rejects non-finite output");
        }
    }
    // 对照：参考输出在两个裁决入口都判通过
    {
        std::vector<float> outA[2] = {Aref, Aref}, outTau[2] = {tauRef, tauRef};
        checks.Check(GeqrfSweepVerify(m, n, lda, k, 48, Ah, Aorig, outA, outTau, 0, &exact), true,
              "sweep verify passes the reference");
        GeqrfRepState state;
        bool ok = true;
        GeqrfJudgeRep(m, n, lda, k, Aorig, Aref, tauRef, Aref, tauRef, 1.0e30, 0, &state, &ok);
        checks.Check(ok, true, "judge rep passes the reference");
    }
    std::printf("cases=%d failures=%d\n", checks.cases, checks.failures);
    return checks.failures != 0;
}
"""


def test_nonfinite_tau_and_outputs_fail_the_sqrt01_verdict(tmp_path, compile_and_run):
    """tau 或被测 A 含 NaN / Inf 时 SQRT01 判据须判失败（ratio 非有限），CPU 参考输出仍判通过。"""
    output = run_qr_program(tmp_path, compile_and_run, "sgeqrf", VERDICT_TEST)
    assert "cases=21 failures=0" in output, output


# 会话与执行入口打桩（含 g_execStatus 开关）：PERF_TEST / PERF_SWEEP_TEST 共用——
# 同一文件里重复写两份会被 CodeCheck 重复代码规则拦下。
SESSION_STUBS = r"""namespace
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
"""

# RunPerf 在匿名命名空间外（非 static），整文件包含后直接调用；执行入口按开关返回错误
PERF_TEST = (
    r"""#include <acl/acl.h>
#define main original_sgeqrf_main
#include "sgeqrf_test.cpp"
#undef main

"""
    + SESSION_STUBS
    + r"""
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
)


def test_perf_mode_fails_when_the_kernel_fails(tmp_path, compile_and_run):
    """perf 模式下执行入口返回错误或流同步失败时 RunPerf 须返回非 0，内核成功时返回 0。"""
    output = run_qr_program(tmp_path, compile_and_run, "sgeqrf", PERF_TEST)
    assert "failures=0" in output, output


# RunPerfSweep 与 RunPerf 同理：整文件包含后直接调用；会话与执行入口打桩复用 SESSION_STUBS。
# 用例清单用 mkstemp 现建——测试进程 cwd 是仓库根，不能往里落文件。
PERF_SWEEP_TEST = (
    r"""#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#define main original_sgeqrf_main
#include "sgeqrf_test.cpp"
#undef main

"""
    + SESSION_STUBS
    + r"""
namespace
{
/// 现建一份临时清单并返回路径（调用方负责移除）。
std::string WriteManifest(const char *text)
{
    char name[] = "/tmp/sgeqrf_perfsweep_XXXXXX";
    const int fd = mkstemp(name);
    if (fd < 0)
    {
        std::printf("FAILED mkstemp\n");
        std::exit(1);
    }
    std::FILE *f = fdopen(fd, "w");
    if (f == nullptr)
    {
        std::printf("FAILED fdopen\n");
        std::exit(1);
    }
    std::fputs(text, f);
    std::fclose(f);
    return std::string(name);
}
}  // namespace

int main()
{
    int failures = 0;
    aclrtStream stream = nullptr;
    aclsolverHandle_t handle = nullptr;
    if (!InitAcl(&stream, &handle))
    {
        std::printf("FAILED InitAcl under stubs\n");
        return 1;
    }
    const std::string empty = WriteManifest("# only comments\n");
    if (RunPerfSweep(handle, stream, empty.c_str(), 0) == 0)
    {
        ++failures;
        std::printf("FAILED perfsweep returns 0 on an empty manifest\n");
    }
    const std::string shortOnly = WriteManifest("8 8\n8 8\n");
    if (RunPerfSweep(handle, stream, shortOnly.c_str(), 0) == 0)
    {
        ++failures;
        std::printf("FAILED perfsweep returns 0 when every row is too short\n");
    }
    const std::string good = WriteManifest("8 8 8 1000.0\n8 12 12 1000.0\n");
    if (RunPerfSweep(handle, stream, good.c_str(), 0) != 0)
    {
        ++failures;
        std::printf("FAILED perfsweep rejects a valid manifest\n");
    }
    const std::string mixed = WriteManifest("8 8 8 1000.0\n8 8\n");
    if (RunPerfSweep(handle, stream, mixed.c_str(), 0) == 0)
    {
        ++failures;
        std::printf("FAILED perfsweep ignores a too-short row mixed with valid ones\n");
    }
    TeardownAcl(handle, stream);
    for (const std::string *p : {&empty, &shortOnly, &good, &mixed})
    {
        std::remove(p->c_str());
    }
    std::printf("failures=%d\n", failures);
    return failures != 0;
}
"""
)


def test_perf_sweep_fails_when_no_case_is_judged(tmp_path, compile_and_run):
    """空清单、全部行过短、有效行混过短行的 perfsweep 都不得返回 0；有效清单仍返回 0。"""
    output = run_qr_program(tmp_path, compile_and_run, "sgeqrf", PERF_SWEEP_TEST)
    assert "failures=0" in output, output
