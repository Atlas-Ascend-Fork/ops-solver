# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：lu_verify_utils.contract_warning 与 resolve_data_dir（issue #640）。"""

import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "utils"))
from lu_verify_utils import contract_warning, resolve_data_dir


def test_contract_warning_within_limit_no_log(caplog):
    with caplog.at_level("WARNING"):
        contract_warning(32, 32, 8192, "docs/zh/sgetrs.md")
    assert len(caplog.records) == 0, "within limit should not warn"


# 入参必须真正越过上限（docs/zh/sgetrs.md 规定 n、nrhs 取值范围为 [1, 8192]），
# 否则告警分支不会进入，用例对 contract_warning 的判定逻辑没有区分力。
@pytest.mark.parametrize(
    "n,nrhs",
    [
        (8193, 2),
        (2, 8193),
        (8193, 8193),
    ],
)
def test_contract_warning_over_limit_warns(caplog, n, nrhs):
    with caplog.at_level(logging.WARNING):
        contract_warning(n, nrhs, 8192, "docs/zh/sgetrs.md")
    warnings = []
    for record in caplog.records:
        if record.levelno == logging.WARNING:
            warnings.append(record)
    assert len(warnings) == 1, "over-limit call must emit exactly one warning"
    message = warnings[0].getMessage()
    assert "n=%d, nrhs=%d" % (n, nrhs) in message
    assert "exceed the interface contract limit 8192" in message
    assert "docs/zh/sgetrs.md" in message


def test_resolve_data_dir_fallback(tmp_path, monkeypatch):
    # cwd 无 test/sgetrs/data → 回退 caller 所在目录
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    caller = str(tmp_path / "test/sgetrs/data/verify_result.py")
    result = resolve_data_dir("test/sgetrs/data", caller)
    assert result.endswith("test/sgetrs/data/")


def test_resolve_data_dir_cwd_layout(tmp_path, monkeypatch):
    # cwd 有 test/sgetrs/data → 用 cwd 布局
    layout = tmp_path / "test/sgetrs/data"
    layout.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    result = resolve_data_dir("test/sgetrs/data", "/anywhere/verify.py")
    assert result.endswith("test/sgetrs/data/")


# ---- aclsolverSgetri 执行入口的形状 / Device / 工作区守卫（src/sgetri/sgetri_host.cpp）----
# 被测源码自匿名命名空间起的入口文本（InverseArgument / LaunchInverse / aclsolverSgetri）原样拼到精简桩上
# 编译：real_lu 校验器与 kernel 换成计数桩，每个场景输出一行
# RESULT <场景> <status> <info> <回写次数> <校验次数> <kernel 次数>。场景 0~12 依次为 n < 0、n > 4096、A 为 Host 指针、
# lda < n、blocked 行间隙超 16383、devIpiv 为 Host 指针、Workspace 为 Host 指针、Lwork 不足、devInfo 为 Host 指针、
# n = 0、合法 n = 8（small）、合法 n = 64（blocked）、Workspace 落在 A 区间内（重叠；Overlap 桩按区间相交判断）。
SGETRI_SOURCE = Path(__file__).resolve().parents[2] / "src/sgetri/sgetri_host.cpp"
SGETRI_STUB = r"""#include <algorithm>
#include <cstdio>
using aclsolverHandle_t = void *; using aclrtStream = void *; using V = void *; using C = const void *;
enum aclsolverStatus_t { ACLSOLVER_STATUS_SUCCESS = 0, ACLSOLVER_STATUS_INVALID_VALUE = 3,
                          ACLSOLVER_STATUS_EXECUTION_FAILED = 5 };
static float g_a[1 << 12], g_ws[1 << 12], g_host_a[4], g_host_ws[4];
static int g_piv[64], g_info[1], g_host_piv[4], g_host_info[1], g_h = 0;
static int g_fills = 0, g_checks = 0, g_kernels = 0;
static const void *g_device[] = {g_a, g_ws, g_piv, g_info, g_a + 32};  // 在表内的指针视为 Device，g_host_* 视为 Host
void real_lu_fill_info_do(void* info, int count, int value, aclrtStream) { ++g_fills; *(int*)info = value; }
#define STUB(name, arguments) void name arguments { ++g_kernels; }
STUB(real_lu_inverse_do, (C, C, C, V, int, int, int, int, bool, bool, aclrtStream))
STUB(real_lu_small_do, (C, V, C, V, int, int, bool, bool, aclrtStream))
STUB(real_lu_copy_do, (C, V, C, int, int, aclrtStream))
int real_lu_blocked_inverse_do(C, C, C, V, V, int, int, int, int, bool, bool, aclrtStream) { ++g_kernels; return 0; }
namespace real_lu
{
inline aclrtStream Stream(aclsolverHandle_t handle) { return handle; }
inline bool Device(const void *pointer) { return std::find(g_device, g_device + 5, pointer) != g_device + 5; }
inline bool Overlap(const void *p, std::size_t pn, const void *q, std::size_t qn) {  // 同 real_lu_runtime.h
    auto x = (unsigned long long)p, y = (unsigned long long)q;
    if (x <= y) return y - x < pn;
    return x - y < qn; }
#define OK(name, args, ...) inline aclsolverStatus_t name args{__VA_ARGS__; return ACLSOLVER_STATUS_SUCCESS; }
OK(GuardStream, (aclsolverHandle_t, aclrtStream &), )
OK(Launched, (), )
OK(EmptyInfo, (aclsolverHandle_t handle, int *info, int count), real_lu_fill_info_do(info, count, 0, handle))
inline aclsolverStatus_t Invalid(aclsolverHandle_t handle, int *info, int count, int argument)
{
    if (Device(info)) real_lu_fill_info_do(info, count, -argument, handle);
    return ACLSOLVER_STATUS_INVALID_VALUE;
}
inline bool BlockedInverse(int n) { return n > 32; } inline int InverseWorkspace(int n) { return n * n; } // 需求=n*n（桩）
OK(CheckSingle, (aclsolverHandle_t, int, int, float *, int, int *, float *, int, int *, bool), ++g_checks)
OK(CheckPivots, (aclsolverHandle_t, const int *, int, int *, int, bool *), ++g_checks)
OK(CheckFinite, (aclsolverHandle_t, C, int, int, int, int, bool, int *, int), ++g_checks)
}  // namespace real_lu
#include "sgetri_entry.inc"
int main()
{
    for (int mode = 0; mode < 13; ++mode)
    {
        g_fills = g_checks = g_kernels = 0;
        aclsolverHandle_t handle = &g_h; int n = 8, lda = 8, lwork = 1 << 20;  // Lwork 缺省充足
        auto *a = g_a, *work = g_ws;
        auto *piv = g_piv, *info = g_info;
        switch (mode)
        {
            case 0: n = -1; break; case 1: n = lda = 4097; break; case 2: a = g_host_a; break; case 3: lda = 7; break;
            case 4: n = 64; lda = 16448; break; case 5: piv = g_host_piv; break; case 6: work = g_host_ws; break;
            case 7: lwork = 63; break; case 8: info = g_host_info; break; case 9: n = 0; break; case 10: break;
            case 11: n = lda = 64; break; case 12: work = g_a + 32; break;
        }
        g_info[0] = g_host_info[0] = -99;  // info 哨兵：未回写时保持不变
        auto status = aclsolverSgetri(handle, n, a, lda, piv, work, lwork, info);
        std::printf("RESULT %d %d %d %d %d %d\n", mode, int(status), *info, g_fills, g_checks, g_kernels);
    }
}
"""
SGETRI_CASES = (
    "0 3 -1 1 0 0|1 3 -1 1 0 0|2 3 -2 1 0 0|3 3 -3 1 0 0|4 3 -3 1 0 0|"
    "5 3 -4 1 0 0|6 3 -5 1 0 0|7 3 -6 1 0 0|8 3 -99 0 0 0|9 0 0 1 0 0|"
    "10 0 -99 0 3 2|11 0 -99 0 3 1|12 3 -5 1 0 0"
)


@pytest.fixture(scope="module")
def sgetri_entry(tmp_path_factory):
    """Splice the real sgetri entry text onto the stub, compile, run, and map each scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("g++ required")
    text = SGETRI_SOURCE.read_text(encoding="utf-8")
    start = text.index("namespace\n{")
    tmp = tmp_path_factory.mktemp("sgetri_entry")
    (tmp / "sgetri_entry.inc").write_text(text[start:], encoding="utf-8")
    (tmp / "sgetri_driver.cpp").write_text(SGETRI_STUB, encoding="utf-8")
    exe = str(tmp / "sgetri_entry")
    cmd = [compiler, "-std=c++17", "-I.", "sgetri_driver.cpp", "-o", "sgetri_entry"]
    subprocess.run(cmd, cwd=tmp, check=True)
    run = subprocess.run([exe], capture_output=True, text=True, check=True)
    return {" ".join(line.split()[1:]) for line in run.stdout.splitlines()}


@pytest.mark.parametrize("case", SGETRI_CASES.split("|"))
def test_sgetri_entry_guards(sgetri_entry, case):
    """非法入参被入口守卫拒绝、按参数序号回写 devInfo、不进入后续校验也不下发 kernel；空问题与合法形状照常放行。"""
    assert case in sgetri_entry, case
