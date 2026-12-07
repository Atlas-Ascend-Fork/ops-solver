# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：lu_verify_utils.load_pivots 的主元校验（issue #636）。"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from test_getrs_cleanup import ACL_STUB

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test" / "utils"))
from lu_verify_utils import load_pivots

ROOT = Path(__file__).resolve().parents[2]


def _write_pivots(values, path):
    np.asarray(values, dtype=np.int32).tofile(path)


def test_valid_pivots():
    n = 4
    raw = [1, 2, 3, 4]  # 1-based identity
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "W.bin")
        _write_pivots(raw, path)
        piv = load_pivots(path, n)
        np.testing.assert_array_equal(piv, [0, 1, 2, 3])  # 0-based


def test_swapped_pivots():
    n = 4
    raw = [2, 3, 3, 4]  # 1-based LAPACK ipiv：部分主元合法序列
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "W.bin")
        _write_pivots(raw, path)
        piv = load_pivots(path, n)
        np.testing.assert_array_equal(piv, [1, 2, 2, 3])


def test_zero_pivot_rejected():
    n = 4
    raw = [0, 2, 3, 4]  # 0 is invalid (1-based contract)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "W.bin")
        _write_pivots(raw, path)
        with pytest.raises(ValueError, match="invalid pivot at index 0: 0"):
            load_pivots(path, n)


def test_out_of_range_pivot_rejected():
    n = 4
    raw = [1, 2, 3, 5]  # 5 > n=4
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "W.bin")
        _write_pivots(raw, path)
        with pytest.raises(ValueError, match="invalid pivot at index 3: 5"):
            load_pivots(path, n)


def test_backward_pivot_rejected():
    n = 4
    raw = [2, 1, 3, 4]  # index 1 的主元 1 小于 i+1=2，不是合法的 LAPACK ipiv 序列
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "W.bin")
        _write_pivots(raw, path)
        with pytest.raises(ValueError, match="invalid pivot at index 1: 1"):
            load_pivots(path, n)


# ---- 三角求解入口（aclsolverSgetrs / aclsolverCgetrs）的入参守卫（#265 / #266 / #277 / #299 / #311 / #362）----
# test_getrs_cleanup.py 只覆盖空句柄 / 未绑定流、Device 缓冲与分配失败路径；这里复用它的 ACL 桩编译整个翻译单元。
# 每场景一行 RESULT <场景> <status> <分配次数> <kernel 次数> <info>（info 哨兵 -99 表示 Host 未回写）。
DRIVER = r"""
#include "src/OPERATOR/OPERATOR_host.cpp"
unsigned g_cores = 2; static int g_kernels = 0, g_token = 0, g_streamFailure = 0;
void OPERATOR_kernel_do(int, int, int, int, int, int, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                       uint8_t*, uint8_t*COMPLEX_ARGUMENT, uint32_t, void*) { ++g_kernels; }
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream) {
    *stream = &g_token;  // 句柄视为已绑定流；g_streamFailure 非零时模拟流查询失败
    return static_cast<aclsolverStatus_t>(g_streamFailure);
}
int main() {
    static VALUE_TYPE g_a[1 << 15], g_b[1 << 15]; static int32_t g_pivots[8193];
    for (int i = 0; i < 8193; ++i) g_pivots[i] = 1;
    for (int mode = 0; mode < 17; ++mode) {
        g_kernels = 0; g_streamFailure = 0; g_cores = 2; const int before = allocations;
        int64_t n = 2, nrhs = 2, lda = 2, ldb = 2, trans = 0;
        VALUE_TYPE* a = g_a; int32_t* ipiv = g_pivots, info = -99, *infoPtr = &info;  // 场景 1 / 12~14 重新赋值
        if (mode == 1) { n = lda = 8193; a = (VALUE_TYPE*)std::calloc(n * lda, sizeof(VALUE_TYPE)); }  // n 超上限
        if (mode == 2) nrhs = ldb = 8193;  // nrhs 超上限
        if (mode == 3) lda = 1; if (mode == 4) ldb = 1;  // lda < n / ldb < nrhs
        if (mode == 5) { n = nrhs = 1; lda = GAP + 2; }  // lda - n 超行间隙
        if (mode == 6) { n = nrhs = 1; ldb = GAP + 2; }  // ldb - nrhs 超行间隙
        if (mode == 7) { n = 1; nrhs = 4097; ldb = nrhs + 4096; }  // nrhs > 4096 的更紧行间隙
        if (mode == 8) trans = 2; if (mode == 9) trans = 3;  // trans=2 仅 cgetrs 合法；trans=3 均非法
        if (mode == 10) ipiv[1] = 0; if (mode == 11) ipiv[1] = 3;  // ipiv 元素 < 1 / > n
        if (mode == 12) a = nullptr; if (mode == 13) ipiv = nullptr; if (mode == 14) infoPtr = nullptr;  // 空指针
        if (mode == 15) g_cores = 0; if (mode == 16) g_streamFailure = 107;  // 核数为 0；流查询失败
        const int status = API(&g_kernels, trans, n, nrhs, a, lda, ipiv, g_b, ldb, infoPtr);
        g_pivots[1] = 1; std::printf("RESULT %d %d %d %d %d\n", mode, status, allocations - before, g_kernels, info);
    }
}
"""
FLAVOURS = {
    "sgetrs": ("float", "", "16383"),
    "cgetrs": ("aclFloatComplex", ", uint8_t*", "8191"),
}
GETRS_PLATFORM_STUB = (
    "#pragma once\nextern unsigned g_cores;\nnamespace platform_ascendc { struct PlatformAscendCManager {\n"
    "static PlatformAscendCManager* GetInstance() { static PlatformAscendCManager i; return &i; }\n"
    "unsigned GetCoreNumAic() { return g_cores; } }; }\n"
)


@pytest.fixture(scope="module", params=["sgetrs", "cgetrs"])
def getrs_guards(request, tmp_path_factory):
    """Compile one getrs Host translation unit against ACL_STUB and map every scenario to its RESULT fields."""
    compiler = shutil.which("g++") or pytest.skip("Host g++ is required")
    op = request.param
    stubs = tmp_path_factory.mktemp(op)
    (stubs / "acl").mkdir()
    (stubs / "tiling/platform").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(ACL_STUB, encoding="utf-8")
    (stubs / "acl/acl_rt.h").write_text('#include "acl.h"\n', encoding="utf-8")
    (stubs / "securec.h").write_text("#pragma once\n", encoding="utf-8")
    platform = stubs / "tiling/platform/platform_ascendc.h"
    platform.write_text(GETRS_PLATFORM_STUB, encoding="utf-8")
    body = DRIVER.replace("OPERATOR", op).replace("API", "aclsolver" + op.capitalize())
    for key, value in zip(("VALUE_TYPE", "COMPLEX_ARGUMENT", "GAP"), FLAVOURS.get(op)):
        body = body.replace(key, value)
    (stubs / "check.cpp").write_text(body, encoding="utf-8")
    exe = stubs / "check"
    inc = ["-I" + str(stubs), "-I" + str(ROOT / "include"), "-I" + str(ROOT)]
    cmd = [compiler, "-std=c++17", *inc, str(stubs / "check.cpp"), "-o", str(exe)]
    subprocess.run(cmd, check=True)
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.splitlines() if line[:6] == "RESULT"]
    results = {int(row[1]): " ".join(row[2:]) for row in rows}
    return results, dict(enumerate(GETRS_EXPECTED.get(op).split("|")))


# 场景 → 期望的 RESULT 字段。0：正向对照；1~4：n / nrhs 超 8192、lda<n、ldb<nrhs；5 / 6：lda - n / ldb - nrhs 超行间隙
# （cgetrs 8191、sgetrs 16383）；7：nrhs>4096 时 cgetrs 的 ldb - nrhs 须 <= 4095（sgetrs 照常执行）；8 / 9：trans=2 仅
# cgetrs 合法、trans=3 均非法；10~14：ipiv 元素越界回写 -4、A / ipiv / info 为空；15：核数为 0；16：流查询失败原样透传。
REJECT = "1 0 0 -99|"
TAIL = "1 0 0 -4|1 0 0 -4|" + REJECT * 3 + "2 0 0 -99|107 0 0 -99"
GETRS_EXPECTED = {
    "sgetrs": "0 6 1 0|" + REJECT * 6 + "0 6 1 0|" + REJECT * 2 + TAIL,
    "cgetrs": "0 8 1 0|" + REJECT * 7 + "0 8 1 0|" + REJECT + TAIL,
}


@pytest.mark.parametrize("mode", range(17))
def test_getrs_entry_guards(getrs_guards, mode):
    # 守卫被回退时：越界形状 / 非法 trans / 越界 ipiv 不再被拒而直接上传下发，空指针被解引用，核数 0 / 流查询失败被吞。
    results, expected = getrs_guards
    assert results.get(mode) == expected.get(mode)
