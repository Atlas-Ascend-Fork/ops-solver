# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The QR sweep parser reports whether a manifest contained a usable row."""

from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/sgels/ut/sgels_accuracy"


def test_qr_sweep_reports_no_usable_cases_as_failure(tmp_path):
    source = tmp_path / "sweep.cpp"
    source.write_text(
        '#include "qr_test_utils.h"\n'
        "int main(int, char** argv) {\n"
        "  int seen = 0;\n"
        "  bool loaded = ForEachCaseRow(argv[1], 3, [&](const auto&, int) { ++seen; });\n"
        '  std::printf("rows=%d\\n", seen);\n'
        "  return loaded ? 0 : 1;\n"
        "}\n",
        encoding="utf-8",
    )
    compiler = shutil.which("g++") or shutil.which("c++")
    assert compiler is not None, "Host C++17 compiler required"
    binary = tmp_path / "sweep"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(FIXTURE),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "tests/utils"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = tmp_path / "cases.txt"
    manifest.write_text("# test cases\n2 2\n", encoding="utf-8")
    skipped = subprocess.run(
        [str(binary), str(manifest)], capture_output=True, text=True
    )
    assert skipped.returncode == 1 and "rows=0" in skipped.stdout, skipped.stdout

    manifest.write_text("# test cases\n2 2 2\n", encoding="utf-8")
    accepted = subprocess.run(
        [str(binary), str(manifest)], capture_output=True, text=True
    )
    assert accepted.returncode == 0 and "rows=1" in accepted.stdout, accepted.stdout


PERF_STUBS = """
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using aclsolverHandle_t = void *;
using aclrtStream = void *;
constexpr int ACL_SUCCESS = 0, ACLSOLVER_STATUS_SUCCESS = 0, ACL_MEMCPY_HOST_TO_DEVICE = 1;
int loads = 0, launches = 0, fresh = 0;
float a_storage[16], tau_storage[4], ws_storage[16];
int info_storage;
struct Buffers {
    void *A = a_storage, *tau = tau_storage, *ws = ws_storage, *info = &info_storage;
    void Free() {}
};
bool InitAcl(aclrtStream *, aclsolverHandle_t *) { return true; }
void TeardownAcl(aclsolverHandle_t, aclrtStream) {}
bool GeqrfAlloc(Buffers *, size_t, int, int) { return true; }
double SafeDiv(double a, double b) { return b == 0 ? 0 : a / b; }
int aclsolverSgeqrf_bufferSize(aclsolverHandle_t, int, int, void *, int, int *lwork) {
    *lwork = 16;
    return ACLSOLVER_STATUS_SUCCESS;
}
int aclrtMemcpy(void *dest, size_t, const void *src, size_t count, int) {
    ++loads;
    std::memcpy(dest, src, count);
    return ACL_SUCCESS;
}
int aclsolverSgeqrf(aclsolverHandle_t, int, int, float *a, int, float *, float *, int, int *) {
    ++launches;
    if (a[0] != 100.0f) ++fresh;
    a[0] = 100.0f;  // emulate in-place factorization.
    return ACLSOLVER_STATUS_SUCCESS;
}
int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
"""

PERF_DRIVER = """
int main() {
    if (RunPerf(4, 4, 4, 2) != 0) return 1;
    std::printf("loads=%d launches=%d fresh=%d\\n", loads, launches, fresh);
    return 0;
}
"""


def test_sgeqrf_single_perf_reloads_input_before_each_launch(
    tmp_path, ubsan_toolchain, compile_and_run
):
    source = (ROOT / "tests/sgeqrf/sgeqrf_test.cpp").read_text(encoding="utf-8")
    start = source.find("struct GeqrfPerfInput")
    if start < 0:
        start = source.index("bool GeqrfPerfMeasure")
    end = source.index("bool GeqrfPrepareInput")
    perf = source[start:end]
    cpp = tmp_path / "perf.cpp"
    cpp.write_text(PERF_STUBS + perf + PERF_DRIVER, encoding="utf-8")
    output = compile_and_run(tmp_path / "perf", ubsan_toolchain, "-std=c++17", str(cpp))
    assert "loads=9 launches=9 fresh=9" in output


ARGINT_SOURCE = r"""
#include <climits>
#include <cstdio>

#include "qr_test_utils.h"

namespace {
void Report(const char* name, int value)
{
    std::printf("CASE %s %d\n", name, value);
    std::fflush(stdout);
}
}  // namespace

int main()
{
    const int def = 99;
    constexpr int kArgc = 12;
    char* args[kArgc] = {const_cast<char*>("42"),
                         const_cast<char*>("0"),
                         const_cast<char*>("-7"),
                         const_cast<char*>("2147483647"),
                         const_cast<char*>("-2147483648"),
                         const_cast<char*>("2147483648"),
                         const_cast<char*>("-2147483649"),
                         const_cast<char*>("999999999999999999999999999"),
                         const_cast<char*>(""),
                         const_cast<char*>("12x"),
                         const_cast<char*>("abc"),
                         nullptr};
    Report("valid_positive", ArgInt(kArgc, args, 0, def));
    Report("valid_zero", ArgInt(kArgc, args, 1, def));
    Report("valid_negative", ArgInt(kArgc, args, 2, def));
    Report("int_max", ArgInt(kArgc, args, 3, def));
    Report("int_min", ArgInt(kArgc, args, 4, def));
    Report("overflow_hi", ArgInt(kArgc, args, 5, def));
    Report("overflow_lo", ArgInt(kArgc, args, 6, def));
    Report("erange", ArgInt(kArgc, args, 7, def));
    Report("empty", ArgInt(kArgc, args, 8, def));
    Report("trailing_junk", ArgInt(kArgc, args, 9, def));
    Report("no_digits", ArgInt(kArgc, args, 10, def));
    Report("null_element", ArgInt(kArgc, args, 11, def));
    Report("idx_past_end", ArgInt(kArgc, args, kArgc + 87, def));
    Report("idx_negative", ArgInt(kArgc, args, -1, def));
    Report("argv_null", ArgInt(kArgc, nullptr, 1, def));
    return 0;
}
"""

ARGINT_EXPECTED = {
    "valid_positive": "42",
    "valid_zero": "0",
    "valid_negative": "-7",
    "int_max": "2147483647",
    "int_min": "-2147483648",
    "overflow_hi": "99",
    "overflow_lo": "99",
    "erange": "99",
    "empty": "99",
    "trailing_junk": "99",
    "no_digits": "99",
    "null_element": "99",
    "idx_past_end": "99",
    "idx_negative": "99",
    "argv_null": "99",
}


# ArgInt 回归细节：超出 int 范围（INT_MAX+1 / INT_MIN-1）、ERANGE 超长串、越界与负索引、
# 空 argv、空元素、空串、尾随 junk、无数字一律回退默认值 99；范围内的合法整数原样返回。
def test_argint_falls_back_on_overflow_bad_index_and_null_argv(
    tmp_path, compile_and_run
):
    """ArgInt 边界回归：非法输入一律回退默认值，合法整数原样返回。"""
    source = tmp_path / "argint.cpp"
    source.write_text(ARGINT_SOURCE, encoding="utf-8")
    compiler = shutil.which("g++") or shutil.which("c++")
    assert compiler is not None, "Host C++17 compiler required"
    output = compile_and_run(
        tmp_path / "argint",
        compiler,
        "-std=c++17",
        "-I" + str(FIXTURE),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT / "tests/utils"),
        str(source),
    )
    got = {}
    for line in output.splitlines():
        if line.startswith("CASE "):
            name, value = line.split()[1:3]
            got[name] = value
    assert got == ARGINT_EXPECTED, f"unexpected ArgInt results: {got}"
