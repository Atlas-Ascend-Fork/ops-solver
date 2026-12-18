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
