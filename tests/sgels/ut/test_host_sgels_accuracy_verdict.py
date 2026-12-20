# Copyright (c) 2026 Xztxzt
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile the entire SSgels test TU; transport and outputs are CPU fixtures."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).with_name("sgels_accuracy")


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_nonfinite_solutions_and_residuals_fail(
    optimization, tmp_path, ubsan_toolchain, compile_and_run
):
    output = compile_and_run(
        tmp_path / "verdict",
        ubsan_toolchain,
        "-std=c++17",
        optimization,
        "-fno-fast-math",
        "-fsanitize=undefined",
        "-fno-sanitize-recover=all",
        "-ffunction-sections",
        "-fdata-sections",
        "-I" + str(FIXTURE),
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT / "tests/sgels"),
        str(FIXTURE / "verdict_test.cpp"),
        "-Wl,--gc-sections",
    )
    assert "cases=56 failures=0" in output


def _compile_ubsan(compiler, optimization, cpp, binary):
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            optimization,
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            str(cpp),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


DETERMINISM_FIXTURE = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using aclsolverHandle_t = void *;
using aclrtStream = void *;
using aclError = int;
using aclsolverStatus_t = int;
constexpr int ACL_SUCCESS = 0, ACLSOLVER_STATUS_SUCCESS = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 1, ACL_MEMCPY_DEVICE_TO_HOST = 2;
std::string mode;
int copy_index = 0;
int solver_calls = 0;
int free_count = 0;
struct Dev {
    float data[128] = {};
    int32_t info = 0;
    void *p = data;
    float *F() const { return static_cast<float *>(p); }
    int32_t *I() const { return static_cast<int32_t *>(p); }
    void Free() { ++free_count; }
};
void FillMatrix(std::vector<float> &v, unsigned int, int) { std::fill(v.begin(), v.end(), 1.0f); }
int AllocGeqrfSet(aclsolverHandle_t, int, int, int, size_t, Dev *, Dev *, Dev *, Dev *info) {
    info->p = &info->info;
    return 1;
}
int aclrtMemcpy(void *dst, size_t, const void *src, size_t n, int kind) {
    if (kind == ACL_MEMCPY_HOST_TO_DEVICE) {
        copy_index = 0;
        if (mode == "h2d") return 5;
    } else {
        ++copy_index;
        if (mode == "d2h" + std::to_string(copy_index)) return 5;
    }
    std::memcpy(dst, src, n);
    return ACL_SUCCESS;
}
int aclsolverSgeqrf(aclsolverHandle_t, int, int, float *a, int, float *, float *, int, int32_t *info) {
    if (mode == "solver") return 5;
    if (mode == "changed") a[0] = static_cast<float>(++solver_calls);
    *info = mode == "info" ? 1 : 0;
    return ACLSOLVER_STATUS_SUCCESS;
}
int aclrtSynchronizeStream(aclrtStream) { return mode == "sync" ? 5 : ACL_SUCCESS; }
"""


DETERMINISM_MAIN = r"""
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    mode = argv[1];
    const bool ok = ScenDeterminism(nullptr, nullptr, 2, 2, 3);
    if (free_count != (mode == "sync" ? 0 : 4)) return 2;
    return ok ? 0 : 1;
}
"""


CHAIN_FIXTURE = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
using aclsolverHandle_t = void *;
using aclrtStream = void *;
using aclError = int;
using aclsolverStatus_t = int;
constexpr int ACL_SUCCESS = 0, ACLSOLVER_STATUS_SUCCESS = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 1, ACL_MEMCPY_DEVICE_TO_HOST = 2;
constexpr int ACLSOLVER_SIDE_LEFT = 0, ACLSOLVER_OP_T = 0, ACLSOLVER_DIRECT_FORWARD = 0;
constexpr int ACLSOLVER_STOREV_COLUMNWISE = 0, ACLSOLVER_R_32F = 0;
int fail_at = 0, copies = 0;
struct Dev {
    float data[128] = {};
    int32_t info = 0;
    void *p = data;
    float *F() const { return static_cast<float *>(p); }
    int32_t *I() const { return static_cast<int32_t *>(p); }
};
struct ChainCtx {
    int m = 2, n = 2, nrhs = 2, lda = 2, ldb = 2, ldx = 2, kT = 2, ldt = 2;
    int lwG = 1, lwQ = 1, lwM = 1;
    size_t xlB = 4, glB = 4;
    Dev dA, dA2, dTau, dB, dX, dT, dWs, dWs2, dInfo;
    ChainCtx() { dInfo.p = &dInfo.info; }
};
int aclrtMemcpy(void *d, size_t, const void *s, size_t n, int) {
    if (++copies == fail_at) return 5;
    std::memcpy(d, s, n);
    return ACL_SUCCESS;
}
int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
int aclsolverSetStream(aclsolverHandle_t, aclrtStream) { return ACLSOLVER_STATUS_SUCCESS; }
int aclsolverSgeqrf(aclsolverHandle_t, int, int, float *, int, float *, float *, int, int32_t *info) {
    *info = 0;
    return ACLSOLVER_STATUS_SUCCESS;
}
template<class... T> int aclsolverSSgels(T...) { return ACLSOLVER_STATUS_SUCCESS; }
template<class... T> int aclsolverSormqr(T...) { return ACLSOLVER_STATUS_SUCCESS; }
template<class... T> int aclsolverXlarft(T...) { return ACLSOLVER_STATUS_SUCCESS; }
template<class... T> int aclsolverSorgqr(T...) { return ACLSOLVER_STATUS_SUCCESS; }
"""


CHAIN_MAIN = r"""
int main() {
    std::vector<float> a(4, 1), b(4, 1), out;
    for (int failure = 0; failure <= 6; ++failure) {
        copies = 0; fail_at = failure;
        ChainCtx ctx;
        bool ok = ChainOneRep(nullptr, nullptr, ctx, 0, a, b, &out);
        if (ok != (failure == 0)) return 10 + failure;
    }
    for (int failure = 0; failure <= 3; ++failure) {
        copies = 0; fail_at = failure;
        Dev a_dev, tau, workspace, info;
        info.p = &info.info;
        bool ok = GeqrfOnStream(nullptr, nullptr, 0, 2, 2, 2, 1, a_dev, tau, workspace, info, a, &out);
        if (ok != (failure == 0)) return 20 + failure;
    }
    return 0;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_determinism_rejects_failed_operations(
    optimization,
    tmp_path,
    ubsan_toolchain,
):
    compiler = ubsan_toolchain
    source = (ROOT / "tests/sgels/scenario_chain.inc").read_text(encoding="utf-8")
    compare_start = source.index("bool CompareWithFirstResult(")
    compare_end = source.index("\nbool ScenNoSyncChain(", compare_start)
    start = source.find("bool UploadDeterminismInput(")
    if start < 0:
        start = source.index("bool ScenDeterminism(")
    end = source.index("\nint RunScenario(", start)
    cpp = tmp_path / "determinism.cpp"
    cpp.write_text(
        DETERMINISM_FIXTURE
        + source[compare_start:compare_end]
        + source[start:end]
        + DETERMINISM_MAIN,
        encoding="utf-8",
    )
    binary = tmp_path / "determinism"
    _compile_ubsan(compiler, optimization, cpp, binary)
    for mode in (
        "ok",
        "changed",
        "h2d",
        "solver",
        "sync",
        "d2h1",
        "d2h2",
        "d2h3",
        "info",
    ):
        run = subprocess.run(
            [str(binary), mode],
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == (0 if mode == "ok" else 1), (
            mode + "\n" + run.stdout + run.stderr
        )


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_chain_and_stream_reject_failed_copies(
    optimization,
    tmp_path,
    ubsan_toolchain,
):
    compiler = ubsan_toolchain
    source = (ROOT / "tests/sgels/scenario_chain.inc").read_text(encoding="utf-8")

    def extract(name):
        signature = re.search(
            rf"(?m)^(?:bool|int|void)\s+{re.escape(name)}\s*\(",
            source,
        )
        assert signature is not None, f"Missing top-level function: {name}"
        start = signature.start()
        search_start = signature.end()
        following = re.search(
            r"(?m)^(?:bool|int|void)\s+\w+\s*\(",
            source[search_start:],
        )
        end = search_start + following.start() if following else len(source)
        return source[start:end].rstrip() + "\n"

    cpp = tmp_path / "chain.cpp"
    cpp.write_text(
        CHAIN_FIXTURE + extract("ChainOneRep") + extract("GeqrfOnStream") + CHAIN_MAIN,
        encoding="utf-8",
    )
    binary = tmp_path / "chain"
    _compile_ubsan(compiler, optimization, cpp, binary)
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr


def test_sgels_cli_checks_mode_and_arity_before_work(tmp_path, ubsan_toolchain):
    source = (ROOT / "tests/sgels/sgels_test.cpp").read_text(encoding="utf-8")
    start = source.index("int main(int argc, char **argv)")
    main = source[start:]
    stubs = """
#include <cstdio>
#include <string>
#include <vector>
using aclrtStream = void *;
using aclsolverHandle_t = void *;
int RunBadParams = 0;
int RunSingleMode(const std::string &) { std::puts("single"); return 0; }
int RunSweepMode(const std::string &, int, char **) { std::puts("sweep"); return 0; }
bool BeginTests(aclrtStream *, aclsolverHandle_t *, int *, int *, int) {
    std::puts("basic");
    return true;
}
bool RunEmpty(aclsolverHandle_t, int, int, int) { return true; }
bool RunFiniteQuotient(aclsolverHandle_t, aclrtStream) { return true; }
void RunShapeCases(aclsolverHandle_t, aclrtStream, int *, int *) {}
void TeardownAcl(aclsolverHandle_t, aclrtStream) {}
void Tally(bool, int *, int *) {}
"""
    cpp = tmp_path / "cli.cpp"
    cpp.write_text(stubs + main, encoding="utf-8")
    binary = tmp_path / "cli"
    _compile_ubsan(ubsan_toolchain, "-O0", cpp, binary)

    for args in (["sweep"], ["perfsweep"], ["unknown"], ["mem", "extra"]):
        run = subprocess.run(
            [binary, *args], capture_output=True, text=True, timeout=30
        )
        assert run.returncode == 2, (args, run.stdout, run.stderr)
        assert "Usage:" in run.stderr
        assert not run.stdout
    for args, mode in (
        ([], "basic"),
        (["mem"], "single"),
        (["scenario"], "single"),
        (["sweep", "cases.txt"], "sweep"),
        (["sweep", "cases.txt", "8"], "sweep"),
        (["perfsweep", "cases.txt"], "sweep"),
    ):
        run = subprocess.run(
            [binary, *args], capture_output=True, text=True, timeout=30
        )
        assert run.returncode == 0, (args, run.stdout, run.stderr)
        assert run.stdout.splitlines()[0] == mode


def test_scenario_success_paths_release_device_buffers():
    """scenario.inc 三个场景函数的成功路径必须 freeAll() 后再返回（!1541）。

    RestoreQOnDevice / RoundTripOnDevice / XlarftCallDevice 各自持有五个设备缓冲；
    修复前成功路径直接 return true 不释放，长时间冒烟会持续囤积设备内存（失败
    路径本就释放）。本守卫钉住成功路径的释放形态：删除任一 freeAll() 即时变红。
    """
    source = (ROOT / "tests/sgels/scenario.inc").read_text(encoding="utf-8")
    for name in ("RestoreQOnDevice", "RoundTripOnDevice", "XlarftCallDevice"):
        signature = re.search(rf"(?m)^bool {re.escape(name)}\s*\(", source)
        assert signature is not None, f"scenario.inc 缺少场景函数：{name}"
        brace = source.index("{", signature.end())
        depth = 0
        end = -1
        for idx in range(brace, len(source)):
            depth += (source[idx] == "{") - (source[idx] == "}")
            if depth == 0:
                end = idx + 1
                break
        assert end > 0, f"{name} 函数体括号不配对"
        begin = signature.start()
        block = source[begin:end]
        assert re.search(r"freeAll\(\);\s*\n\s*return true;", block), (
            f"{name} 成功路径未先 freeAll() 再 return true"
        )
