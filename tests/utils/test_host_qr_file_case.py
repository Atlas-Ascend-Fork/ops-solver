# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Real-QR file-mode helpers: strict sizes, storage order, CLI parsing and finite regions."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/sgels/ut/sgels_accuracy"

SOURCE = r"""#include <cstdio>
#include <limits>
#include <vector>
#include "qr_file_case.h"

int main(int argc, char** argv)
{
    int failures = 0;
    const std::string root = argv[1];
    int parsed = 0;
    const bool parsePass = QrFileCase::ParseInt("3", 1, 4, &parsed) && parsed == 3 &&
                           !QrFileCase::ParseInt("3x", 1, 4, &parsed) &&
                           !QrFileCase::ParseInt("0", 1, 4, &parsed) &&
                           !QrFileCase::ParseInt("999999999999999999999", 1, 4, &parsed) &&
                           !QrFileCase::ParseInt(nullptr, 1, 4, &parsed);
    std::printf("parse=%d\n", parsePass);
    failures += !parsePass;

    const std::vector<float> row = {1, 2, 3, 4, 5, 6};
    const std::string input = root + "/matrix.bin";
    if (!WriteFile(input.c_str(), row.data(), row.size() * sizeof(float)))
    {
        return 2;
    }
    std::vector<float> column;
    const bool readPass = QrFileCase::ReadInputMatrix(input, 2, 3, column) &&
                          column == std::vector<float>({1, 4, 2, 5, 3, 6});
    std::printf("read_transpose=%d\n", readPass);
    failures += !readPass;
    const std::string output = root + "/output.bin";
    const bool writePass = QrFileCase::WriteOutputMatrix(output, column, 2, 3);
    std::vector<float> roundTrip(6);
    size_t actual = 0;
    const bool roundTripPass = writePass && ReadFile(output, actual, roundTrip.data(), 6 * sizeof(float)) &&
                               actual == 6 * sizeof(float) && roundTrip == row;
    std::printf("round_trip=%d\n", roundTripPass);
    failures += !roundTripPass;

    const bool strictPass = !QrFileCase::ReadInputMatrix(input, 3, 3, column) &&
                            !QrFileCase::ReadInputMatrix(input, 0, 3, column);
    std::printf("strict=%d\n", strictPass);
    failures += !strictPass;

    std::vector<float> values(2 * 4, 0.0f);
    values[2] = std::numeric_limits<float>::infinity();  // 第 1 列的 padding，不写文件
    const bool paddingPass = QrFileCase::RegionFinite(values, 2, 2, 4);
    values[4] = std::numeric_limits<float>::quiet_NaN();  // 实际写出区域
    const bool finitePass = paddingPass && !QrFileCase::RegionFinite(values, 2, 2, 4);
    std::printf("finite=%d\n", finitePass);
    failures += !finitePass;

    std::printf("failures=%d\n", failures);
    return failures != 0;
}
"""


def _compile(compiler, source, binary, operator=None):
    command = [
        compiler,
        "-std=c++17",
        "-O0",
        "-I" + str(FIXTURE),
        "-I" + str(ROOT / "include"),
    ]
    if operator is not None:
        command.extend(
            ["-I" + str(ROOT / "tests" / operator), "-I" + str(ROOT / "tests/common")]
        )
    command.extend(["-I" + str(ROOT / "tests/utils"), str(source), "-o", str(binary)])
    build = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=120
    )
    assert build.returncode == 0, build.stderr


def _host_compiler():
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("Host C++17 compiler required")
    return compiler


def test_qr_file_case_helpers_execute_on_host(tmp_path):
    source = tmp_path / "file_case.cpp"
    source.write_text(SOURCE, encoding="utf-8")
    binary = tmp_path / "file_case"
    _compile(_host_compiler(), source, binary)
    run = subprocess.run(
        [str(binary), str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "parse=1" in run.stdout
    assert "read_transpose=1" in run.stdout
    assert "round_trip=1" in run.stdout
    assert "strict=1" in run.stdout
    assert "finite=1" in run.stdout


SORGQR_FILE_TEST = r"""#include <acl/acl.h>
#include <fstream>
#define main original_sorgqr_main
#include "sorgqr_test.cpp"
#undef main

int aclInit(const char*) { return 0; }
int aclFinalize() { return 0; }
int aclrtSetDevice(int device) { return device == 3 ? 0 : 1; }
int aclrtResetDevice(int device) { return device == 3 ? 0 : 1; }
int aclrtCreateStream(aclrtStream* stream)
{
    static int token = 0;
    *stream = &token;
    return 0;
}
int aclrtDestroyStream(aclrtStream) { return 0; }
aclsolverStatus_t aclsolverCreate(aclsolverHandle_t* handle)
{
    *handle = new int(1);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t handle)
{
    delete static_cast<int*>(handle);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t, aclrtStream) { return ACLSOLVER_STATUS_SUCCESS; }
aclsolverStatus_t aclsolverSorgqr_bufferSize(aclsolverHandle_t, int, int, int, const float*, int, const float*,
                                             int* lwork)
{
    *lwork = 8;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverSorgqr(aclsolverHandle_t, int m, int n, int k, float* a, int lda, const float* tau,
                                  float*, int, int* info)
{
    QrCore::Org2r(m, n, k, a, lda, tau);
    *info = 0;
    return ACLSOLVER_STATUS_SUCCESS;
}

int main()
{
    const int m = 5, n = 4, k = 2;
    std::vector<float> factors, tau;
    MakeInput(m, n, k, m, 7, factors, tau);
    std::vector<float> row;
    QrFileCase::ToRowMajor(factors, m, n, row);
    const std::string root = "./tests/sorgqr/assets/data";
    if (!WriteFile((root + "/input/A_gm.bin").c_str(), row.data(), row.size() * sizeof(float)) ||
        !WriteFile((root + "/input/tau.bin").c_str(), tau.data(), tau.size() * sizeof(float)))
    {
        return 2;
    }
    char valid[][32] = {"sorgqr_test", "--files", "5", "4", "2", "3"};
    char* argv[] = {valid[0], valid[1], valid[2], valid[3], valid[4], valid[5]};
    if (RunFileCase(6, argv) != 0)
    {
        return 3;
    }
    std::vector<float> expected = factors;
    QrCore::Org2r(m, n, k, expected.data(), m, tau.data());
    std::vector<float> actual;
    QrFileCase::ReadInputMatrix(root + "/output/Q_gm.bin", m, n, actual);
    if (actual != expected)
    {
        return 4;
    }
    char invalid[][32] = {"sorgqr_test", "--files", "5", "4x", "2", "3"};
    char* badArgv[] = {invalid[0], invalid[1], invalid[2], invalid[3], invalid[4], invalid[5]};
    if (RunFileCase(6, badArgv) != 2)
    {
        return 5;
    }
    std::printf("sorgqr_file_mode=PASS\n");
    return 0;
}
"""


def test_sorgqr_file_mode_compiles_and_executes_full_translation_unit(
    tmp_path, monkeypatch
):
    source = tmp_path / "sorgqr_file_test.cpp"
    source.write_text(SORGQR_FILE_TEST, encoding="utf-8")
    binary = tmp_path / "sorgqr_file_test"
    _compile(_host_compiler(), source, binary, "sorgqr")
    data = tmp_path / "tests/sorgqr/assets/data"
    (data / "input").mkdir(parents=True)
    (data / "output").mkdir()
    monkeypatch.chdir(tmp_path)
    run = subprocess.run(
        [str(binary)], check=False, capture_output=True, text=True, timeout=30
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "sorgqr_file_mode=PASS" in run.stdout
