# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Execute the complete complex-QR declared file entries with Host transport stubs."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]

DRIVER = r"""#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#define main complex_qr_declared_main
#include OPERATOR_SOURCE
#undef main

int g_solverMode = 0;
int g_applyCalls = 0;
int g_generateCalls = 0;
int g_solveCalls = 0;
aclsolverSideMode_t g_lastSide = ACLSOLVER_SIDE_LEFT;
aclsolverOperation_t g_lastTrans = ACLSOLVER_OP_N;

int aclInit(const char *) { return 0; }
int aclFinalize() { return 0; }
int aclrtSetDevice(int device) { return device == 3 ? 0 : 1; }
int aclrtResetDevice(int) { return 0; }
int aclrtCreateStream(aclrtStream *stream)
{
    static int token = 0;
    *stream = &token;
    return 0;
}
int aclrtDestroyStream(aclrtStream) { return 0; }
aclsolverStatus_t aclsolverCreate(aclsolverHandle_t *handle)
{
    static int token = 0;
    *handle = &token;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverDestroy(aclsolverHandle_t) { return ACLSOLVER_STATUS_SUCCESS; }
aclsolverStatus_t aclsolverSetStream(aclsolverHandle_t, aclrtStream stream)
{
    return stream == nullptr ? ACLSOLVER_STATUS_INVALID_VALUE : ACLSOLVER_STATUS_SUCCESS;
}

aclsolverStatus_t aclsolverCgeqrf_bufferSize(aclsolverHandle_t, int, int, aclsolverFloatComplex *, int, int *work)
{
    *work = 1;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCgeqrf(aclsolverHandle_t, int, int, aclsolverFloatComplex *, int,
                                  aclsolverFloatComplex *, aclsolverFloatComplex *, int, int *)
{
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCungqr_bufferSize(aclsolverHandle_t, int, int, int,
                                              const aclsolverFloatComplex *, int,
                                              const aclsolverFloatComplex *, int *work)
{
    *work = 1;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCungqr(aclsolverHandle_t, int m, int n, int, aclsolverFloatComplex *a,
                                  int lda, const aclsolverFloatComplex *, aclsolverFloatComplex *, int, int *info)
{
    ++g_generateCalls;
    for (int column = 0; column < n; ++column)
    {
        for (int row = 0; row < m; ++row)
        {
            a[static_cast<size_t>(column) * lda + row] = {row == column ? 1.0F : 0.0F, 0.0F};
        }
    }
    *info = g_solverMode == 2 ? 1 : 0;
    return g_solverMode == 1 ? ACLSOLVER_STATUS_EXECUTION_FAILED : ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCunmqr_bufferSize(aclsolverHandle_t, aclsolverSideMode_t,
                                              aclsolverOperation_t, int, int, int,
                                              const aclsolverFloatComplex *, int,
                                              const aclsolverFloatComplex *,
                                              const aclsolverFloatComplex *, int, int *work)
{
    *work = 1;
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCunmqr(aclsolverHandle_t, aclsolverSideMode_t side,
                                  aclsolverOperation_t trans, int, int, int,
                                  const aclsolverFloatComplex *, int,
                                  const aclsolverFloatComplex *, aclsolverFloatComplex *, int,
                                  aclsolverFloatComplex *, int, int *info)
{
    ++g_applyCalls;
    g_lastSide = side;
    g_lastTrans = trans;
    *info = g_solverMode == 2 ? -1 : 0;
    return g_solverMode == 1 ? ACLSOLVER_STATUS_EXECUTION_FAILED : ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCCgels_bufferSize(aclsolverHandle_t, int, int, int,
                                              aclsolverFloatComplex *, int,
                                              aclsolverFloatComplex *, int,
                                              aclsolverFloatComplex *, int, void *, size_t *bytes)
{
    *bytes = sizeof(aclsolverFloatComplex);
    return ACLSOLVER_STATUS_SUCCESS;
}
aclsolverStatus_t aclsolverCCgels(aclsolverHandle_t, int, int n, int nrhs,
                                  aclsolverFloatComplex *, int,
                                  aclsolverFloatComplex *b, int ldb,
                                  aclsolverFloatComplex *x, int ldx, void *, size_t,
                                  int *niter, int *info)
                              {
                                  ++g_solveCalls;
    for (int column = 0; column < nrhs; ++column)
    {
        for (int row = 0; row < n; ++row)
        {
            x[static_cast<size_t>(column) * ldx + row] = b[static_cast<size_t>(column) * ldb + row];
        }
    }
    if (g_solverMode == 3)
    {
        b[0].real += 1.0F;
    }
    *niter = 0;
    *info = g_solverMode == 2 ? g_solveCalls : 0;
    return g_solverMode == 1 ? ACLSOLVER_STATUS_EXECUTION_FAILED : ACLSOLVER_STATUS_SUCCESS;
}

using ComplexQrFileCase::Complex;

bool WriteMatrix(const std::string &path, const std::vector<Complex> &values)
{
    return WriteFile(path.c_str(), values.data(), values.size() * sizeof(Complex));
}

bool SameValues(const std::vector<Complex> &left, const std::vector<Complex> &right)
{
    if (left.size() != right.size())
    {
        return false;
    }
    for (size_t index = 0; index < left.size(); ++index)
    {
        if (left[index].real != right[index].real || left[index].imag != right[index].imag)
        {
            return false;
        }
    }
    return true;
}

std::vector<Complex> ReadMatrix(const std::string &path, size_t elements)
{
    std::vector<Complex> values(elements);
    size_t bytes = 0;
    if (!ReadFile(path, bytes, values.data(), elements * sizeof(Complex)) ||
        bytes != elements * sizeof(Complex))
    {
        return {};
    }
    return values;
}

int Invoke(std::vector<std::string> arguments)
{
    std::vector<char *> argv;
    for (auto &argument : arguments)
    {
        argv.push_back(argument.data());
    }
    return complex_qr_declared_main(static_cast<int>(argv.size()), argv.data());
}

bool Identity(const std::vector<Complex> &values, int rows, int columns)
{
    if (values.size() != static_cast<size_t>(rows) * columns)
    {
        return false;
    }
    for (int column = 0; column < columns; ++column)
    {
        for (int row = 0; row < rows; ++row)
        {
            const Complex value = values[static_cast<size_t>(row) * columns + column];
            if (value.real != (row == column ? 1.0F : 0.0F) || value.imag != 0.0F)
            {
                return false;
            }
        }
    }
    return true;
}

#if QR_ADAPTER_OP == 1
int RunOperator()
{
    const std::string root = "./tests/cungqr/assets/data";
    const int m = 4, n = 3, k = 2;
    std::vector<Complex> factors(static_cast<size_t>(m) * n, {0.0F, 0.0F});
    std::vector<Complex> tau(k, {0.0F, 0.0F});
    if (!WriteMatrix(root + "/input/A_gm.bin", factors) || !WriteMatrix(root + "/input/tau.bin", tau))
    {
        return 2;
    }
    if (Invoke({"cungqr_test", "--files", "4", "3", "2", "3"}) != 0 ||
        !Identity(ReadMatrix(root + "/output/Q_gm.bin", factors.size()), m, n) ||
        !SameValues(ReadMatrix(root + "/output/tau.bin", tau.size()), tau))
    {
        return 3;
    }
    g_solverMode = 1;
    std::remove((root + "/output/Q_gm.bin").c_str());
    if (Invoke({"cungqr_test", "--files", "4", "3", "2", "3"}) == 0 ||
        std::ifstream(root + "/output/Q_gm.bin").good())
    {
        return 4;
    }
    g_solverMode = 0;
    return Invoke({"cungqr_test", "--files", "4", "bad", "2", "3"}) == 2 ? 0 : 5;
}
#elif QR_ADAPTER_OP == 2
int RunOperator()
{
    const std::string root = "./tests/cunmqr/assets/data";
    const int m = 4, n = 3, k = 2;
    std::vector<Complex> source(static_cast<size_t>(m) * n);
    for (size_t index = 0; index < source.size(); ++index)
    {
        source[index] = {static_cast<float>(index + 1), -static_cast<float>(index)};
    }
    const std::vector<Complex> tau(k, {0.0F, 0.0F});
    if (!WriteMatrix(root + "/input/C_gm.bin", source) || !WriteMatrix(root + "/input/tau.bin", tau))
    {
        return 2;
    }
    for (const char *side : {"L", "R"})
    {
        for (const char *trans : {"N", "C"})
        {
            const int nq = side[0] == 'L' ? m : n;
            const std::vector<Complex> factors(static_cast<size_t>(nq) * k, {0.0F, 0.0F});
            if (!WriteMatrix(root + "/input/A_gm.bin", factors) ||
                Invoke({"cunmqr_test", "--files", "4", "3", "2", side, trans, "3"}) != 0 ||
                !SameValues(ReadMatrix(root + "/output/C_gm.bin", source.size()), source) ||
                !Identity(ReadMatrix(root + "/output/Q_gm.bin", static_cast<size_t>(nq) * nq), nq, nq))
            {
                return 3;
            }
            const aclsolverSideMode_t expectedSide = side[0] == 'L' ? ACLSOLVER_SIDE_LEFT : ACLSOLVER_SIDE_RIGHT;
            const aclsolverOperation_t expectedTrans = trans[0] == 'N' ? ACLSOLVER_OP_N : ACLSOLVER_OP_C;
            if (g_lastSide != expectedSide || g_lastTrans != expectedTrans)
            {
                return 4;
            }
        }
    }
    g_solverMode = 1;
    std::remove((root + "/output/C_gm.bin").c_str());
    if (Invoke({"cunmqr_test", "--files", "4", "3", "2", "L", "N", "3"}) == 0 ||
        std::ifstream(root + "/output/C_gm.bin").good())
    {
        return 5;
    }
    g_solverMode = 0;
    if (g_applyCalls != 4 || g_generateCalls != 4)
    {
        return 6;
    }
    for (const char *badSide : {"", "Left", "RIGHT", "Lx"})
    {
        if (Invoke({"cunmqr_test", "--files", "4", "3", "2", badSide, "N", "3"}) != 2)
        {
            return 7;
        }
    }
    for (const char *badTrans : {"", "Normal", "Conj", "Nx"})
    {
        if (Invoke({"cunmqr_test", "--files", "4", "3", "2", "L", badTrans, "3"}) != 2)
        {
            return 8;
        }
    }
    return 0;
}
#else
int RunOperator()
{
    const std::string root = "./tests/ccgels/assets/data";
    const int m = 5, n = 3, nrhs = 2;
    const std::vector<Complex> factors(static_cast<size_t>(m) * n, {0.0F, 0.0F});
    std::vector<Complex> rhs(static_cast<size_t>(m) * nrhs);
    for (size_t index = 0; index < rhs.size(); ++index)
    {
        rhs[index] = {static_cast<float>(index + 1), static_cast<float>(index % 3)};
    }
    if (!WriteMatrix(root + "/input/A_gm.bin", factors) || !WriteMatrix(root + "/input/B_gm.bin", rhs))
    {
        return 2;
    }
    std::vector<Complex> expected(static_cast<size_t>(n) * nrhs);
    for (int column = 0; column < nrhs; ++column)
    {
        for (int row = 0; row < n; ++row)
        {
            expected[static_cast<size_t>(row) * nrhs + column] = rhs[static_cast<size_t>(row) * nrhs + column];
        }
    }
    if (Invoke({"ccgels_test", "--files", "5", "3", "2", "3"}) != 0 ||
        !SameValues(ReadMatrix(root + "/output/X_gm.bin", expected.size()), expected) ||
        !SameValues(ReadMatrix(root + "/output/B_gm.bin", rhs.size()), rhs))
    {
        return 3;
    }
    g_solverMode = 3;
    if (Invoke({"ccgels_test", "--files", "5", "3", "2", "3"}) != 0 ||
        SameValues(ReadMatrix(root + "/output/B_gm.bin", rhs.size()), rhs))
    {
        return 4;
    }
    g_solverMode = 2;
    std::remove((root + "/output/X_gm.bin").c_str());
    if (Invoke({"ccgels_test", "--files", "5", "3", "2", "3"}) == 0 ||
        std::ifstream(root + "/output/X_gm.bin").good())
    {
        return 5;
    }
    g_solverMode = 0;
    return Invoke({"ccgels_test", "--files", "3", "5", "2", "3"}) == 2 ? 0 : 6;
}
#endif

int main()
{
    const int result = RunOperator();
    if (result == 0 && (!g_liveAllocations.empty()))
    {
        return 20;
    }
    std::printf("complex_qr_file_mode=%s result=%d\n", QR_ADAPTER_NAME, result);
    return result;
}
"""


@pytest.fixture(scope="module")
def compiler():
    executable = shutil.which("g++") or shutil.which("c++")
    if executable is None:
        pytest.skip("Host C++17 compiler required")
    return executable


@pytest.mark.parametrize("op", ["cungqr", "cunmqr", "ccgels"])
def test_complex_qr_file_entry_executes_on_host(tmp_path, monkeypatch, compiler, op):
    source = tmp_path / f"{op}_driver.cpp"
    source.write_text(
        DRIVER.replace("OPERATOR_SOURCE", f'"tests/{op}/{op}_test.cpp"'),
        encoding="utf-8",
    )
    binary = tmp_path / f"{op}_driver"
    build = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-I" + str(ROOT),
            "-I" + str(ROOT / "tests/sgels/ut/sgels_accuracy"),
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "tests/utils"),
            str(source),
            "-o",
            str(binary),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert build.returncode == 0, build.stderr
    data = tmp_path / f"tests/{op}/assets/data"
    (data / "input").mkdir(parents=True)
    (data / "output").mkdir()
    monkeypatch.chdir(tmp_path)
    run = subprocess.run(
        [str(binary)], check=False, capture_output=True, text=True, timeout=30
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "complex_qr_file_mode=" in run.stdout
