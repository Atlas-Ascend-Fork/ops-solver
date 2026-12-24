/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Declared smoke file entry shared by cungqr, cunmqr and ccgels.
#ifndef COMPLEX_QR_FILE_CASE_H
#define COMPLEX_QR_FILE_CASE_H

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../utils/qr_file_case.h"
#include "adapter_impl.h"

namespace ComplexQrFileCase
{
using Complex = aclsolverFloatComplex;

inline bool Size(int rows, int columns, size_t *elements)
{
    return QrFileCase::MatrixSize(rows, columns, elements) &&
           *elements <= std::numeric_limits<size_t>::max() / sizeof(Complex);
}

inline bool Read(const std::string &path, int rows, int columns, std::vector<Complex> *output)
{
    size_t elements = 0;
    if (!Size(rows, columns, &elements))
    {
        return false;
    }
    output->resize(elements);
    size_t actual = 0;
    if (!ReadFile(path, actual, output->data(), elements * sizeof(Complex)) || actual != elements * sizeof(Complex))
    {
        printf("  [FAIL] read %s: expected %zu bytes, got %zu\n", path.c_str(), elements * sizeof(Complex), actual);
        return false;
    }
    return true;
}

inline bool Write(const std::string &path, const void *data, size_t elements)
{
    if (elements == 0)
    {
        return true;
    }
    if (!WriteFile(path, data, elements * sizeof(Complex)))
    {
        printf("  [FAIL] write %s\n", path.c_str());
        return false;
    }
    return true;
}

inline bool Finite(const Complex *data, size_t elements)
{
    for (size_t index = 0; index < elements; ++index)
    {
        if (!std::isfinite(data[index].real) || !std::isfinite(data[index].imag))
        {
            return false;
        }
    }
    return true;
}

inline bool Finish(const int32_t *info, const void *output, size_t outCount, const std::string &root,
                   const char *outputName)
{
    const bool ok = info != nullptr && *info == 0 && Finite(static_cast<const Complex *>(output), outCount) &&
                    Write(root + "/output/" + outputName, output, outCount);
    if (!ok)
    {
        printf("  [FAIL] %s: devInfo=%d or non-finite/output transport failure\n", QR_ADAPTER_NAME,
               info == nullptr ? -999 : *info);
    }
    return ok;
}

inline bool ReadBackGelsRhs(void *adapter, int rows, int columns, std::vector<Complex> *output)
{
#if QR_ADAPTER_OP != 3
    (void)adapter;
    (void)rows;
    (void)columns;
    (void)output;
    return false;
#else
    auto *state = static_cast<State *>(adapter);
    output->resize(static_cast<size_t>(rows) * columns);
    Unpack(output->data(), state->b, rows, columns, state->ldb);
    return state->niter >= 0;
#endif
}

inline bool RunApply(void *adapter, aclrtStream stream, const SolverAdapterCaseV2 &declared,
                     const std::vector<Complex> &factors, const std::vector<Complex> &tau,
                     const std::vector<Complex> &source, std::vector<Complex> *output, int32_t *info)
{
    if (solver_adapter_reset_v2(adapter, factors.data(), declared.base.a_bytes, source.data(), declared.base.b_bytes,
                                nullptr, 0, tau.data(), tau.size() * sizeof(Complex)) != 0 ||
        solver_adapter_execute(adapter, reinterpret_cast<int *>(info)) != 0 || *info != 0 || !SyncStreamChecked(stream))
    {
        return false;
    }
    output->resize(declared.base.out_bytes / sizeof(Complex));
    return solver_adapter_readback_v2(adapter, output->data(), declared.base.out_bytes, info, 1, nullptr, 0, nullptr,
                                      0) == 0 &&
           *info == 0;
}

inline bool GenerateExplicitQ(void *adapter, aclrtStream stream, const SolverAdapterCaseV2 &declared,
                              const std::vector<Complex> &factors, std::vector<Complex> *qOutput, int32_t *info)
{
#if QR_ADAPTER_OP != 2
    (void)adapter;
    (void)declared;
    (void)factors;
    (void)qOutput;
    (void)info;
    return true;
#else
    // This helper is called only after RunApply has synchronized the same stream.
    const int nq = declared.side == 'R' ? declared.base.n : declared.m;
    std::vector<Complex> qInput(static_cast<size_t>(nq) * nq, Complex{0, 0});
    for (int column = 0; column < declared.k; ++column)
    {
        for (int row = 0; row < nq; ++row)
        {
            qInput[static_cast<size_t>(column) * nq + row] = factors[static_cast<size_t>(row) * declared.k + column];
        }
    }
    // A temporary adapter reset would destroy the declared C operand, so allocate
    // a separate column-major Q and invoke the actual Cungqr API.
    auto *state = static_cast<State *>(adapter);
    void *qDevice = state->Allocate(qInput.size() * sizeof(Complex));
    Pack(qDevice, qInput.data(), nq, nq, nq);
    int lworkQ = -1;
    Check(aclsolverCungqr_bufferSize(state->handle, nq, nq, declared.k, static_cast<Complex *>(qDevice), nq, state->tau,
                                     &lworkQ));
    if (lworkQ < 0)
    {
        return false;
    }
    void *workQ = state->Allocate(static_cast<size_t>(lworkQ) * sizeof(Complex));
    const int qStatus = aclsolverCungqr(state->handle, nq, nq, declared.k, static_cast<Complex *>(qDevice), nq,
                                        state->tau, static_cast<Complex *>(workQ), lworkQ, state->info);
    if (qStatus != ACLSOLVER_STATUS_SUCCESS || !SyncStreamChecked(stream))
    {
        return false;
    }
    qOutput->resize(qInput.size());
    Unpack(qOutput->data(), qDevice, nq, nq, nq);
    Check(aclrtMemcpy(info, sizeof(*info), state->info, sizeof(*info), ACL_MEMCPY_DEVICE_TO_HOST));
    return *info == 0 && !qOutput->empty() && Finite(qOutput->data(), qOutput->size());
#endif
}

struct FileCase
{
    SolverAdapterCaseV2 declared{};
    int m = 0;
    int n = 0;
    int k = 0;
    int device = 0;
    int32_t info = -999;
    std::string root;
    std::vector<Complex> factors;
    std::vector<Complex> source;
    std::vector<Complex> tau;
    std::vector<Complex> output;
    std::vector<Complex> auxiliary;
};

inline bool ParseArguments(int argc, char **argv, FileCase *test)
{
    const int shapeArgs = QR_ADAPTER_OP == 1 ? 3 : (QR_ADAPTER_OP == 2 ? 5 : 3);
    if ((argc != shapeArgs + 2 && argc != shapeArgs + 3) || std::string(argv[1]) != "--files")
    {
        return false;
    }
    if (!QrFileCase::ParseInt(argv[2], 1, 1 << 20, &test->m) || !QrFileCase::ParseInt(argv[3], 1, 1 << 20, &test->n) ||
        (argc == shapeArgs + 3 && !QrFileCase::ParseInt(argv[shapeArgs + 2], 0, 127, &test->device)))
    {
        return false;
    }
    auto &declared = test->declared;
    declared.base.version = SOLVER_ADAPTER_VERSION_V2;
    declared.base.struct_size = sizeof(declared);
    declared.base.batch = 1;
    declared.base.info_count = 1;
    declared.m = test->m;
    declared.base.n = test->n;
    declared.base.lda = QR_ADAPTER_OP == 2 ? (std::string(argv[5]) == "R" ? test->n : test->m) : test->m;
    declared.base.ldb = test->m;
    declared.ldc = test->m;
    declared.ldx = test->n;
    declared.side = QR_ADAPTER_OP == 2 ? argv[5][0] : 'L';
    declared.trans = QR_ADAPTER_OP == 2 ? argv[6][0] : 'N';
    return true;
}

inline int LoadGenerate(char **argv, FileCase *test)
{
    if (!QrFileCase::ParseInt(argv[4], 0, test->n, &test->k) || test->k > test->n || test->n > test->m)
    {
        return 2;
    }
    auto &declared = test->declared;
    declared.k = test->k;
    declared.in_tau_count = test->k;
    declared.base.a_bytes = static_cast<size_t>(test->m) * test->n * sizeof(Complex);
    declared.base.out_bytes = declared.base.a_bytes;
    const bool loaded = Read(test->root + "/input/A_gm.bin", test->m, test->n, &test->factors) &&
                        Read(test->root + "/input/tau.bin", test->k, 1, &test->tau);
    return loaded ? 0 : 1;
}

inline int LoadApply(char **argv, FileCase *test)
{
    auto &declared = test->declared;
    if (std::strlen(argv[5]) != 1 || std::strlen(argv[6]) != 1 ||
        (declared.side != 'L' && declared.side != 'R') || (declared.trans != 'N' && declared.trans != 'C') ||
        !QrFileCase::ParseInt(argv[4], 1, 1 << 20, &test->k))
    {
        return 2;
    }
    const int nq = declared.side == 'R' ? test->n : test->m;
    if (test->k > nq)
    {
        return 2;
    }
    declared.k = test->k;
    declared.in_tau_count = test->k;
    declared.base.a_bytes = static_cast<size_t>(nq) * test->k * sizeof(Complex);
    declared.base.b_bytes = static_cast<size_t>(test->m) * test->n * sizeof(Complex);
    declared.base.out_bytes = declared.base.b_bytes;
    const bool loaded = Read(test->root + "/input/A_gm.bin", nq, test->k, &test->factors) &&
                        Read(test->root + "/input/C_gm.bin", test->m, test->n, &test->source) &&
                        Read(test->root + "/input/tau.bin", test->k, 1, &test->tau);
    return loaded ? 0 : 1;
}

inline int LoadSolve(char **argv, FileCase *test)
{
    if (!QrFileCase::ParseInt(argv[4], 1, 1 << 20, &test->k) || test->n > test->m)
    {
        return 2;
    }
    auto &declared = test->declared;
    declared.base.nrhs = test->k;
    declared.base.a_bytes = static_cast<size_t>(test->m) * test->n * sizeof(Complex);
    declared.base.b_bytes = static_cast<size_t>(test->m) * test->k * sizeof(Complex);
    declared.base.out_bytes = static_cast<size_t>(test->n) * test->k * sizeof(Complex);
    const bool loaded = Read(test->root + "/input/A_gm.bin", test->m, test->n, &test->factors) &&
                        Read(test->root + "/input/B_gm.bin", test->m, test->k, &test->source);
    return loaded ? 0 : 1;
}

inline int LoadCase(int argc, char **argv, FileCase *test)
{
    if (!ParseArguments(argc, argv, test))
    {
        return 2;
    }
    test->root = QrFileCase::DataRoot(QR_ADAPTER_NAME == std::string("cgels") ? "ccgels" : QR_ADAPTER_NAME);
    if (QR_ADAPTER_OP == 1)
    {
        return LoadGenerate(argv, test);
    }
    if (QR_ADAPTER_OP == 2)
    {
        return LoadApply(argv, test);
    }
    return LoadSolve(argv, test);
}

inline bool ExecuteCase(void *adapter, aclrtStream stream, FileCase *test)
{
    auto &declared = test->declared;
    test->info = -999;
    bool ok = QR_ADAPTER_OP == 2;
    if (QR_ADAPTER_OP == 2)
    {
        ok = RunApply(adapter, stream, declared, test->factors, test->tau, test->source, &test->output, &test->info);
    }
    else
    {
        ok = solver_adapter_reset_v2(adapter, test->factors.data(), declared.base.a_bytes, test->source.data(),
                                     declared.base.b_bytes, nullptr, 0, test->tau.data(),
                                     test->tau.size() * sizeof(Complex)) == 0 &&
             solver_adapter_execute(adapter, &test->info) == 0 && test->info == ACLSOLVER_STATUS_SUCCESS &&
             SyncStreamChecked(stream);
        if (ok)
        {
            test->output.resize(declared.base.out_bytes / sizeof(Complex));
            ok = solver_adapter_readback_v2(adapter, test->output.data(), declared.base.out_bytes, &test->info, 1,
                                            nullptr, 0, nullptr, 0) == 0;
        }
    }
    if (ok && QR_ADAPTER_OP == 2)
    {
        try
        {
            ok = GenerateExplicitQ(adapter, stream, declared, test->factors, &test->auxiliary, &test->info);
        }
        catch (...)
        {
            ok = false;
        }
    }
    return ok;
}

inline bool WriteCase(void *adapter, FileCase *test)
{
    const char *outputName = QR_ADAPTER_OP == 1 ? "Q_gm.bin" : (QR_ADAPTER_OP == 2 ? "C_gm.bin" : "X_gm.bin");
    if (!Finish(&test->info, test->output.data(), test->output.size(), test->root, outputName))
    {
        return false;
    }
    if (QR_ADAPTER_OP == 1)
    {
        return Write(test->root + "/output/tau.bin", test->tau.data(), test->tau.size());
    }
    if (QR_ADAPTER_OP == 2)
    {
        return Finite(test->auxiliary.data(), test->auxiliary.size()) &&
               Write(test->root + "/output/tau.bin", test->tau.data(), test->tau.size()) &&
               Write(test->root + "/output/Q_gm.bin", test->auxiliary.data(), test->auxiliary.size());
    }
    std::vector<Complex> bAfter;
    return ReadBackGelsRhs(adapter, test->m, test->k, &bAfter) && Finite(bAfter.data(), bAfter.size()) &&
           Write(test->root + "/output/B_gm.bin", bAfter.data(), bAfter.size());
}

inline int RunFileCase(int argc, char **argv)
{
    FileCase test;
    const int loadStatus = LoadCase(argc, argv, &test);
    if (loadStatus != 0)
    {
        return loadStatus;
    }
    aclrtStream stream = nullptr;
    aclsolverHandle_t handle = nullptr;
    void *adapter = nullptr;
    if (!InitAcl(&stream, &handle, test.device))
    {
        return 1;
    }
    bool ok = solver_adapter_create_v2(&test.declared, handle, stream, &adapter) == 0 && adapter != nullptr;
    if (ok)
    {
        ok = ExecuteCase(adapter, stream, &test) && WriteCase(adapter, &test);
    }
    if (adapter != nullptr && solver_adapter_destroy(adapter) != 0)
    {
        ok = false;
    }
    TeardownAcl(handle, stream);
    return ok ? 0 : 1;
}

}  // namespace ComplexQrFileCase

#ifndef COMPLEX_QR_FILE_CASE_NO_MAIN
int main(int argc, char **argv) { return ComplexQrFileCase::RunFileCase(argc, argv); }
#endif

#endif  // COMPLEX_QR_FILE_CASE_H
