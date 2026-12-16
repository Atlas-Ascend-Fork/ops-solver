/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../utils/complex_solver_test.h"

#include <cmath>
#include <limits>
#include <string>

using namespace ComplexSolverTest;
using Complex = std::complex<double>;

namespace
{
Complex Value(aclFloatComplex z) { return {z.real, z.imag}; }

std::vector<aclFloatComplex> Matrix(int m, int n, int lda)
{
    std::vector<aclFloatComplex> a(static_cast<size_t>(lda) * n, {7.0f, -11.0f});
    for (int col = 0; col < n; ++col)
        for (int row = 0; row < m; ++row)
        {
            int logical = (row + 1 == m ? 0 : row + 1);
            a[col * lda + row] = {logical == col ? 8.0f + m : float((logical + col) % 5 - 2) / 16,
                                  logical == col ? 2.0f : float((logical * 3 + col) % 7 - 3) / 16};
        }
    return a;
}

void Padding(const std::vector<aclFloatComplex>& a, int m, int n, int lda)
{
    for (int col = 0; col < n; ++col)
        for (int row = m; row < lda; ++row)
            Require(a[col * lda + row].real == 7.0f && a[col * lda + row].imag == -11.0f, "padding changed");
}

double Norm(const std::vector<aclFloatComplex>& a, int m, int n, int lda)
{
    double norm = 0;
    for (int col = 0; col < n; ++col)
    {
        double sum = 0;
        for (int row = 0; row < m; ++row) sum += std::abs(Value(a[col * lda + row]));
        norm = std::max(norm, sum);
    }
    return norm;
}

void LuResidual(const std::vector<aclFloatComplex>& original, const std::vector<aclFloatComplex>& lu,
                const std::vector<int>& pivots, int m, int n, int lda)
{
    auto permuted = original;
    for (int k = 0; k < int(pivots.size()); ++k)
    {
        Require(pivots[k] >= k + 1 && pivots[k] <= m, "invalid pivot range");
        for (int col = 0; col < n; ++col) std::swap(permuted[col * lda + k], permuted[col * lda + pivots[k] - 1]);
    }
    double error = 0;
    for (int col = 0; col < n; ++col)
    {
        double sum = 0;
        for (int row = 0; row < m; ++row)
        {
            Complex value = 0;
            for (int k = 0; k < std::min(m, n); ++k)
            {
                Complex l = row == k ? Complex(1) : row > k ? Value(lu[k * lda + row]) : Complex(0);
                Complex u = k <= col ? Value(lu[col * lda + k]) : Complex(0);
                value += l * u;
            }
            sum += std::abs(value - Value(permuted[col * lda + row]));
        }
        // NaN 列会被 std::max 静默丢弃（error < NaN 恒假）：设备输出全非有限时残差
        // 归零判 PASS（复数 0×Inf=NaN 还会把本可为 Inf 的列也污染成 NaN）。直接取
        // +inf，让比值非有限而被拒绝（与 sgeqrf SQRT01 / xlarft 等已修口径一致）。
        if (!std::isfinite(sum))
        {
            sum = std::numeric_limits<double>::infinity();
        }
        error = std::max(error, sum);
    }
    double residual = error / (n * Norm(original, m, n, lda) * std::ldexp(1.0, -24));
    Require(residual <= 5.0, "LU residual=" + std::to_string(residual));
}

void InverseResidual(const std::vector<aclFloatComplex>& a, const std::vector<aclFloatComplex>& c, int n, int lda,
                     int ldc)
{
    double error = 0;
    for (int col = 0; col < n; ++col)
    {
        double sum = 0;
        for (int row = 0; row < n; ++row)
        {
            Complex value = 0;
            for (int k = 0; k < n; ++k) value += Value(c[k * ldc + row]) * Value(a[col * lda + k]);
            sum += std::abs(value - Complex(row == col ? 1 : 0));
        }
        // 同 LuResidual：非有限的列和直接取 +inf，不得被 std::max 丢弃后判 PASS。
        if (!std::isfinite(sum))
        {
            sum = std::numeric_limits<double>::infinity();
        }
        error = std::max(error, sum);
    }
    double residual = error / (n * Norm(a, n, n, lda) * Norm(c, n, n, ldc) * std::ldexp(1.0, -24));
    Require(residual <= 5.0, "inverse residual=" + std::to_string(residual));
}

void Single(const Session& session, int m, int n, bool pivot)
{
    std::cout << "single m=" << m << " n=" << n << " pivot=" << pivot << std::endl;
    int lda = m + 3;
    auto original = Matrix(m, n, lda);
    if (!pivot)
    {
        auto rotated = original;
        for (int col = 0; col < n; ++col)
            for (int row = 0; row < m; ++row)
                original[col * lda + (row + 1 == m ? 0 : row + 1)] = rotated[col * lda + row];
    }
    size_t bytes = original.size() * sizeof(aclFloatComplex);
    DeviceBuffer a(bytes), pivots(std::min(m, n) * sizeof(int)), info(sizeof(int));
    auto output = original;
    a.Upload(original.data(), bytes);
    Factor(session, m, n, a.As<aclFloatComplex>(), lda, pivot ? pivots.As<int>() : nullptr, info.As<int>());
    CheckInfo(info, 1);
    a.Download(output.data(), bytes);
    std::vector<int> ipiv(std::min(m, n));
    if (pivot)
        pivots.Download(ipiv.data(), ipiv.size() * sizeof(int));
    else
        for (int i = 0; i < int(ipiv.size()); ++i) ipiv[i] = i + 1;
    LuResidual(original, output, ipiv, m, n, lda);
    Padding(output, m, n, lda);
    a.Upload(original.data(), bytes);
    Factor(session, m, n, a.As<aclFloatComplex>(), lda, pivot ? pivots.As<int>() : nullptr, info.As<int>());
    auto repeated = original;
    a.Download(repeated.data(), bytes);
    Require(std::memcmp(output.data(), repeated.data(), bytes) == 0, "LU is not bitwise deterministic");
    if (m != n) return;
    int elements = 0;
    Check(aclsolverCgetri_bufferSize(session.handle, n, a.As<aclFloatComplex>(), lda, &elements), "getri query");
    DeviceBuffer workspace(static_cast<size_t>(elements) * sizeof(aclFloatComplex));
    Check(aclsolverCgetri(session.handle, n, a.As<aclFloatComplex>(), lda, pivot ? pivots.As<int>() : nullptr,
                          workspace.As<aclFloatComplex>(), elements, info.As<int>()),
          "getri");
    session.Sync();
    CheckInfo(info, 1);
    a.Download(output.data(), bytes);
    InverseResidual(original, output, n, lda, lda);
    Padding(output, n, n, lda);
}

void Batched(const Session& session, int n, bool direct, bool reverse = false, int batch = 3, bool packed = false)
{
    std::cout << "batched n=" << n << " direct=" << direct << std::endl;
    int lda = n + (packed ? 0 : 3), ldc = n + (packed ? 0 : 5);
    auto original = Matrix(n, n, lda);
    std::vector<aclFloatComplex> input(original.size() * batch), output(static_cast<size_t>(ldc) * n * batch, {7, -11});
    for (int b = 0; b < batch; ++b)
    {
        auto matrix = original;
        for (int col = 0; col < n; ++col) matrix[col * lda + (col == 0 ? n - 1 : col - 1)].real += b + 1;
        std::copy(matrix.begin(), matrix.end(), input.begin() + b * original.size());
    }
    size_t bytes = input.size() * sizeof(aclFloatComplex), outBytes = output.size() * sizeof(aclFloatComplex);
    DeviceBuffer a(bytes), c(outBytes), pivots(static_cast<size_t>(n) * static_cast<size_t>(batch) * sizeof(int)),
        info(static_cast<size_t>(batch) * sizeof(int));
    DeviceBuffer aa(batch * sizeof(void*)), cc(batch * sizeof(void*));
    a.Upload(input.data(), bytes);
    c.Upload(output.data(), outBytes);
    std::vector<aclFloatComplex*> inputs(batch), outputs(batch);
    for (int b = 0; b < batch; ++b)
    {
        int physical = reverse ? batch - 1 - b : b;
        inputs[b] = a.As<aclFloatComplex>() + static_cast<size_t>(physical) * lda * n;
        outputs[b] = c.As<aclFloatComplex>() + static_cast<size_t>(physical) * ldc * n;
        if (!direct) Factor(session, n, n, inputs[b], lda, pivots.As<int>() + b * n, info.As<int>() + b);
    }
    aa.Upload(inputs.data(), batch * sizeof(void*));
    cc.Upload(outputs.data(), batch * sizeof(void*));
    std::vector<int> untouched(batch, -777);
    info.Upload(untouched.data(), batch * sizeof(int));
    auto status = direct
                      ? aclsolverCmatinvBatched(session.handle, n, aa.As<const aclFloatComplex*>(), lda,
                                                cc.As<aclFloatComplex*>(), ldc, info.As<int>(), batch)
                      : aclsolverCgetriBatched(session.handle, n, aa.As<const aclFloatComplex*>(), lda,
                                               pivots.As<int>(), cc.As<aclFloatComplex*>(), ldc, info.As<int>(), batch);
    Check(status, "batched inverse");
    session.Sync();
    CheckInfo(info, batch);
    c.Download(output.data(), outBytes);
    for (int b = 0; b < batch; ++b)
    {
        std::vector<aclFloatComplex> one(output.begin() + b * ldc * n, output.begin() + (b + 1) * ldc * n);
        std::vector<aclFloatComplex> matrix(input.begin() + b * lda * n, input.begin() + (b + 1) * lda * n);
        InverseResidual(matrix, one, n, lda, ldc);
        Padding(one, n, n, ldc);
    }
}

void ExpectInfo(const Session& session, const DeviceBuffer& info, int expected)
{
    session.Sync();
    int actual = 999;
    info.Download(&actual, sizeof(actual));
    Require(actual == expected, "info=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}

void Invalid(const Session& session)
{
    DeviceBuffer info(sizeof(int)), a(16 * sizeof(aclFloatComplex)), workspace(16 * sizeof(aclFloatComplex));
    Require(aclsolverCgetrf(session.handle, -1, 2, nullptr, 1, nullptr, nullptr, info.As<int>()) ==
                ACLSOLVER_STATUS_INVALID_VALUE,
            "negative m status");
    ExpectInfo(session, info, -1);
    Check(aclsolverCgetrf(session.handle, 0, 2, nullptr, 1, nullptr, nullptr, info.As<int>()), "zero m");
    ExpectInfo(session, info, 0);
    Check(aclsolverCgetri(session.handle, 0, nullptr, 1, nullptr, nullptr, 0, info.As<int>()), "zero n");
    ExpectInfo(session, info, 0);
    Require(aclsolverCgetri(session.handle, 4, a.As<aclFloatComplex>(), 4, nullptr, workspace.As<aclFloatComplex>(), 15,
                            info.As<int>()) == ACLSOLVER_STATUS_INVALID_VALUE,
            "short workspace status");
    ExpectInfo(session, info, -6);
    Require(aclsolverCmatinvBatched(session.handle, 33, nullptr, 33, nullptr, 33, info.As<int>(), 1) ==
                ACLSOLVER_STATUS_INVALID_VALUE,
            "n33 status");
    ExpectInfo(session, info, -1);
    Check(aclsolverCgetriBatched(session.handle, 4, nullptr, 4, nullptr, nullptr, 4, nullptr, 0), "zero batch");
    Require(aclsolverCgetri(session.handle, 4, a.As<aclFloatComplex>(), 4, nullptr, a.As<aclFloatComplex>(), 16,
                            info.As<int>()) == ACLSOLVER_STATUS_INVALID_VALUE,
            "overlap status");
    ExpectInfo(session, info, -5);
}

void InvalidPivots(const Session& session, int n, bool batched)
{
    int batch = batched ? 3 : 1;
    std::vector<aclFloatComplex> input(static_cast<size_t>(n) * n * batch, {0, 0});
    for (int b = 0; b < batch; ++b)
        for (int k = 0; k < n; ++k) input[static_cast<size_t>(b) * n * n + k * n + k] = {1, 0};
    size_t bytes = input.size() * sizeof(aclFloatComplex);
    DeviceBuffer a(bytes), c(bytes), workspace(static_cast<size_t>(n) * n * sizeof(aclFloatComplex));
    DeviceBuffer pivots(static_cast<size_t>(n) * batch * sizeof(int)), info(batch * sizeof(int));
    DeviceBuffer aa(batch * sizeof(void*)), cc(batch * sizeof(void*));
    std::vector<aclFloatComplex*> inputs(batch), outputs(batch);
    std::vector<int> valid(static_cast<size_t>(n) * batch), actual(batch);
    for (int b = 0; b < batch; ++b)
    {
        inputs[b] = a.As<aclFloatComplex>() + static_cast<size_t>(b) * n * n;
        outputs[b] = c.As<aclFloatComplex>() + static_cast<size_t>(b) * n * n;
        for (int k = 0; k < n; ++k) valid[b * n + k] = k + 1;
    }
    aa.Upload(inputs.data(), batch * sizeof(void*));
    cc.Upload(outputs.data(), batch * sizeof(void*));
    auto invoke = [&]()
    {
        return batched ? aclsolverCgetriBatched(session.handle, n, aa.As<const aclFloatComplex*>(), n, pivots.As<int>(),
                                                cc.As<aclFloatComplex*>(), n, info.As<int>(), batch)
                       : aclsolverCgetri(session.handle, n, a.As<aclFloatComplex>(), n, pivots.As<int>(),
                                         workspace.As<aclFloatComplex>(), n * n, info.As<int>());
    };
    for (int b = 0; b < batch; ++b)
        for (int value : {-1, 0, n + 1, n - 1})
        {
            a.Upload(input.data(), bytes);
            auto invalid = valid;
            invalid[b * n + n - 1] = value;
            pivots.Upload(invalid.data(), invalid.size() * sizeof(int));
            Require(invoke() == ACLSOLVER_STATUS_INVALID_VALUE, "invalid pivot value API status");
            session.Sync();
            info.Download(actual.data(), actual.size() * sizeof(int));
            for (int j = 0; j < batch; ++j) Require(actual[j] == (j == b ? -4 : 0), "invalid pivot batch info");
            pivots.Upload(valid.data(), valid.size() * sizeof(int));
            a.Upload(input.data(), bytes);
            Check(invoke(), "valid pivots after Device value update");
            session.Sync();
            CheckInfo(info, batch);
        }
}

void Capacity(const Session& session)
{
    DeviceBuffer storage(512), info(sizeof(int)), workspace(16 * sizeof(aclFloatComplex));
    void* base = nullptr;
    size_t bytes = 0;
    Check(aclrtMemGetAddressRange(storage.As<void>(), &base, &bytes), "allocation range");
    auto* tail = static_cast<unsigned char*>(base) + bytes - sizeof(uint64_t);
    auto* shortMatrix = reinterpret_cast<aclFloatComplex*>(tail);
    Require(aclsolverCgetrf(session.handle, 4, 4, shortMatrix, 4, nullptr, nullptr, info.As<int>()) ==
                ACLSOLVER_STATUS_INVALID_VALUE,
            "short matrix capacity");
    ExpectInfo(session, info, -3);
    Require(aclsolverCgetriBatched(session.handle, 4, reinterpret_cast<const aclFloatComplex**>(tail), 4, nullptr,
                                   reinterpret_cast<aclFloatComplex**>(tail), 4, info.As<int>(),
                                   2) == ACLSOLVER_STATUS_INVALID_VALUE,
            "short pointer array capacity");
    ExpectInfo(session, info, -2);
    auto* shortPivot = reinterpret_cast<int*>(tail + sizeof(int));
    Require(aclsolverCgetri(session.handle, 4, storage.As<aclFloatComplex>(), 4, shortPivot,
                            workspace.As<aclFloatComplex>(), 16, info.As<int>()) == ACLSOLVER_STATUS_INVALID_VALUE,
            "short pivot capacity");
    ExpectInfo(session, info, -4);
    Require(aclsolverCgetri(session.handle, 4, storage.As<aclFloatComplex>(), 4, nullptr, shortMatrix, 16,
                            info.As<int>()) == ACLSOLVER_STATUS_INVALID_VALUE,
            "short workspace allocation");
    ExpectInfo(session, info, -5);
    auto* shortInfo = shortPivot;
    Require(aclsolverCmatinvBatched(session.handle, 0, nullptr, 1, nullptr, 1, shortInfo, 2) ==
                ACLSOLVER_STATUS_INVALID_VALUE,
            "short info capacity");
    Require(aclsolverCgetriBatched(session.handle, 4, nullptr, 4, nullptr, nullptr, 4, info.As<int>(), -1) ==
                ACLSOLVER_STATUS_INVALID_VALUE,
            "negative batch");
    ExpectInfo(session, info, -8);
    Require(aclsolverCmatinvBatched(session.handle, 4, nullptr, 4, nullptr, 4, info.As<int>(), 10000001) ==
                ACLSOLVER_STATUS_INVALID_VALUE,
            "oversized batch");
    ExpectInfo(session, info, -7);
}

void MixedSingular(const Session& session, int n, bool direct, int batch = 3)
{
    auto valid = Matrix(n, n, n);
    const size_t nSize = static_cast<size_t>(n);
    const size_t stride = nSize * nSize;
    std::vector<aclFloatComplex> input(stride * static_cast<size_t>(batch), {0, 0}),
        output(stride * static_cast<size_t>(batch), {7, -11});
    for (int b = 0; b < batch; ++b)
        if (b != 1) std::copy(valid.begin(), valid.end(), input.begin() + static_cast<size_t>(b) * stride);
    DeviceBuffer a(input.size() * sizeof(aclFloatComplex)), c(output.size() * sizeof(aclFloatComplex));
    DeviceBuffer aa(batch * sizeof(void*)), cc(batch * sizeof(void*)), info(batch * sizeof(int));
    DeviceBuffer pivots(nSize * static_cast<size_t>(batch) * sizeof(int));
    std::vector<aclFloatComplex*> inputs(batch), outputs(batch);
    for (int b = 0; b < batch; ++b)
    {
        inputs[b] = a.As<aclFloatComplex>() + static_cast<size_t>(b) * stride;
        outputs[b] = c.As<aclFloatComplex>() + static_cast<size_t>(b) * stride;
    }
    a.Upload(input.data(), input.size() * sizeof(aclFloatComplex));
    c.Upload(output.data(), output.size() * sizeof(aclFloatComplex));
    if (!direct)
        for (int b = 0; b < batch; ++b)
            Factor(session, n, n, inputs[b], n, pivots.As<int>() + static_cast<size_t>(b) * nSize, info.As<int>() + b);
    aa.Upload(inputs.data(), batch * sizeof(void*));
    cc.Upload(outputs.data(), batch * sizeof(void*));
    std::vector<int> untouched(batch, -777);
    info.Upload(untouched.data(), batch * sizeof(int));
    auto result = direct
                      ? aclsolverCmatinvBatched(session.handle, n, aa.As<const aclFloatComplex*>(), n,
                                                cc.As<aclFloatComplex*>(), n, info.As<int>(), batch)
                      : aclsolverCgetriBatched(session.handle, n, aa.As<const aclFloatComplex*>(), n, pivots.As<int>(),
                                               cc.As<aclFloatComplex*>(), n, info.As<int>(), batch);
    Check(result, "mixed singular batch");
    session.Sync();
    std::vector<int> status(batch);
    info.Download(status.data(), batch * sizeof(int));
    for (int b = 0; b < batch; ++b) Require(status[b] == (b == 1 ? 1 : 0), "mixed singular info");
    c.Download(output.data(), output.size() * sizeof(aclFloatComplex));
    for (int b = 0; b < batch; ++b)
    {
        if (b == 1) continue;
        std::vector<aclFloatComplex> one(output.begin() + static_cast<size_t>(b) * stride,
                                         output.begin() + static_cast<size_t>(b + 1) * stride);
        InverseResidual(valid, one, n, n, n);
    }
    for (size_t i = stride; i < 2 * stride; ++i)
        Require(output[i].real == 7 && output[i].imag == -11, "singular batch changed output");
}

void Singular(const Session& session)
{
    std::vector<aclFloatComplex> matrix(16, {0, 0});
    matrix[0] = {1, 0};
    matrix[10] = {3, 0};
    matrix[15] = {4, 0};
    DeviceBuffer a(matrix.size() * sizeof(aclFloatComplex)), pivots(4 * sizeof(int)), info(sizeof(int));
    a.Upload(matrix.data(), matrix.size() * sizeof(aclFloatComplex));
    Factor(session, 4, 4, a.As<aclFloatComplex>(), 4, pivots.As<int>(), info.As<int>());
    ExpectInfo(session, info, 2);
    auto lu = matrix;
    a.Download(lu.data(), lu.size() * sizeof(aclFloatComplex));
    DeviceBuffer workspace(16 * sizeof(aclFloatComplex));
    Check(aclsolverCgetri(session.handle, 4, a.As<aclFloatComplex>(), 4, pivots.As<int>(),
                          workspace.As<aclFloatComplex>(), 16, info.As<int>()),
          "singular getri");
    ExpectInfo(session, info, 2);
    a.Download(matrix.data(), matrix.size() * sizeof(aclFloatComplex));
    Require(std::memcmp(matrix.data(), lu.data(), matrix.size() * sizeof(aclFloatComplex)) == 0,
            "singular overwrote LU");
}
void ShiftedBatched(const Session& session, int n)
{
    std::cout << "shifted batched n=" << n << std::endl;
    const int batch = 3;
    auto matrix = Matrix(n, n, n);
    for (int column = 0; column < n; ++column)
        for (int row = 0; row < n; ++row)
            matrix[column * n + row] = row == column  ? aclFloatComplex{float(n + 2), 1.0f}
                                       : row < column ? aclFloatComplex{0.125f, -0.25f}
                                                      : aclFloatComplex{0, 0};
    std::vector<aclFloatComplex> input, output(batch * n * n);
    for (int b = 0; b < batch; ++b) input.insert(input.end(), matrix.begin(), matrix.end());
    size_t bytes = input.size() * sizeof(aclFloatComplex);
    DeviceBuffer a(bytes + 8), c(bytes + 8), aa(batch * sizeof(void*)), cc(batch * sizeof(void*)),
        info(batch * sizeof(int));
    auto* shiftedA = reinterpret_cast<aclFloatComplex*>(a.As<float>() + 1);
    auto* shiftedC = reinterpret_cast<aclFloatComplex*>(c.As<float>() + 1);
    Check(aclrtMemcpy(shiftedA, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "shifted upload");
    std::vector<aclFloatComplex*> inputs(batch), outputs(batch);
    for (int b = 0; b < batch; ++b)
    {
        inputs[b] = shiftedA + b * n * n;
        outputs[b] = shiftedC + b * n * n;
    }
    aa.Upload(inputs.data(), batch * sizeof(void*));
    cc.Upload(outputs.data(), batch * sizeof(void*));
    Check(aclsolverCgetriBatched(session.handle, n, aa.As<const aclFloatComplex*>(), n, nullptr,
                                 cc.As<aclFloatComplex*>(), n, info.As<int>(), batch),
          "shifted inverse");
    session.Sync();
    CheckInfo(info, batch);
    Check(aclrtMemcpy(output.data(), bytes, shiftedC, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "shifted download");
    for (int b = 0; b < batch; ++b)
    {
        std::vector<aclFloatComplex> one(output.begin() + b * n * n, output.begin() + (b + 1) * n * n);
        InverseResidual(matrix, one, n, n, n);
    }
}
void VectorBatched(const Session& session)
{
    int64_t cores = 0;
    Check(aclrtGetDeviceInfo(0, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores), "vector core count");
    Require(cores > 0 && cores < 10000, "invalid vector core count");
    // A full core wave plus three matrices enters the vector path and exercises its tail.
    int batch = static_cast<int>(cores) * 64 + 3;
    for (int n : {13, 17, 32}) Batched(session, n, true, false, batch, true);
    Batched(session, 31, true, true, batch, true);
    MixedSingular(session, 32, true, batch);
}
void PanelRegression(const Session& session)
{
    // 1000x100: consecutive distributed panels and cube/trailing updates.
    // 800x64: the second panel has 768 rows and switches to the local panel.
    // 1000x40: the last eight columns use the reduced local panel width.
    for (auto shape : {std::pair<int, int>{1000, 100}, {800, 64}, {1000, 40}})
        for (bool pivot : {false, true}) Single(session, shape.first, shape.second, pivot);
}

void MemoryRegression(const Session& session)
{
    PanelRegression(session);
    Single(session, 129, 129, true);
    // Independent pointer-table order, padding, and a non-full tiny-inverse wave.
    for (bool packed : {false, true})
        for (bool reverse : {false, true}) Batched(session, 2, false, reverse, 129, packed);
    Batched(session, 32, false, true);
    Batched(session, 32, true, true);
}

void CachedPivotScoreBoundary(const Session& session)
{
    // The 65x33 input takes the cached panel path and places the candidates in different warps.
    constexpr int m = 65;
    constexpr int n = 33;
    std::vector<aclFloatComplex> a(static_cast<size_t>(m) * n, {0, 0});
    for (int j = 1; j < n; ++j) a[j * m + j] = {1, 0};
    a[0] = {0x1.8p127f, 0x1.8p127f};
    const float maximum = std::numeric_limits<float>::max();
    a[m - 1] = {maximum, maximum};

    const size_t bytes = a.size() * sizeof(aclFloatComplex);
    DeviceBuffer matrix(bytes), pivots(n * sizeof(int)), info(sizeof(int));
    matrix.Upload(a.data(), bytes);
    Factor(session, m, n, matrix.As<aclFloatComplex>(), m, pivots.As<int>(), info.As<int>());
    CheckInfo(info, 1);
    int firstPivot;
    pivots.Download(&firstPivot, sizeof(firstPivot));
    Require(firstPivot == m, "maximum unsigned pivot score in panel");
}

void PivotRangeRegression(const Session& session)
{
    CachedPivotScoreBoundary(session);
    for (int exponent : {4, 126, 127})
    {
        float v = std::ldexp(1.0f, exponent);
        std::vector<aclFloatComplex> a{{v, v}, {1.5f * v, 1.5f * v}, {v, 0}, {-v, 0}};
        DeviceBuffer matrix(a.size() * sizeof(aclFloatComplex)), pivots(2 * sizeof(int)), info(sizeof(int));
        matrix.Upload(a.data(), a.size() * sizeof(aclFloatComplex));
        Factor(session, 2, 2, matrix.As<aclFloatComplex>(), 2, pivots.As<int>(), info.As<int>());
        CheckInfo(info, 1);
        int ipiv[2];
        pivots.Download(ipiv, sizeof(ipiv));
        matrix.Download(a.data(), a.size() * sizeof(aclFloatComplex));
        Require(ipiv[0] == 2 && ipiv[1] == 2, "overflow-safe L1 pivot order");
        for (auto z : a) Require(std::isfinite(z.real) && std::isfinite(z.imag), "finite LU factor");
        Require(std::abs(double(a[1].real) - 2.0 / 3.0) <= std::ldexp(1.0, -24), "L21 accuracy");
        Require(std::abs(std::ldexp(double(a[3].real), -exponent) - 5.0 / 3.0) <= std::ldexp(1.0, -22), "U22 accuracy");
    }
    const float tiny = std::numeric_limits<float>::denorm_min();
    for (auto column :
         {std::vector<aclFloatComplex>{{tiny, 0}, {2 * tiny, 0}}, std::vector<aclFloatComplex>{{1, 2}, {2, 1}},
          std::vector<aclFloatComplex>{{-0.0f, -0.0f}, {tiny, 0}}})
    {
        int expected = column[0].real == 1.0f ? 1 : 2;
        DeviceBuffer matrix(2 * sizeof(aclFloatComplex)), pivots(sizeof(int)), info(sizeof(int));
        matrix.Upload(column.data(), 2 * sizeof(aclFloatComplex));
        Factor(session, 2, 1, matrix.As<aclFloatComplex>(), 2, pivots.As<int>(), info.As<int>());
        CheckInfo(info, 1);
        int pivot;
        pivots.Download(&pivot, sizeof(pivot));
        Require(pivot == expected, "subnormal and equal L1 pivot order");
    }
}

// Device regression: use the actual public APIs after building the modified library.
bool WithinFourUlps(float actual, float expected)
{
    if (!std::isfinite(actual)) return false;
    for (int step = 0; step <= 4; ++step)
    {
        if (actual == expected) return true;
        actual = std::nextafter(actual, expected);
    }
    return false;
}

void DivisionRangeRegression(const Session& session)
{
    for (float real : {0x1p126f, 0x1p127f, -0x1p127f, 0x1.fffffep127f})
        for (float imag : {real, -real, 0x1p-126f})
        {
            aclFloatComplex numerator{real, imag}, divisor{1, 1};
            auto expected = Value(numerator) / Value(divisor);
            std::vector<aclFloatComplex> column{divisor, numerator};
            DeviceBuffer matrix(column.size() * sizeof(aclFloatComplex)), info(sizeof(int));
            matrix.Upload(column.data(), column.size() * sizeof(aclFloatComplex));
            Factor(session, 2, 1, matrix.As<aclFloatComplex>(), 2, nullptr, info.As<int>());
            CheckInfo(info, 1);
            matrix.Download(column.data(), column.size() * sizeof(aclFloatComplex));
            Require(WithinFourUlps(column[1].real, float(expected.real())) &&
                        WithinFourUlps(column[1].imag, float(expected.imag())),
                    "large numerator LU factor");

            // LU for [[1+i, -a], [0, 1]]: inverse upper-right entry is a/(1+i).
            // Small-resident getri uses the prepared-divisor path.
            std::vector<aclFloatComplex> lu{divisor, {0, 0}, {-real, -imag}, {1, 0}};
            DeviceBuffer factors(lu.size() * sizeof(aclFloatComplex));
            factors.Upload(lu.data(), lu.size() * sizeof(aclFloatComplex));
            int elements = 0;
            Check(aclsolverCgetri_bufferSize(session.handle, 2, factors.As<aclFloatComplex>(), 2, &elements),
                  "getri query");
            DeviceBuffer workspace(static_cast<size_t>(elements) * sizeof(aclFloatComplex));
            Check(aclsolverCgetri(session.handle, 2, factors.As<aclFloatComplex>(), 2, nullptr,
                                  workspace.As<aclFloatComplex>(), elements, info.As<int>()),
                  "getri range");
            session.Sync();
            CheckInfo(info, 1);
            factors.Download(lu.data(), lu.size() * sizeof(aclFloatComplex));
            Require(WithinFourUlps(lu[2].real, float(expected.real())) &&
                        WithinFourUlps(lu[2].imag, float(expected.imag())),
                    "large numerator inverse");
        }
}

void RunRegression(const Session& session)
{
    PivotRangeRegression(session);
    DivisionRangeRegression(session);
    PanelRegression(session);
    VectorBatched(session);
    for (int n : {3, 4, 5, 8}) ShiftedBatched(session, n);
    Invalid(session);
    Capacity(session);
    for (int n : {1, 2, 4, 32, 33, 90, 129, 257})
        for (bool batched : {false, true}) InvalidPivots(session, n, batched);
    Singular(session);
    MixedSingular(session, 32, true);
    for (int n : {32, 64, 90, 128, 129, 132, 152, 153, 257}) MixedSingular(session, n, false);
    for (int n : {1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257}) Single(session, n, n, true);
    for (auto shape : {std::pair<int, int>{35, 67},
                       {67, 35},
                       {4, 70},
                       {70, 4},
                       {8, 1792},
                       {8, 1793},
                       {32, 6632},
                       {680, 9},
                       {3574, 15}})
        Single(session, shape.first, shape.second, true);
    Single(session, 8, 8, false);
    for (int n : {1, 2, 3, 31, 32}) Batched(session, n, true);
    for (int n : {2, 4, 8, 31, 32, 33, 64, 65, 96, 97, 104, 105, 128, 129, 131, 132, 152, 153, 256, 257})
        Batched(session, n, false);
    Batched(session, 90, false, false, 129, true);
    Batched(session, 95, false, true, 67, true);
    Batched(session, 32, true, true);
    Batched(session, 129, false, true);
    Single(session, 8, 1793, false);
}
}  // namespace

// 查询入口不读 A（既不读内容也不读地址），两段式调用第一步允许传 nullptr
// （与 sgeqrf/sorgqr/sormqr/sgels/xlarft 的 bufferSize 口径一致）。独立于回归
// 主流程先行执行，避免依赖存量回归步骤的结果（issue #671）。
void NullptrQueryA(const Session& session)
{
    int lwork = -1;
    Require(aclsolverCgetri_bufferSize(session.handle, 4, nullptr, 4, &lwork) == ACLSOLVER_STATUS_SUCCESS,
            "bufferSize nullptr A status");
    Require(lwork == 16, "bufferSize nullptr A result");
    lwork = -1;
    Require(aclsolverCgetri_bufferSize(session.handle, 0, nullptr, 1, &lwork) == ACLSOLVER_STATUS_SUCCESS,
            "bufferSize nullptr A zero order status");
    Require(lwork == 0, "bufferSize nullptr A zero order result");
    std::cout << "bufferSize nullptr A query passed" << std::endl;
}

int main(int argc, char** argv)
{
    try
    {
        Require(argc == 1 || (argc == 2 && (std::string(argv[1]) == "--panel-regression" ||
                                            std::string(argv[1]) == "--memory-regression" ||
                                            std::string(argv[1]) == "--pivot-range-regression" ||
                                            std::string(argv[1]) == "--division-range-regression")),
                "usage: complex_solver_test "
                "[--panel-regression|--memory-regression|--pivot-range-regression|--division-range-regression]");
        Session session(0);
        NullptrQueryA(session);
        if (argc == 2)
        {
            if (std::string(argv[1]) == "--panel-regression")
                PanelRegression(session);
            else if (std::string(argv[1]) == "--pivot-range-regression")
                PivotRangeRegression(session);
            else if (std::string(argv[1]) == "--division-range-regression")
                DivisionRangeRegression(session);
            else
                MemoryRegression(session);
            std::cout << "complex solver focused regression passed" << std::endl;
            return 0;
        }
        RunRegression(session);
        std::cout << "complex solver regression passed" << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
