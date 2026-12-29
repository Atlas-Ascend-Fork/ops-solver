/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cann_ops_solver.h"
#include "xhetrf/kernel/xhetrf_factor.hpp"
#include "xhetrf/kernel/xhetrf_launch.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void Require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}
}  // namespace

extern "C" int CheckInvalidEnum(aclsolverHandle_t handle, void* matrix, int* info, int invalidUplo);

extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream)
{
    if (Mock::failGetStream)
    {
        return ACLSOLVER_STATUS_INTERNAL_ERROR;
    }
    *stream = Mock::stream;
    return ACLSOLVER_STATUS_SUCCESS;
}

void Xhetrf::Launch(void* stream, bool, int64_t, float*, int64_t, int64_t*, int*)
{
    Require(stream == Mock::stream, "unexpected launch stream");
    ++Mock::launches;
}

namespace
{
using namespace Mock;
alignas(void*) int handle;
constexpr auto LOWER = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto OK = ACLSOLVER_STATUS_SUCCESS;
constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;
constexpr auto FP32 = ACLSOLVER_C_32F;
constexpr auto FP64 = ACLSOLVER_C_64F;

void Query()
{
    size_t device = 33;
    size_t host = 44;
    stream = nullptr;
    auto query = [&](aclsolverDataType_t type, int64_t lda, const int64_t* ipiv) {
        return aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, 2, type, nullptr, lda, ipiv, type, &device, &host);
    };
    Require(query(ACLSOLVER_R_32F, 2, nullptr) == ACLSOLVER_STATUS_NOT_SUPPORTED, "accepted FP32 real");
    Require(query(ACLSOLVER_R_64F, 2, nullptr) == ACLSOLVER_STATUS_NOT_SUPPORTED, "accepted FP64 real");
    Require(query(FP64, INT64_MAX, pivots) == INVALID, "accepted overflowing matrix span");
    Require(device == 33 && host == 44, "failed query modified workspace sizes");
    Require(query(FP64, 5, nullptr) == OK && host == 8 * sizeof(double) && device == 0, "unexpected FP64 workspace");
    Require(query(ACLSOLVER_C_64F, 5, pivots) == OK && host == sizeof(matrix) + sizeof(pivots),
            "unexpected complex FP64 workspace");
    Require(query(FP32, 2, pivots) == OK && host == 0 && device == 0, "unexpected FP32 workspace");
    const auto mixed =
        aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, 2, FP32, nullptr, 2, nullptr, FP64, &device, &host);
    Require(mixed == ACLSOLVER_STATUS_NOT_SUPPORTED, "accepted mixed precision");
    const auto aliased =
        aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, 2, FP32, nullptr, 2, nullptr, FP32, &host, &host);
    Require(aliased == INVALID, "accepted aliased workspace outputs");
    const auto noDevice =
        aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, 2, FP32, nullptr, 2, nullptr, FP32, nullptr, &host);
    const auto noHost =
        aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, 2, FP32, nullptr, 2, nullptr, FP32, &device, nullptr);
    Require(noDevice == INVALID && noHost == INVALID, "accepted a missing workspace output");
}

void QueryNoContext()
{
    size_t device = 33;
    size_t host = 44;
    hasContext = false;
    const auto status =
        aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, 2, FP64, nullptr, 2, pivots, FP64, &device, &host);
    Require(status == ACLSOLVER_STATUS_NOT_INITIALIZED, "query ignored missing context");
    Require(device == 33 && host == 44, "failed environment check changed workspace sizes");
}

void WorkspaceLimit(aclsolverDataType_t type, int64_t n, size_t elementBytes)
{
    // n is the largest order whose matrix alone fits in PTRDIFF_MAX. Query only, no allocation.
    size_t device = 33;
    size_t host = 44;
    auto query = [&](int64_t order, const int64_t* ipiv)
    {
        return aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, order, type, nullptr, order, ipiv, type, &device,
                                            &host);
    };
    const size_t matrixBytes = static_cast<size_t>(n) * n * elementBytes;
    const size_t pivotBytes = static_cast<size_t>(n) * sizeof(int64_t);
    Require(query(n, nullptr) == OK && device == 0 && host == matrixBytes, "wrong maximum matrix size");
    Require(query(n + 1, nullptr) == INVALID && device == 0 && host == matrixBytes, "accepted oversized matrix");
    device = 33;
    host = 44;
    const auto status = query(n, pivots);
    // Only complex FP64 on a 32-bit Host crosses this limit when the pivots are added.
    if (PTRDIFF_MAX == INT32_MAX && type == ACLSOLVER_C_64F)
    {
        Require(status == INVALID && device == 33 && host == 44, "accepted overflowing pivot workspace");
        return;
    }
    Require(status == OK && device == 0 && host == matrixBytes + pivotBytes, "wrong maximum pivot workspace");
}

void Params()
{
    aclsolverParams_t params = nullptr;
    size_t device = 0;
    size_t host = 0;
    auto query = [&]() {
        return aclsolverDnXhetrf_bufferSize(&handle, params, LOWER, 1, FP32, nullptr, 1, nullptr, FP32, &device, &host);
    };
    Require(aclsolverDnCreateParams(&params) == OK, "create params failed");
    Require(query() == OK, "query rejected valid params");
    Require(aclsolverDnDestroyParams(params) == OK, "destroy params failed");
    Require(query() == INVALID, "query accepted destroyed params");
}

template <typename T>
void LargeComplexPivot(T large)
{
    using Scalar = Xhetrf::Value<T>;
    T data[8] = {large, large, large / 2, large / 2, 0, 0, 0, 0};
    const Xhetrf::Triangle<T, T*> lower{data, 2, 2, false};
    int64_t indices[2]{};
    Require(lower.Factor(indices, 0, 1) == 0, "large complex pivot factorization failed");
    Require(indices[0] == 1 && indices[1] == 2, "unexpected pivot indices");
    Require(data[2] == T(0.5) && data[3] == T(0.5), "incorrect multiplier");
    Require(data[6] == -large / 2 && data[7] == 0, "incorrect trailing diagonal");

    // Both unscaled norms would be infinite, hiding the need for a 2x2 pivot.
    lower.Store(1, 0, {Scalar::MAX_VALUE, Scalar::MAX_VALUE});
    lower.Store(1, 1, {});
    Require(lower.Choose(0, true).width == 2, "expected a 2x2 pivot");
}

void HostFactor(const std::string& scenario)
{
    double work[10]{};
    // Imaginary input on the diagonal is ignored. The unused triangle is a sentinel.
    const double input[] = {4, 7, 2, 0, 91, 92, 3, -9};
    std::copy_n(input, 8, matrix);
    if (scenario == "read_failure")
        failCopyTo = work;
    else if (scenario == "write_failure")
        failCopyTo = matrix;
    else if (scenario == "pivot_failure")
        failCopyTo = pivots;
    else if (scenario == "info_failure")
        failCopyTo = &info;
    else if (scenario == "unknown_workspace")
        failAttributesFor = work;
    else
        Require(scenario == "complex_lower", "unknown transfer scenario");

    const auto status = aclsolverDnXhetrf(&handle, nullptr, LOWER, 2, FP64, matrix, 2, pivots, FP64, nullptr, 0, work,
                                          sizeof(work), &info);
    Require(launches == 0 && matrix[4] == 91, "unexpected launch or upper triangle write");
    if (failCopyTo != nullptr)
    {
        Require(status == ACLSOLVER_STATUS_EXECUTION_FAILED && info == 99, "copy failure not propagated");
        Require(pivots[0] == (scenario == "info_failure" ? 1 : 0), "unexpected pivot write");
        Require(matrix[2] == (scenario == "read_failure" || scenario == "write_failure" ? 2 : 0.5),
                "incorrect transfer order");
        return;
    }
    Require(status == OK && info == 0, "Hermitian factorization failed");
    Require(matrix[0] == 4 && matrix[1] == 0 && matrix[2] == 0.5 && matrix[6] == 2 && matrix[7] == 0,
            "wrong Hermitian factors");
    Require(pivots[0] == 1 && pivots[1] == 2, "wrong pivots");
}

void QueryAddress(const std::string& scenario)
{
    size_t device = 33;
    size_t host = 44;
    if (scenario == "query_unknown_handle")
        failAttributesFor = &handle;
    else if (scenario == "query_unknown_device_size")
        failAttributesFor = &device;
    else if (scenario == "query_unknown_host_size")
        failAttributesFor = &host;
    else if (scenario == "query_handle_on_device")
        deviceAddress = &handle;
    else if (scenario == "query_device_size_on_device")
        deviceAddress = &device;
    else if (scenario == "query_host_size_on_device")
        deviceAddress = &host;
    else
        throw std::runtime_error("unknown query address scenario");

    const auto status =
        aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, 2, FP64, nullptr, 2, pivots, FP64, &device, &host);
    if (deviceAddress != nullptr)
    {
        Require(status == INVALID && device == 33 && host == 44, "accepted Device pointer in Host query");
        return;
    }
    Require(status == OK && device == 0 && host == 8 * sizeof(double) + sizeof(pivots), "wrong Host query result");
    if (scenario == "query_unknown_handle") HostFactor("complex_lower");
}

void RejectAddress(const std::string& scenario)
{
    alignas(double) unsigned char storage[8 * sizeof(double) + 1]{};
    void* work = storage;
    int expectedInfo = -11;
    if (scenario == "reject_device_workspace")
        deviceAddress = work;
    else if (scenario == "reject_misaligned_workspace")
    {
        work = storage + 1;
        failAttributesFor = work;
    }
    else
    {
        Require(scenario == "reject_unknown_matrix", "unknown address rejection scenario");
        failAttributesFor = matrix;
        expectedInfo = -5;
    }
    const auto status = aclsolverDnXhetrf(&handle, nullptr, LOWER, 2, FP64, matrix, 2, nullptr, FP64, nullptr, 0, work,
                                          8 * sizeof(double), &info);
    Require(status == INVALID && info == expectedInfo && launches == 0, "wrong address rejection result");
}

void ComplexUpper()
{
    // The Schur complement is 3 - |2i|^2 / 4.
    const double input[] = {3, 0, 91, 92, 0, 2, 4, 0};
    const double expected[] = {2, 0, 91, 92, 0, 0.5, 4, 0};
    std::copy_n(input, 8, matrix);
    double work[8]{};
    constexpr auto type = ACLSOLVER_C_64F;
    const auto status = aclsolverDnXhetrf(&handle, nullptr, ACLSOLVER_FILL_MODE_UPPER, 2, type, matrix, 2, nullptr,
                                          type, nullptr, 0, work, sizeof(work), &info);
    Require(status == OK && info == 0 && launches == 0, "complex factorization failed");
    Require(std::equal(expected, expected + 8, matrix), "wrong transpose or unused triangle write");
}

void PivotBlock(const std::string& scenario)
{
    using Lower = Xhetrf::Triangle<double, double*>;
    double data[18]{};
    const Lower lower{data, 3, 3, false};
    int64_t indices[3]{};
    if (scenario == "degenerate_block")
    {
        const Lower::Scalar value{3, -4};
        Require(value.DivideBy(0.0).Magnitude() == 0 && value.DivideBy(-0.0).Magnitude() == 0,
                "zero divisor guard failed");
        Lower::PivotBlock block{};
        Require(!lower.PrepareBlock(0, 1, block), "accepted a zero scalar pivot");
        Require(!lower.PrepareBlock(0, 2, block), "accepted a zero off-diagonal");
        lower.Store(0, 0, {1, 0});
        lower.Store(1, 0, {1, 0});
        lower.Store(1, 1, {1, 0});
        Require(!lower.PrepareBlock(0, 2, block), "accepted a zero determinant");
        return;
    }
    // The first interchange moves row 3 to position 2. The trailing multiplier is i / (2i).
    lower.Store(2, 0, {0, 2});
    lower.Store(2, 1, {0, 1});
    lower.Store(1, 1, {4, 0});
    Require(lower.Factor(indices, 0, 1) == 0, "2x2 pivot failed");
    Require(indices[0] == -3 && indices[1] == -3 && indices[2] == 3, "wrong paired pivot");
    const auto x = lower.Load(2, 0);
    Require(x.re == 0.5 && x.im == 0 && lower.Load(2, 1).Magnitude() == 0, "wrong block multipliers");
    Require(lower.Load(2, 2).re == 4, "wrong trailing update");
}

void ConjugateSwap()
{
    // Interchanging rows 1 and 3 conjugates both entries crossing the diagonal.
    float data[18]{};
    const Xhetrf::Triangle<float, float*> lower{data, 3, 3, false};
    lower.Store(0, 0, {1, 0});
    lower.Store(1, 0, {2, 3});
    lower.Store(2, 0, {4, 5});
    lower.Store(2, 1, {6, 7});
    lower.Store(2, 2, {8, 0});
    lower.Interchange(0, {2, 1});
    Require(lower.Load(1, 0).im == -7 && lower.Load(2, 0).im == -5 && lower.Load(2, 1).im == -3,
            "interchange omitted conjugation");
}

void PivotChoice(const std::string& scenario)
{
    double data[32]{};
    const Xhetrf::Triangle<double, double*> lower{data, 4, 4, false};
    if (scenario == "singular")
    {
        data[0] = 1;
        data[11] = 42;
        data[20] = 2;
        Require(lower.Factor(static_cast<int64_t*>(nullptr), 0, 1) == 2, "first zero pivot was not reported");
        Require(data[11] == 0, "imaginary part of singular diagonal was preserved");
        return;
    }
    Require(scenario == "swap", "unknown pivot scenario");
    lower.Store(2, 0, {0, 2});
    lower.Store(1, 1, {3, 0});
    lower.Store(2, 2, {4, 0});
    lower.Store(3, 3, {6, 0});
    int64_t indices[4]{};
    const int64_t expected[] = {3, 2, 3, 4};
    Require(lower.Factor(indices, 0, 1) == 0, "nonadjacent interchange failed");
    Require(std::equal(indices, indices + 4, expected), "unexpected pivots");
    Require(lower.Load(2, 0).im == -0.5 && lower.Load(2, 2).re == -1, "wrong factors");
}

template <typename T>
void CheckPivotThreshold()
{
    T data[18]{};
    const Xhetrf::Triangle<T, T*> lower{data, 3, 3, false};
    // 1 < alpha * 4, but 1 >= alpha * 4 * 4 / 16 after examining the pivot row.
    lower.Store(0, 0, {1, 0});
    lower.Store(1, 0, {-4, 0});
    lower.Store(2, 1, {16, 0});
    const auto retained = lower.Choose(0, true);
    Require(retained.index == 0 && retained.width == 1, "ignored second diagonal test");

    // Equal column maxima must resolve to the first row in physical storage order.
    const Xhetrf::Triangle<T, T*> upper{data, 3, 3, true};
    upper.Store(0, 0, {});
    upper.Store(1, 0, {0, -4});
    upper.Store(2, 0, {4, 0});
    upper.Store(2, 1, {});
    upper.Store(2, 2, {8, 0});
    const auto first = upper.Choose(0, true);
    Require(first.index == 2 && first.width == 1, "wrong upper pivot tie break");
}

template <typename T>
void CheckExtremeValues()
{
    using V = Xhetrf::Value<T>;
    const T tiny = std::numeric_limits<T>::denorm_min();
    Require(V{0, tiny}.Magnitude() == tiny, "lost subnormal pivot");
    Require(V{0, -V::MAX_VALUE}.Magnitude() == V::MAX_VALUE / 2, "wrong imaginary magnitude");
    Require(V{1, 2}.DivideBy(T{}).Magnitude() == 0, "missing division guard");
    T data[8]{};
    const Xhetrf::Triangle<T, T*> upper{data, 2, 2, true};
    typename Xhetrf::Triangle<T, T*>::PivotBlock block{};
    Require(!upper.PrepareBlock(0, 2, block), "accepted empty pivot block");
    const int result = upper.Factor(static_cast<int64_t*>(nullptr), 0, 1);
    Require(result == 2, "overwrote the first singular index in upper order");
}

void CheckFloatBlock()
{
    float data[32]{};
    const Xhetrf::Triangle<float, float*> lower{data, 4, 4, false};
    lower.Store(2, 0, {2, 0});
    lower.Store(1, 1, {4, 0});
    lower.Store(3, 1, {1, 0});
    lower.Store(3, 3, {5, 0});
    int64_t indices[4]{};
    const int64_t expected[] = {-3, -3, 3, 4};
    const int result = lower.Factor(indices, 0, 1);
    Require(result == 0 && std::equal(indices, indices + 4, expected), "unexpected FP32 paired pivot");
    Require(lower.Load(3, 2).re == 0.25f && lower.Load(3, 3).re == 4.75f, "wrong trailing block update");
}

void CheckRuntime(const std::string& scenario)
{
    auto expected = INVALID;
    if (scenario == "context_failure")
    {
        contextError = 1;
        expected = ACLSOLVER_STATUS_NOT_INITIALIZED;
    }
    else if (scenario == "missing_soc")
    {
        soc = nullptr;
        expected = ACLSOLVER_STATUS_ARCH_MISMATCH;
    }
    else if (scenario == "device_failure")
        deviceError = 1;
    else if (scenario == "foreign_device")
        currentDevice = 1;
    else
    {
        Require(scenario == "launch_success", "unknown runtime scenario");
        expected = OK;
    }
    const auto status =
        aclsolverDnXhetrf(&handle, nullptr, LOWER, 2, FP32, matrix, 2, pivots, FP32, nullptr, 0, nullptr, 0, &info);
    Require(status == expected && info == 99, "unexpected runtime status or info");
    Require(launches == (expected == OK ? 1 : 0), "wrong kernel launch count");
}

void CheckBufferGuards(const std::string& scenario)
{
    double work[10]{};
    void* a = matrix;
    int* result = &info;
    int expectedInfo = 99;
    if (scenario == "missing_matrix")
    {
        a = nullptr;
        expectedInfo = -5;
    }
    else if (scenario == "offset_matrix")
    {
        a = matrix + 1;
        expectedInfo = -5;
    }
    else if (scenario == "null_info")
        result = nullptr;
    else if (scenario == "pivot_info")
        result = reinterpret_cast<int*>(pivots);
    else
    {
        Require(scenario == "misaligned_matrix", "unknown buffer scenario");
        a = reinterpret_cast<unsigned char*>(matrix) + 1;
        expectedInfo = -5;
    }
    const auto status =
        aclsolverDnXhetrf(&handle, nullptr, LOWER, 2, FP64, a, 2, pivots, FP64, nullptr, 0, work, sizeof(work), result);
    Require(status == INVALID && info == expectedInfo, "unexpected buffer rejection");
    Require(pivots[0] == 0 && launches == 0, "buffer rejection wrote pivots or launched a kernel");
}

void CheckShapeLimits()
{
    size_t device = 33;
    size_t host = 44;
    const int64_t beyondInfo = static_cast<int64_t>(std::numeric_limits<int>::max()) + 1;
    const auto large = aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, beyondInfo, FP32, nullptr, beyondInfo,
                                                    nullptr, FP32, &device, &host);
    const auto empty =
        aclsolverDnXhetrf_bufferSize(&handle, nullptr, LOWER, 0, FP32, nullptr, 0, nullptr, FP32, &device, &host);
    Require(large == INVALID && empty == INVALID, "accepted an invalid matrix order or stride");
    Require(device == 33 && host == 44, "invalid dimensions modified workspace sizes");
}

void GuardFailure(const std::string& scenario)
{
    double work[10]{};
    auto expected = INVALID;
    int expectedInfo = 99;
    if (scenario == "no_context")
    {
        hasContext = false;
        expected = ACLSOLVER_STATUS_NOT_INITIALIZED;
    }
    else if (scenario == "wrong_soc")
    {
        soc = "Ascend910B";
        expected = ACLSOLVER_STATUS_ARCH_MISMATCH;
    }
    else if (scenario == "null_handle")
        expected = ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    else if (scenario == "negative_n")
        expectedInfo = -3;
    else if (scenario == "short_lda")
        expectedInfo = -6;
    else if (scenario == "missing_work")
        expectedInfo = -11;
    else if (scenario == "get_stream")
    {
        failGetStream = true;
        expected = ACLSOLVER_STATUS_INTERNAL_ERROR;
    }
    else if (scenario == "range")
    {
        failRangeFor = matrix;
        expectedInfo = -5;
    }
    else
        Require(scenario == "host_info", "unknown guard scenario");
    int hostInfo = 89;
    const auto status = aclsolverDnXhetrf(
        scenario == "null_handle" ? nullptr : &handle, nullptr, LOWER, scenario == "negative_n" ? -1 : 2, FP64, matrix,
        scenario == "short_lda" ? 1 : 2, pivots, FP64, nullptr, 0, scenario == "missing_work" ? nullptr : work,
        sizeof(work), scenario == "host_info" ? &hostInfo : &info);
    Require(status == expected && info == expectedInfo && hostInfo == 89 && launches == 0, "wrong guard result");
}

void Execute(const std::string& scenario)
{
    double work[10]{};
    auto run = [&](aclsolverDataType_t type, int64_t n, void* a, int64_t* ipiv, size_t bytes)
    {
        return aclsolverDnXhetrf(&handle, nullptr, LOWER, n, type, a, n == 0 ? 1 : n, ipiv, type, nullptr, 0, work,
                                 bytes, &info);
    };
    if (scenario == "stream")
    {
        stream = nullptr;
        Require(run(FP32, 2, matrix, pivots, 0) == INVALID && info == 99, "unexpected null stream result");
    }
    else if (scenario == "size")
    {
        Require(run(FP64, 2, matrix, pivots, sizeof(work) - 1) == INVALID && info == -12, "short workspace");
    }
    else if (scenario == "address")
    {
        Require(run(FP32, 2, work, nullptr, 0) == INVALID && info == -5, "host matrix");
        Require(run(FP32, 5, matrix, nullptr, 0) == INVALID && info == -5, "short matrix");
        Require(run(FP32, 2, matrix, pivots + 1, 0) == INVALID && info == -7, "short pivot array");
        Require(run(FP32, 2, matrix, reinterpret_cast<int64_t*>(matrix), 0) == INVALID && info == -7,
                "matrix overlaps pivots");
        Require(run(FP32, 2, &info, nullptr, 0) == INVALID && info == -7, "aliased info was modified");
    }
    else if (scenario == "empty")
    {
        Require(run(FP64, 0, nullptr, nullptr, 0) == OK && info == 0, "empty problem failed");
    }
    else if (scenario == "launch")
    {
        launchError = 1;
        Require(run(FP32, 2, matrix, pivots, 0) == ACLSOLVER_STATUS_EXECUTION_FAILED && launches == 1,
                "unexpected launch failure result");
        return;
    }
    else
    {
        Require(scenario == "sync", "unknown scenario");
        syncError = 1;
        Require(run(FP64, 2, matrix, pivots, sizeof(work)) == ACLSOLVER_STATUS_EXECUTION_FAILED && info == 99,
                "unexpected synchronization failure result");
        Require(run(FP64, -1, matrix, pivots, sizeof(work)) == ACLSOLVER_STATUS_EXECUTION_FAILED && info == 99,
                "argument error overwrote info after a failed synchronization");
    }
    Require(launches == 0, "unexpected kernel launch");
}

void RunFactorCase(const std::string& scenario)
{
    if (scenario == "large_complex_pivot")
    {
        LargeComplexPivot(2.0e38f);
        LargeComplexPivot(1.0e308);
    }
    else if (scenario == "complex_upper")
        ComplexUpper();
    else if (scenario == "conjugate_swap")
        ConjugateSwap();
    else if (scenario == "block_swap" || scenario == "degenerate_block")
        PivotBlock(scenario);
    else if (scenario.rfind("pivot_", 0) == 0)
        PivotChoice(scenario.substr(6));
    else if (scenario == "float_block")
        CheckFloatBlock();
    else if (scenario == "threshold")
    {
        CheckPivotThreshold<float>();
        CheckPivotThreshold<double>();
    }
    else if (scenario == "extreme_values")
    {
        CheckExtremeValues<float>();
        CheckExtremeValues<double>();
    }
    else
        Execute(scenario);
}

void RunQueryCase(const std::string& scenario)
{
    if (scenario == "query")
        Query();
    else if (scenario == "query_no_context")
        QueryNoContext();
    else if (scenario.rfind("query_", 0) == 0)
        QueryAddress(scenario);
    else if (scenario.rfind("reject_", 0) == 0)
        RejectAddress(scenario);
    else if (scenario == "workspace_limit")
    {
        WorkspaceLimit(ACLSOLVER_C_64F, PTRDIFF_MAX == INT32_MAX ? 11585 : 759250124, 2 * sizeof(double));
    }
    else if (scenario == "invalid_uplo" || scenario == "invalid_type")
    {
        const int valid = CheckInvalidEnum(&handle, matrix, &info, scenario == "invalid_uplo");
        Require(valid, "wrong invalid enum result");
        Require(launches == 0, "invalid enum launched a kernel");
    }
    else if (scenario == "shape_limits")
        CheckShapeLimits();
    else
        RunFactorCase(scenario);
}

void CheckColumnDistribution(int64_t remaining, uint32_t cores, uint32_t expected)
{
    const uint32_t blocks = Xhetrf::UpdateBlocks(remaining, cores);
    Require(blocks == expected && blocks > 0, "wrong number of update blocks");
    std::vector<int> visits(remaining);
    for (uint32_t block = 0; block < blocks; ++block)
    {
        for (int64_t col = block; col < remaining; col += blocks)
        {
            ++visits[col];
        }
    }
    for (int count : visits)
    {
        Require(count == 1, "a trailing column was skipped or assigned twice");
    }
}

void CheckParallelTail(bool upper, int64_t width)
{
    constexpr int64_t n = 129;
    const int64_t split = Xhetrf::ParallelSteps(n);
    Require(split == 65, "unexpected prefix length");
    // A 2x2 pivot at the final parallel step also consumes the first column of the tail.
    const int64_t k = split - 1;
    const int64_t first = k + width;
    std::vector<float> data(2 * n * n);
    std::vector<int64_t> indices(n);
    const Xhetrf::Triangle<float, float*> t{data.data(), n, n, upper};
    for (int64_t i = 0; i < n; ++i)
    {
        t.Store(i, i, {4, 0});
        indices[t.Physical(i)] = t.Physical(i) + 1;
    }
    if (width == 2)
    {
        t.Store(k, k, {});
        t.Store(k + 1, k + 1, {});
        t.Store(k + 1, k, {0, 2});
        indices[t.Physical(k)] = -(t.Physical(k + 1) + 1);
        indices[t.Physical(k + 1)] = indices[t.Physical(k)];
    }
    t.Store(first, k, {0.25F, -0.5F});
    t.Store(first + 1, first, {0, 2});
    t.Store(first + 2, first + 2, {});
    const auto expected = indices;
    for (int64_t i = first; i < n; ++i)
    {
        indices[t.Physical(i)] = -77;
    }
    // The last slot held the parallel step width and must become a valid pivot again.
    indices[t.Physical(n - 1)] = width;
    const int result = t.Factor(indices.data(), 0, 1, first);
    Require(result == t.Physical(first + 2) + 1, "tail singular index is not in physical order");
    Require(indices == expected, "damaged a packed pivot or left a stale width");
    const auto packed = t.Load(first, k);
    Require(packed.re == 0.25F && packed.im == -0.5F, "tail overwrote a prefix multiplier");
    Require(t.Load(first + 1, first).im == 0.5F && t.Load(first + 1, first + 1).re == 3, "incorrect tail factor");
}

void CheckParallel(const std::string& name)
{
    using Xhetrf::ParallelSteps;
    using Xhetrf::UpdateBlocks;
    if (name == "empty")
    {
        Require(ParallelSteps(-1) == 0 && ParallelSteps(0) == 0, "invalid parallel prefix");
        Require(UpdateBlocks(-1, 72) == 0 && UpdateBlocks(0, 72) == 0, "empty update launched blocks");
    }
    else if (name == "threshold")
    {
        Require(ParallelSteps(127) == 0 && ParallelSteps(128) == 0, "wrong small-matrix dispatch");
        Require(ParallelSteps(129) == 65 && ParallelSteps(130) == 66, "wrong parallel tail length");
    }
    else if (name == "block_tail")
    {
        CheckColumnDistribution(1, 72, 1);
        CheckColumnDistribution(16, 72, 1);
        CheckColumnDistribution(17, 72, 2);
        CheckColumnDistribution(33, 72, 3);
    }
    else if (name == "core_limit")
    {
        CheckColumnDistribution(1151, 72, 72);
        CheckColumnDistribution(1152, 72, 72);
        CheckColumnDistribution(1153, 72, 72);
        CheckColumnDistribution(4097, 3, 3);
    }
    else if (name == "fallback")
    {
        CheckColumnDistribution(513, 1, 1);
        CheckColumnDistribution(17, 0, 2);
        CheckColumnDistribution(513, 0, 32);
    }
    else if (name == "large_order")
    {
        Require(ParallelSteps(INT32_MAX) == INT32_MAX - 64, "parallel prefix overflow");
        constexpr uint32_t expected = static_cast<uint32_t>(INT32_MAX) / 16 + 1;
        Require(UpdateBlocks(INT32_MAX, UINT32_MAX) == expected, "parallel block count overflow");
    }
    else
    {
        Require(name == "lower_1x1" || name == "upper_1x1" || name == "lower_2x2" || name == "upper_2x2",
                "unknown parallel scenario");
        CheckParallelTail(name.rfind("upper_", 0) == 0, name.find("2x2") == std::string::npos ? 1 : 2);
    }
}

void RunCase(const std::string& scenario)
{
    if (scenario == "params")
        Params();
    else if (scenario.rfind("guard_", 0) == 0)
        GuardFailure(scenario.substr(6));
    else if (scenario.rfind("host_", 0) == 0)
        HostFactor(scenario.substr(5));
    else if (scenario.rfind("runtime_", 0) == 0)
        CheckRuntime(scenario.substr(8));
    else if (scenario.rfind("buffer_", 0) == 0)
        CheckBufferGuards(scenario.substr(7));
    else if (scenario.rfind("parallel_", 0) == 0)
        CheckParallel(scenario.substr(9));
    else
        RunQueryCase(scenario);
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        Require(argc == 2, "expected one scenario");
        RunCase(argv[1]);
    }
    catch (const std::runtime_error& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
