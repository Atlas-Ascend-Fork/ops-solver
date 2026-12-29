/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <climits>
#include <complex>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "cann_ops_solver.h"
#include "cungtr/kernel/cungtr_launch.h"
#include "utils/form_q/kernel.hpp"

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

extern "C" int InvalidEnum(aclsolverHandle_t handle, int* info);

extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream)
{
    *stream = Mock::stream;
    return Mock::failGetStream ? ACLSOLVER_STATUS_INTERNAL_ERROR : ACLSOLVER_STATUS_SUCCESS;
}

void Cungtr::Launch(void* stream, bool upper, int n, float* a, int lda, const float* tau, float* work, int* info)
{
    Require(stream == Mock::stream, "unexpected launch stream");
    ++Mock::launches;
    if (Mock::launchError == 0)
    {
        FormQ::Generate<true>(a, tau, work, n, lda, upper, 0);
        *info = 0;
    }
}

namespace
{
using namespace Mock;
using T = std::complex<float>;
using DeviceT = aclsolverFloatComplex;
constexpr auto OK = ACLSOLVER_STATUS_SUCCESS;
constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;
constexpr auto FAILED = ACLSOLVER_STATUS_EXECUTION_FAILED;
constexpr auto LOWER = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto UPPER = ACLSOLVER_FILL_MODE_UPPER;

alignas(void*) int handle;
DeviceT* const a = reinterpret_cast<DeviceT*>(matrix);
DeviceT* const coefficients = reinterpret_cast<DeviceT*>(tau);
DeviceT* const scratch = reinterpret_cast<DeviceT*>(work);

void Scalar(bool upper)
{
    // Two noncommuting reflectors. Reverse both axes and the coefficient order for UPPER.
    const T v{0, 1};
    const T t{0.5f, 0.5f};
    const T phase{0, 1};
    const T submatrix[] = {{0.5f, -0.5f}, {0.5f, -0.5f}, {-0.5f, -0.5f}, {0.5f, 0.5f}};
    const auto ix = [&](int row, int col) { return upper ? (2 - row) + 4 * (2 - col) : row + 4 * col; };
    T data[12];
    std::fill_n(data, 12, T{-5});
    data[ix(2, 0)] = v;
    T factors[2] = {t, T{1} - phase};
    if (upper)
    {
        std::swap(factors[0], factors[1]);
    }
    Require(aclrtMemcpy(matrix, sizeof(matrix), data, sizeof(data), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "failed to initialize the matrix");
    Require(aclrtMemcpy(tau, sizeof(tau), factors, sizeof(factors), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "failed to initialize tau");
    const auto status = aclsolverDnCungtr(&handle, upper ? UPPER : LOWER, 3, a, 4, coefficients, scratch, 2, &info);
    Require(status == OK && info == 0, "failed to generate Q");
    Require(launches == 1 && syncs == 0, "unexpected launch or synchronization count");
    Require(std::memcmp(tau, factors, sizeof(factors)) == 0, "modified tau");
    const auto* bytes = reinterpret_cast<const unsigned char*>(matrix);
    for (int j = 0; j < 3; ++j)
    {
        for (int i = 0; i < 3; ++i)
        {
            const T expected = i == 0 || j == 0 ? T(i == j) : submatrix[(i - 1) + 2 * (j - 1)];
            Require(std::memcmp(bytes + ix(i, j) * sizeof(T), &expected, sizeof(T)) == 0, "wrong matrix entry");
        }
        Require(std::memcmp(bytes + (3 + 4 * j) * sizeof(T), &data[3 + 4 * j], sizeof(T)) == 0,
                "modified matrix padding");
    }
}

void ZeroTau()
{
    // With every reflector inactive, no tail contributes to Q, even if it contains NaN.
    std::fill_n(matrix, sizeof(matrix) / sizeof(float), std::numeric_limits<float>::quiet_NaN());
    const auto status = aclsolverDnCungtr(&handle, UPPER, 3, a, 4, coefficients, scratch, 2, &info);
    Require(status == OK && info == 0, "zero coefficient call failed");
    Require(launches == 1 && syncs == 0, "unexpected zero coefficient execution");
    const auto* bytes = reinterpret_cast<const unsigned char*>(matrix);
    for (int j = 0; j < 3; ++j)
    {
        for (int i = 0; i < 3; ++i)
        {
            const T expected = T(i == j);
            Require(std::memcmp(bytes + (i + 4 * j) * sizeof(T), &expected, sizeof(T)) == 0,
                    "zero coefficients did not produce the identity");
        }
    }
}

aclsolverStatus_t QuerySize(int n, int ld, int* size)
{
    return aclsolverDnCungtr_bufferSize(&handle, LOWER, n, nullptr, ld, nullptr, size);
}

void QueryInvalid(const std::string& name)
{
    int count = -1;
    if (name == "query_shape")
    {
        Require(QuerySize(-1, 1, &count) == INVALID, "accepted negative matrix order");
        Require(QuerySize(0, 0, &count) == INVALID, "accepted zero leading dimension");
        Require(QuerySize(3, 2, &count) == INVALID, "accepted short leading dimension");
        Require(QuerySize(INT_MAX, INT_MAX, &count) == INVALID, "accepted overflowing matrix span");
    }
    else if (name == "query_output")
    {
        Require(QuerySize(3, 3, nullptr) == INVALID, "accepted missing workspace output");
        Require(QuerySize(3, 3, &info) == INVALID && info == 99, "wrong device output result");
        alignas(int) char misaligned[8]{};
        Require(QuerySize(3, 3, reinterpret_cast<int*>(misaligned + 1)) == INVALID, "accepted misaligned output");
    }
    else if (name == "query_handle")
    {
        deviceAddress = &handle;
        Require(QuerySize(2, 2, &count) == INVALID, "accepted device handle");
        Require(aclsolverDnCungtr_bufferSize(nullptr, LOWER, 2, nullptr, 2, nullptr, &count) ==
                    ACLSOLVER_STATUS_HANDLE_IS_NULLPTR,
                "accepted null handle");
    }
    else
    {
        Require(name == "query_environment", "unknown query scenario");
        hasContext = false;
        Require(QuerySize(3, 3, &count) == ACLSOLVER_STATUS_NOT_INITIALIZED, "ignored missing context");
        hasContext = true;
        soc = "Ascend910";
        Require(QuerySize(3, 3, &count) == ACLSOLVER_STATUS_ARCH_MISMATCH, "ignored incompatible architecture");
    }
    Require(count == -1, "failed query modified workspace size");
}

void Query(const std::string& name)
{
    stream = nullptr;
    int count = -1;
    if (name == "query_sizes")
    {
        for (int n : {0, 1, 2, 33, 65536})
        {
            Require(QuerySize(n, n + 1, &count) == OK && count == std::max(0, n - 1), "wrong workspace size");
        }
    }
    else if (name == "query_unknown_host")
    {
        failAttributesFor = &count;
        Require(QuerySize(3, 3, &count) == OK && count == 2, "wrong result for unknown host output");
    }
    else
    {
        QueryInvalid(name);
    }
}

struct Call
{
    int hostInfo = 77;
    int n = 3;
    int ld = 4;
    int lwork = 2;
    int* out = &info;
    DeviceT* mat = a;
    DeviceT* t = coefficients;
    DeviceT* w = scratch;

    void SetOrder(int order)
    {
        n = order;
        lwork = 0;
        t = w = nullptr;
        if (n == 0)
        {
            mat = nullptr;
        }
    }

    void Expect(aclsolverStatus_t status, int value, int expectedLaunches) const
    {
        Require(aclsolverDnCungtr(&handle, LOWER, n, mat, ld, t, w, lwork, out) == status, "unexpected solver status");
        Require(info == value && hostInfo == 77, "wrong solver info");
        Require(launches == expectedLaunches, "unexpected launch count");
        if (n == 1)
        {
            Require(matrix[0] == 1 && matrix[1] == 0, "wrong singleton matrix");
        }
        if (value < 0 || n == 0)
        {
            Require(syncs == 1, "expected one synchronization");
        }
    }
};

struct GuardCase
{
    const char* name;
    void (*prepare)(Call&);
    aclsolverStatus_t status;
    int expectedInfo = 99;
    int expectedLaunches = 0;
};

constexpr GuardCase GUARD_CASES[] = {
    {"context_failure", [](Call&) { contextError = 1; }, ACLSOLVER_STATUS_NOT_INITIALIZED},
    {"missing_soc", [](Call&) { soc = nullptr; }, ACLSOLVER_STATUS_ARCH_MISMATCH},
    {"device_query_failure", [](Call&) { deviceError = 1; }, INVALID},
    {"null_info", [](Call& f) { f.out = nullptr; }, INVALID},
    {"misaligned_info", [](Call& f) { f.out = reinterpret_cast<int*>(reinterpret_cast<unsigned char*>(matrix) + 1); },
     INVALID},
    {"wrapped_matrix", [](Call& f) { f.mat = reinterpret_cast<DeviceT*>(UINTPTR_MAX - (alignof(DeviceT) - 1)); },
     INVALID, -3},
    {"offset_matrix",
     [](Call& f)
     {
         matrixAddress = matrix + 2;
         f.mat = reinterpret_cast<DeviceT*>(matrixAddress);
         f.ld = sizeof(matrix) / (3 * sizeof(DeviceT));
     },
     INVALID, -3},
    {"invalid_matrix_base", [](Call&) { matrixBase = matrix + 2; }, INVALID, -3},
    {"info_matrix", [](Call& f) { f.out = reinterpret_cast<int*>(matrix); }, INVALID},
    {"info_tau", [](Call& f) { f.out = reinterpret_cast<int*>(tau); }, INVALID},
    {"work_matrix", [](Call& f) { f.w = a; }, INVALID, -6},
    {"zero_work", [](Call& f) { f.lwork = 0; }, INVALID, -7},
    {"negative_order", [](Call& f) { f.n = -1; }, INVALID, -2},
    {"short_stride", [](Call& f) { f.ld = 2; }, INVALID, -4},
    {"missing_stream", [](Call&) { stream = nullptr; }, INVALID},
    {"get_stream", [](Call&) { failGetStream = true; }, ACLSOLVER_STATUS_INTERNAL_ERROR},
    {"foreign_device", [](Call&) { currentDevice = 1; }, INVALID},
    {"host_info", [](Call& f) { f.out = &f.hostInfo; }, INVALID},
    {"info_work", [](Call& f) { f.out = reinterpret_cast<int*>(work); }, INVALID},
    {"range_matrix", [](Call&) { failRangeFor = matrix; }, INVALID, -3},
    {"unknown_tau", [](Call&) { failAttributesFor = tau; }, INVALID, -5},
    {"tau_matrix", [](Call& f) { f.t = a; }, INVALID, -5},
    {"work_tau", [](Call& f) { f.w = coefficients; }, INVALID, -6},
    {"overstated_work", [](Call& f) { f.lwork = 5; }, INVALID, -6},
    {"short_work", [](Call& f) { f.lwork = 1; }, INVALID, -7},
    {"short_matrix", [](Call& f) { f.ld = 9; }, INVALID, -3},
    {"launch_error", [](Call&) { launchError = 1; }, FAILED, 99, 1},
    {"empty", [](Call& f) { f.SetOrder(0); }, OK, 0},
    {"sync",
     [](Call& f)
     {
         f.SetOrder(0);
         syncError = 1;
     },
     FAILED},
    {"copy",
     [](Call& f)
     {
         f.SetOrder(0);
         failCopyTo = &info;
     },
     FAILED},
    {"negative_work",
     [](Call& f)
     {
         f.SetOrder(0);
         f.lwork = -1;
     },
     INVALID, -7},
    {"singleton", [](Call& f) { f.SetOrder(1); }, OK, 0, 1},
};

void Guard(const std::string& name)
{
    for (const auto& test : GUARD_CASES)
    {
        if (name == test.name)
        {
            Call f;
            matrix[0] = 27;
            tau[0] = 27;
            work[0] = 27;
            test.prepare(f);
            f.Expect(test.status, test.expectedInfo, test.expectedLaunches);
            if (test.expectedLaunches == 0)
            {
                Require(matrix[0] == 27 && tau[0] == 27 && work[0] == 27, "rejected call wrote a device buffer");
            }
            return;
        }
    }
    throw std::runtime_error("unknown guard scenario");
}

void CheckPanelPlan(const std::string& name)
{
    using Cungtr::PanelWidth;
    using Cungtr::UpdateBlocks;
    using Cungtr::UsePanels;
    if (name == "panel_threshold")
    {
        Require(!UsePanels(63) && !UsePanels(64) && UsePanels(65), "wrong parallel dispatch threshold");
    }
    else if (name == "panel_empty")
    {
        Require(PanelWidth(-1) == 0 && PanelWidth(0) == 0, "empty panel has work");
        Require(UpdateBlocks(-1, 72) == 0 && UpdateBlocks(0, 72) == 0, "launched an empty column update");
    }
    else if (name == "panel_tail")
    {
        Require(PanelWidth(15) == 15 && PanelWidth(16) == 16 && PanelWidth(17) == 16, "wrong panel width");
        Require(PanelWidth(17 - PanelWidth(17)) == 1, "lost the final reflector");
    }
    else if (name == "panel_columns")
    {
        Require(UpdateBlocks(1, 72) == 1 && UpdateBlocks(4, 72) == 1, "wrong first block size");
        Require(UpdateBlocks(5, 72) == 2 && UpdateBlocks(17, 72) == 5, "missed a partial column block");
    }
    else if (name == "panel_rounds")
    {
        Require(UpdateBlocks(284, 72) == 71 && UpdateBlocks(288, 72) == 72, "wrong full grid size");
        Require(UpdateBlocks(289, 72) == 72 && UpdateBlocks(577, 72) == 72, "exceeded the available cores");
    }
    else if (name == "panel_core_limit")
    {
        Require(UpdateBlocks(17, 1) == 1 && UpdateBlocks(17, 3) == 3, "ignored the device core limit");
        Require(UpdateBlocks(1, 0) == 1 && UpdateBlocks(129, 0) == 32, "wrong fallback core count");
    }
    else
    {
        Require(name == "panel_large_order", "unknown panel scenario");
        Require(UsePanels(INT_MAX) && PanelWidth(INT_MAX) == 16, "wrong large-order panel selection");
        constexpr uint32_t expected = static_cast<uint32_t>(INT_MAX) / 4 + 1;
        Require(UpdateBlocks(INT_MAX, UINT32_MAX) == expected, "column count overflowed");
    }
}

void RunCase(const std::string& name)
{
    if (name.rfind("panel_", 0) == 0)
    {
        CheckPanelPlan(name);
    }
    else if (name.rfind("query_", 0) == 0)
    {
        Query(name);
    }
    else if (name == "zero_tau")
    {
        ZeroTau();
    }
    else if (name == "invalid_enum")
    {
        Require(InvalidEnum(&handle, &Mock::info), "wrong invalid enum result");
    }
    else if (name == "upper" || name == "lower")
    {
        Scalar(name == "upper");
    }
    else
    {
        Guard(name);
    }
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
