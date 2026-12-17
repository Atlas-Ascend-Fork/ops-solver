/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// A standalone public-header/linking check. All five computations run on NPU.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cann_ops_solver.h"

void Check(int status)
{
    if (status != 0) throw std::runtime_error("C API/runtime status " + std::to_string(status));
}
void Require(bool condition)
{
    if (!condition) throw std::runtime_error("numerical/ABI check failed");
}
int RunNativeBenchmark(const char *configPath);

void ReadInput(const std::string &path, std::vector<float> &values)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    Require(file.good() && file.tellg() == std::streamoff(values.size() * sizeof(float)));
    file.seekg(0);
    Require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))));
}
void WriteOutput(const std::string &path, const std::vector<float> &values)
{
    if (path.empty()) return;
    std::ofstream file(path, std::ios::binary);
    Require(bool(file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float))));
}

template <class T>
class Device
{
   public:
    T *data = nullptr;
    size_t count;
    size_t bytes;
    static size_t ByteSize(size_t elements)
    {
        if (elements > std::numeric_limits<size_t>::max() / sizeof(T))
        {
            throw std::overflow_error("device buffer byte size overflow");
        }
        return elements * sizeof(T);
    }
    explicit Device(size_t size) : count(size), bytes(ByteSize(size))
    {
        if (bytes > 0)
        {
            Check(aclrtMalloc(reinterpret_cast<void **>(&data), bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        }
    }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    ~Device()
    {
        if (data) aclrtFree(data);
    }
    void Put(const std::vector<T> &source)
    {
        Require(source.size() == count);
        if (bytes > 0)
        {
            Check(aclrtMemcpy(data, bytes, source.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        }
    }
    std::vector<T> Get() const
    {
        std::vector<T> result(count);
        if (bytes > 0)
        {
            Check(aclrtMemcpy(result.data(), bytes, data, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        }
        return result;
    }
};

struct StreamGuard
{
    aclrtStream value = nullptr;
    StreamGuard() = default;
    StreamGuard(const StreamGuard &) = delete;
    StreamGuard &operator=(const StreamGuard &) = delete;
    ~StreamGuard()
    {
        if (value) aclrtDestroyStream(value);
    }
    void Destroy()
    {
        aclrtStream s = value;
        value = nullptr;
        if (s) Check(aclrtDestroyStream(s));
    }
};

struct HandleGuard
{
    aclsolverHandle_t value = nullptr;
    HandleGuard() = default;
    HandleGuard(const HandleGuard &) = delete;
    HandleGuard &operator=(const HandleGuard &) = delete;
    ~HandleGuard()
    {
        if (value) aclsolverDestroy(value);
    }
    void Destroy()
    {
        aclsolverHandle_t h = value;
        value = nullptr;
        if (h) Check(aclsolverDestroy(h));
    }
};

struct HostIntGuard
{
    int *data = nullptr;
    HostIntGuard() = default;
    HostIntGuard(const HostIntGuard &) = delete;
    HostIntGuard &operator=(const HostIntGuard &) = delete;
    ~HostIntGuard()
    {
        if (data) aclrtFreeHost(data);
    }
    void Free()
    {
        int *p = data;
        data = nullptr;
        if (p) Check(aclrtFreeHost(p));
    }
};

// 短 info 的「尾部视图」须落在 aclrtMalloc 物理块的最后一个 int 上：剩余 span 恒为 4 字节，
// 小于 count=2 所需的 8 字节。运行时按分配粒度回报地址范围（CANN 9.1.0 实测 12 字节分配
// 回报 32 字节），直接取小分配的逻辑尾部时剩余 span 可达 24 字节，范围守卫会正常放行。
int *PhysicalTailInt(const Device<int> &buffer)
{
    void *base = nullptr;
    size_t bytes = 0;
    Check(aclrtMemGetAddressRange(buffer.data, &base, &bytes));
    Require(base == buffer.data && bytes >= buffer.bytes);
    return reinterpret_cast<int *>(static_cast<char *>(base) + bytes - sizeof(int));
}

// 尾部视图位于逻辑分配之外、物理块之内，哨兵只能经设备拷贝写入/读回
void PokeTailInt(int *tail, int value)
{
    Check(aclrtMemcpy(tail, sizeof(int), &value, sizeof(int), ACL_MEMCPY_HOST_TO_DEVICE));
}
int PeekTailInt(int *tail)
{
    int value = 0;
    Check(aclrtMemcpy(&value, sizeof(int), tail, sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST));
    return value;
}

constexpr int SAMPLE_N = 17, SAMPLE_LD = 20;
constexpr float SAMPLE_PADDING = -12345.125f;
std::vector<double> ReferenceFactor(const std::vector<float> &input)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    std::vector<double> lower(n * n);
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i)
        {
            double value = input[i + j * ld];
            for (int k = 0; k < j; ++k) value -= lower[i + k * n] * lower[j + k * n];
            lower[i + j * n] = i == j ? std::sqrt(value) : value / lower[j + j * n];
        }
    return lower;
}
void VerifyFactor(const Device<float> &matrix, const std::vector<double> &lower, bool upper)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    auto values = matrix.Get();
    for (int j = 0; j < n; ++j)
    {
        for (int i = n; i < ld; ++i) Require(values[i + j * ld] == SAMPLE_PADDING);
        for (int i = 0; i < n; ++i)
            if (upper ? i <= j : i >= j)
            {
                double gold = upper ? lower[j + i * n] : lower[i + j * n];
                Require(std::abs(values[i + j * ld] - gold) < 1e-5);
            }
    }
}
void VerifySolution(const Device<float> &vector)
{
    auto values = vector.Get();
    for (int i = 0; i < SAMPLE_N; ++i) Require(std::abs(values[i] - 1. / (3. + .1 * SAMPLE_N)) < 1e-5);
    for (int i = SAMPLE_N; i < SAMPLE_LD; ++i) Require(values[i] == SAMPLE_PADDING);
}
void VerifyInverse(const std::vector<float> &inverse, bool upper)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    for (int j = 0; j < n; ++j)
    {
        for (int i = n; i < ld; ++i) Require(inverse[i + j * ld] == SAMPLE_PADDING);
        for (int i = 0; i < n; ++i)
            if (upper ? i <= j : i >= j)
            {
                double gold = (i == j ? 1. / 3. : 0.) - .1 / (3. * (3. + .1 * n));
                Require(std::abs(inverse[i + j * ld] - gold) < 1e-5);
            }
    }
}
void RunSmallRhsSolve(aclsolverHandle_t handle, aclrtStream stream, bool upper, int n, int first)
{
    const auto uplo = upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    // The selected block is 2^-80 * [[1, 1/2], [1/2, 5/4]]. Only the intermediate numerator is subnormal.
    std::vector<float> matrix(n * n, 0.f), rhs(n, 0.f), expected(n, 0.f);
    for (int i = 0; i < n; ++i) matrix[i * (n + 1)] = 0x1p-80f;
    const int offset = first * (n + 1);
    matrix[offset + 1] = 0x1p-81f;
    matrix[offset + n] = 0x1p-81f;
    matrix[offset + n + 1] = 0x1.4p-80f;
    rhs[first] = 0x1p-126f;
    expected[first] = 0x1.4p-46f;
    expected[first + 1] = -0x1p-47f;
    Device<float> a(matrix.size()), b(n), otherA(matrix.size()), otherB(n);
    Device<int> info(2);
    auto sync = [&]()
    {
        Check(aclrtSynchronizeStream(stream));
        Require(info.Get()[0] == 0);
    };
    a.Put(matrix);
    int lwork = 0;
    Check(aclsolverSpotrf_bufferSize(handle, uplo, n, a.data, n, &lwork));
    Device<float> work(lwork);
    Check(aclsolverSpotrf(handle, uplo, n, a.data, n, work.data, lwork, info.data));
    sync();
    b.Put(rhs);
    Check(aclsolverSpotrs(handle, uplo, n, 1, a.data, n, b.data, n, info.data));
    sync();
    Require(b.Get() == expected);

    Device<float *> arrayA(2), arrayB(2);
    otherA.Put(a.Get());
    b.Put(rhs);
    rhs[first] = -rhs[first];
    otherB.Put(rhs);
    arrayA.Put({a.data, otherA.data});
    arrayB.Put({b.data, otherB.data});
    Check(aclsolverSpotrsBatched(handle, uplo, n, 1, arrayA.data, n, arrayB.data, n, info.data, 2));
    sync();
    Require(b.Get() == expected);
    expected[first] = -expected[first];
    expected[first + 1] = -expected[first + 1];
    Require(otherB.Get() == expected);
}

void RunSubnormalFactor(aclsolverHandle_t handle, aclrtStream stream, bool upper)
{
    const auto uplo = upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    const int row = upper ? 0 : 1;
    const int col = upper ? 1 : 0;
    for (int n : {1, 8, 9, 65, 129})
    {
        const int ld = n + 3;
        const float diagonal = n == 1 ? std::numeric_limits<float>::denorm_min() : 0x1p-142f;
        const float offDiagonal = -diagonal * 0.25f;
        std::vector<float> input(ld * n, 0.f);
        for (int i = 0; i < n; ++i) input[i * (ld + 1)] = diagonal;
        const int selectedIndex = row + col * ld;
        const int ignoredIndex = col + row * ld;
        if (n > 1)
        {
            input[selectedIndex] = offDiagonal;
            input[ignoredIndex] = SAMPLE_PADDING;
        }

        Device<float> matrix(input.size());
        matrix.Put(input);
        int lwork = 0;
        Check(aclsolverSpotrf_bufferSize(handle, uplo, n, matrix.data, ld, &lwork));
        Device<float> work(lwork);
        Device<int> info(1);
        Check(aclsolverSpotrf(handle, uplo, n, matrix.data, ld, work.data, lwork, info.data));
        Check(aclrtSynchronizeStream(stream));
        Require(info.Get()[0] == 0);

        const auto factor = matrix.Get();
        const double root = std::sqrt(static_cast<double>(diagonal));
        if (!(root > 0.0)) throw std::runtime_error("expected a positive Cholesky reference root");
        const double below = offDiagonal / root;
        const double next = std::sqrt(static_cast<double>(diagonal) - below * below);
        for (int i = 0; i < n; ++i) Require(std::abs(factor[i * (ld + 1)] - (i == 1 ? next : root)) <= root * 2e-6);
        if (n > 1)
        {
            Require(std::abs(factor[selectedIndex] - below) <= root * 2e-6);
            Require(factor[ignoredIndex] == SAMPLE_PADDING);
        }
    }
}

void RunBenchmarkList(const char *path)
{
    std::ifstream list(path);
    Require(list.good());
    std::string config;
    while (std::getline(list, config))
    {
        if (!config.empty() && config.back() == '\r')
        {
            config.pop_back();
        }
        if (config.empty()) continue;
        RunNativeBenchmark(config.c_str());
        std::cout << "native_case_completed " << config << std::endl;
    }
    Require(list.eof());
}

void SampleInput(std::vector<float> &input, std::vector<float> &rhs, bool fileIo)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) input[i + j * ld] = (i == j ? 3.f : 0.f) + .1f;
    std::fill_n(rhs.begin(), n, 1.f);
    if (fileIo)
    {
        ReadInput("tests/cholesky/data/input/a.bin", input);
        ReadInput("tests/cholesky/data/input/b.bin", rhs);
    }
}

void SaveSample(const std::string &prefix, const std::string &name, const Device<float> &device)
{
    if (!prefix.empty()) WriteOutput(prefix + name + ".bin", device.Get());
}

void RunBatched(aclsolverHandle_t handle, aclrtStream stream, bool upper, const std::vector<float> &input,
                const std::vector<float> &rhs, const std::vector<double> &lower, const std::string &prefix)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    auto uplo = upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    Device<float> a(ld * n), other(ld * n), b(ld), otherB(ld);
    Device<int> info(2);
    auto synchronize = [&]() { Check(aclrtSynchronizeStream(stream)); };
    auto verifyFactor = [&](const Device<float> &m) { VerifyFactor(m, lower, upper); };
    a.Put(input);
    other.Put(input);
    b.Put(rhs);
    otherB.Put(rhs);
    Device<float *> arrayA(2), arrayB(2);
    arrayA.Put({a.data, other.data});
    arrayB.Put({b.data, otherB.data});
    Check(aclsolverSpotrfBatched(handle, uplo, n, arrayA.data, ld, info.data, 2));
    synchronize();
    Require(info.Get() == std::vector<int>({0, 0}));
    verifyFactor(a);
    verifyFactor(other);
    SaveSample(prefix, "batch-factor-0", a);
    SaveSample(prefix, "batch-factor-1", other);
    auto otherFactor = other.Get();
    auto factor = a.Get();
    Check(aclsolverSpotrsBatched(handle, uplo, n, 1, arrayA.data, ld, arrayB.data, ld, info.data, 2));
    synchronize();
    Require(info.Get()[0] == 0);
    VerifySolution(b);
    VerifySolution(otherB);
    SaveSample(prefix, "batch-solve-0", b);
    SaveSample(prefix, "batch-solve-1", otherB);
    Require(a.Get() == factor && other.Get() == otherFactor);
}

void Run(aclsolverHandle_t handle, aclrtStream stream, bool upper, bool fileIo)
{
    constexpr int n = 17, ld = 20;
    constexpr float padding = -12345.125f;
    auto uplo = upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    std::vector<float> input(ld * n, padding), rhs(ld, padding);
    SampleInput(input, rhs, fileIo);
    std::string prefix = fileIo ? std::string("tests/cholesky/data/output/") + (upper ? "upper-" : "lower-") : "";
    auto lower = ReferenceFactor(input);
    Device<float> a(ld * n), b(ld);
    Device<int> info(2);
    a.Put(input);
    int factorSize = 0, inverseSize = 0;
    Check(aclsolverSpotrf_bufferSize(handle, uplo, n, a.data, ld, &factorSize));
    Check(aclsolverSpotri_bufferSize(handle, uplo, n, a.data, ld, &inverseSize));
    Device<float> work(std::max(1, std::max(factorSize, inverseSize)));
    auto synchronize = [&]() { Check(aclrtSynchronizeStream(stream)); };
    auto verifyFactor = [&](const Device<float> &m) { VerifyFactor(m, lower, upper); };
    Check(aclsolverSpotrf(handle, uplo, n, a.data, ld, work.data, factorSize, info.data));
    synchronize();
    Require(info.Get()[0] == 0);
    verifyFactor(a);
    SaveSample(prefix, "factor", a);
    auto factor = a.Get();
    b.Put(rhs);
    Check(aclsolverSpotrs(handle, uplo, n, 1, a.data, ld, b.data, ld, info.data));
    synchronize();
    Require(info.Get()[0] == 0);
    VerifySolution(b);
    Require(a.Get() == factor);
    SaveSample(prefix, "solve", b);
    Check(aclsolverSpotri(handle, uplo, n, a.data, ld, work.data, inverseSize, info.data));
    synchronize();
    Require(info.Get()[0] == 0);
    auto inverse = a.Get();
    SaveSample(prefix, "inverse", a);
    VerifyInverse(inverse, upper);
    RunBatched(handle, stream, upper, input, rhs, lower, prefix);
}

constexpr int MIXED_N = 129, MIXED_LD = MIXED_N + 3, MIXED_NRHS = 3;

void VerifyMixedScratch(const Device<float> &rhs, const Device<aclsolverFloatComplex> &complexRhs,
                        const Device<int> &info)
{
    constexpr int n = MIXED_N, ld = MIXED_LD, nrhs = MIXED_NRHS;
    Require(info.Get() == std::vector<int>({0, 0}));
    auto actual = rhs.Get();
    auto complexActual = complexRhs.Get();
    for (int j = 0; j < nrhs; ++j)
        for (int i = 0; i < ld; ++i)
        {
            int index = i + j * ld;
            Require(std::abs(actual[index] - (i < n ? 1 : SAMPLE_PADDING)) < 1e-5);
            Require(std::abs(complexActual[index].real - (i < n ? 1 : SAMPLE_PADDING)) < 1e-5);
            Require(std::abs(complexActual[index].imag - (i < n ? .5f : SAMPLE_PADDING)) < 1e-5);
        }
}

void RunLargeComplexRhs(aclsolverHandle_t handle, aclrtStream stream, aclsolverFillMode_t uplo)
{
    // L = [[1, 0], [1, 2]]. Subtracting the first pivot from the second RHS entry
    // overflows before division by two, but both solution entries are finite.
    constexpr float v = 0x1p127f;
    Device<aclsolverFloatComplex> factor(4), rhs(4);
    Device<int> info(1);
    std::vector<aclsolverFloatComplex> a{{1, 0}, {0, 0}, {0, 0}, {2, 0}};
    a[uplo == ACLSOLVER_FILL_MODE_LOWER ? 1 : 2] = {1, 0};
    factor.Put(a);
    rhs.Put({{v, -v}, {-v, v}, {1, 0}, {1, 0}});
    info.Put({-1});
    Check(aclsolverCpotrs(handle, uplo, 2, 2, factor.data, 2, rhs.data, 2, info.data));
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get()[0] == 0);
    auto x = rhs.Get();
    Require(x[0].real == 1.5f * v && x[0].imag == -1.5f * v);
    Require(x[1].real == -0.5f * v && x[1].imag == 0.5f * v);
    Require(x[2].real == 1 && x[2].imag == 0 && x[3].real == 0 && x[3].imag == 0);
}

void RunMultiRowComplexRhs(aclsolverHandle_t handle, aclrtStream stream, aclsolverFillMode_t uplo)
{
    // Put the second nontrivial row in the next register and exercise both solve dispatches.
    using Complex = aclsolverFloatComplex;
    constexpr int n = 33, batch = 16, last = n - 1;
    constexpr float v = 0x1p127f;
    Device<Complex> factor(n * n * batch), rhs(n * batch);
    Device<Complex *> matrices(batch), columns(batch);
    Device<int> info(batch);
    std::vector<Complex> a(factor.count, {0, 0}), b(rhs.count, {0, 0});
    std::vector<Complex *> pa(batch), pb(batch);
    for (int m = 0; m < batch; ++m)
    {
        int offset = m * n * n;
        pa[m] = factor.data + offset;
        pb[m] = rhs.data + m * n;
        for (int j = 0; j < n; ++j) a[offset + j * (n + 1)] = {1, 0};
        a[offset + (uplo == ACLSOLVER_FILL_MODE_LOWER ? last : last * n)] = {1, 0};
        a[offset + n * n - 1] = {2, 0};
        b[m * n] = {v, -v};
        b[m * n + last] = {-v, v};
    }
    factor.Put(a);
    matrices.Put(pa);
    columns.Put(pb);
    for (bool batched : {false, true})
    {
        rhs.Put(b);
        info.Put(std::vector<int>(batch, -1));
        if (batched)
            Check(aclsolverCpotrsBatched(handle, uplo, n, 1, matrices.data, n, columns.data, n, info.data, batch));
        else
            Check(aclsolverCpotrs(handle, uplo, n, 1, factor.data, n, rhs.data, n, info.data));
        Check(aclrtSynchronizeStream(stream));
        Require(info.Get()[0] == 0);
        auto x = rhs.Get();
        for (int m = 0; m < (batched ? batch : 1); ++m)
        {
            Require(x[m * n].real == 1.5f * v && x[m * n].imag == -1.5f * v);
            Require(x[m * n + last].real == -0.5f * v && x[m * n + last].imag == 0.5f * v);
        }
    }
}

void RunMixedScratch(bool complexFirst, bool separateStreams, bool upper)
{
    constexpr int n = MIXED_N, ld = MIXED_LD, nrhs = MIXED_NRHS;
    auto uplo = upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    std::vector<float> factor(ld * n, 0), rhs(ld * nrhs, SAMPLE_PADDING);
    std::vector<aclsolverFloatComplex> complexFactor(ld * n, {0, 0});
    std::vector<aclsolverFloatComplex> complexRhs(ld * nrhs, {SAMPLE_PADDING, SAMPLE_PADDING});
    for (int i = 0; i < n; ++i)
    {
        factor[i + i * ld] = 2;
        complexFactor[i + i * ld] = {2, 0};
        for (int j = 0; j < nrhs; ++j)
        {
            rhs[i + j * ld] = 4;
            complexRhs[i + j * ld] = {4, 2};
        }
    }
    Device<float> a(factor.size()), b(rhs.size());
    Device<aclsolverFloatComplex> ca(complexFactor.size()), cb(complexRhs.size());
    Device<int> info(2);
    a.Put(factor);
    b.Put(rhs);
    ca.Put(complexFactor);
    cb.Put(complexRhs);
    info.Put({-777, -777});
    StreamGuard first, second;
    HandleGuard mixed;
    Check(aclrtCreateStream(&first.value));
    Check(aclrtCreateStream(&second.value));
    Check(aclsolverCreate(&mixed.value));
    auto invoke = [&](bool isComplex)
    {
        if (isComplex)
            Check(aclsolverCpotrs(mixed.value, uplo, n, nrhs, ca.data, ld, cb.data, ld, info.data + 1));
        else
            Check(aclsolverSpotrs(mixed.value, uplo, n, nrhs, a.data, ld, b.data, ld, info.data));
    };
    Check(aclsolverSetStream(mixed.value, first.value));
    invoke(complexFirst);
    Check(aclsolverSetStream(mixed.value, separateStreams ? second.value : first.value));
    invoke(!complexFirst);
    // Destroy must wait for both families without a preceding caller synchronization.
    mixed.Destroy();
    VerifyMixedScratch(b, cb, info);
    first.Destroy();
    second.Destroy();
}

// issue #493：非法参数错误路径同样经 Error()/BatchedErrorCount 按 count 全量回写
// info[0..count)，info 实际分配小于 count*sizeof(int) 时构成设备越界写。范围校验前置
// 后的行为契约：
//   - 短 info + 非法参数 -> INVALID_VALUE，且 info 内容原样不动（哨兵值证明未回写）；
//   - info 足量 + 非法参数 -> 仍按既有口径回写 -error（错误路径语义不变）。
void RunBatchedShortInfo(aclsolverHandle_t handle, aclrtStream stream)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    Device<float> a(ld * n), other(ld * n);
    Device<float *> arrayA(2);
    arrayA.Put({a.data, other.data});
    // 短 info + 非法 uplo：校验失败直接返回，info 不被回写。
    // 短容量用"大分配内的尾部视图"构造：aclrtMalloc 按分配粒度返回更大的块，逻辑尾部
    // （pool.data + 2）的剩余 span 随运行时而变（CANN 9.1.0 为 24 字节，守卫会放行），
    // 须取物理块末尾的 int：剩余 span 恒为 4 字节 < count=2 所需 8 字节，判定确定。
    Device<int> pool(3);
    pool.Put({7, 8, 42});
    int *shortInfo = PhysicalTailInt(pool);
    PokeTailInt(shortInfo, 42);
    auto status = aclsolverSpotrfBatched(handle, static_cast<aclsolverFillMode_t>(7), n, arrayA.data, ld, shortInfo, 2);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Check(aclrtSynchronizeStream(stream));
    Require(PeekTailInt(shortInfo) == 42);
    Require(pool.Get() == std::vector<int>({7, 8, 42}));
    // info 足量（2 个 int）+ 非法 uplo：错误路径回写契约保持，逐条写 -1。
    Device<int> info(2);
    info.Put({-777, -777});
    status = aclsolverSpotrfBatched(handle, static_cast<aclsolverFillMode_t>(7), n, arrayA.data, ld, info.data, 2);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get() == std::vector<int>({-1, -1}));
}

// issue #681：aclsolverSpotrsBatched 非法参数错误路径同样经 Error()/BatchedErrorCount 按
// count 全量回写 info[0..count)，与 aclsolverSpotrfBatched 对齐。行为契约：
//   - 短 info + 非法参数 -> INVALID_VALUE，且 info 内容原样不动（哨兵值证明未回写）；
//   - info 足量 + 非法参数 -> info[0..count) 全部回写 -error（此前仅写 info[0]）；
//   - count<=0 维持现状：count=0 错误路径不写（对齐 spotrfBatched 的 batchSize=0 口径），
//     count<0 仅写 info[0]。
void RunBatchedSolveErrorContract(aclsolverHandle_t handle, aclrtStream stream)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    Device<float> a(ld * n), other(ld * n), b(ld), otherB(ld);
    Device<float *> arrayA(2), arrayB(2);
    arrayA.Put({a.data, other.data});
    arrayB.Put({b.data, otherB.data});
    // 短 info + 非法 uplo：范围校验失败直接返回，info 不被回写。
    // 短容量用"大分配内的尾部视图"构造（对齐 RunBatchedShortInfo 既有口径）：取物理块末尾
    // 的 int，剩余 span 恒为 4 字节 < count=2 所需 8 字节，判定确定。
    Device<int> pool(3);
    pool.Put({7, 8, 42});
    int *shortInfo = PhysicalTailInt(pool);
    PokeTailInt(shortInfo, 42);
    auto status = aclsolverSpotrsBatched(handle, static_cast<aclsolverFillMode_t>(7), n, 1, arrayA.data, ld,
                                         arrayB.data, ld, shortInfo, 2);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Check(aclrtSynchronizeStream(stream));
    Require(PeekTailInt(shortInfo) == 42);
    Require(pool.Get() == std::vector<int>({7, 8, 42}));
    // info 足量（2 个 int）+ 非法 uplo：错误路径按 count 全量回写，逐条写 -1。
    Device<int> info(2);
    info.Put({-777, -777});
    status = aclsolverSpotrsBatched(handle, static_cast<aclsolverFillMode_t>(7), n, 1, arrayA.data, ld, arrayB.data, ld,
                                    info.data, 2);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get() == std::vector<int>({-1, -1}));
    // count=0 + 非法参数：错误路径不写 info（BatchedErrorCount(0)=0），残留值原样保留。
    info.Put({-777, -777});
    status = aclsolverSpotrsBatched(handle, static_cast<aclsolverFillMode_t>(7), n, 1, arrayA.data, ld, arrayB.data, ld,
                                    info.data, 0);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get() == std::vector<int>({-777, -777}));
    // count<0：非法参数 9 仅回写 info[0]，info[1] 残留值保留。
    info.Put({-777, -777});
    status = aclsolverSpotrsBatched(handle, ACLSOLVER_FILL_MODE_LOWER, n, 1, arrayA.data, ld, arrayB.data, ld,
                                    info.data, -1);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get() == std::vector<int>({-9, -777}));
}

// issue #690：实数 Cholesky 单矩阵入口（spotrf/spotri/spotrs）在任何 info 回写前校验
// 设备范围（对齐 batched 入口 #493/#681 与复数 cpotrf/#670 口径）。行为契约：
//   - Host 指针 info（空问题路径与非法参数错误路径）-> 校验失败直接返回 INVALID_VALUE，
//     宿主哨兵原样保留（证明未下发设备写）；
//   - 合法 device info + 非法参数 -> 仍按既有口径回写 -error（错误路径语义不变）；
//   - 合法 device info + 空问题 -> info[0] 回写 0（正常行为不变）。
// Host 指针 info 统一用 aclrtMallocHost 固定内存构造：位置查询确定返回非 DEVICE 位置，
// 校验失败路径判定确定（栈指针的属性查询结果因平台而异，不作判定依据）。

// 契约一：Host 指针 info，空问题与非法参数两条校验失败路径均返回 INVALID_VALUE，宿主
// 哨兵原样保留（证明未下发设备写）。
void RequireHostInfoGuard(aclsolverHandle_t handle, aclrtStream stream)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    Device<float> a(ld * n), b(ld);
    a.Put(std::vector<float>(ld * n, SAMPLE_PADDING));
    b.Put(std::vector<float>(ld, SAMPLE_PADDING));
    int factorSize = 0;
    Check(aclsolverSpotrf_bufferSize(handle, ACLSOLVER_FILL_MODE_LOWER, n, a.data, ld, &factorSize));
    Device<float> work(std::max(1, factorSize));
    HostIntGuard hostInfo;
    Check(aclrtMallocHost(reinterpret_cast<void **>(&hostInfo.data), sizeof(int)));
    *hostInfo.data = -777;
    auto status = aclsolverSpotrf(handle, ACLSOLVER_FILL_MODE_LOWER, 0, nullptr, 1, nullptr, 0, hostInfo.data);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Require(*hostInfo.data == -777);
    *hostInfo.data = -777;
    status = aclsolverSpotri(handle, ACLSOLVER_FILL_MODE_LOWER, 0, nullptr, 1, nullptr, 0, hostInfo.data);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Require(*hostInfo.data == -777);
    *hostInfo.data = -777;
    status = aclsolverSpotrs(handle, ACLSOLVER_FILL_MODE_LOWER, 0, 0, nullptr, 1, nullptr, 1, hostInfo.data);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Require(*hostInfo.data == -777);
    Check(aclrtSynchronizeStream(stream));
    // 非法参数错误路径同样先校验，返回 INVALID_VALUE 且宿主哨兵不动。
    *hostInfo.data = -777;
    status = aclsolverSpotrf(handle, static_cast<aclsolverFillMode_t>(7), n, a.data, ld, work.data, factorSize,
                             hostInfo.data);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Require(*hostInfo.data == -777);
    *hostInfo.data = -777;
    status = aclsolverSpotrs(handle, static_cast<aclsolverFillMode_t>(7), n, 1, a.data, ld, b.data, ld, hostInfo.data);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Require(*hostInfo.data == -777);
    Check(aclrtSynchronizeStream(stream));
    hostInfo.Free();
}

// 契约二：合法 device info + 非法参数，错误路径回写契约保持（info[0] = -1）。
void RequireDeviceInfoErrorPath(aclsolverHandle_t handle, aclrtStream stream)
{
    constexpr int n = SAMPLE_N, ld = SAMPLE_LD;
    Device<float> a(ld * n), b(ld);
    a.Put(std::vector<float>(ld * n, SAMPLE_PADDING));
    b.Put(std::vector<float>(ld, SAMPLE_PADDING));
    int factorSize = 0;
    Check(aclsolverSpotrf_bufferSize(handle, ACLSOLVER_FILL_MODE_LOWER, n, a.data, ld, &factorSize));
    Device<float> work(std::max(1, factorSize));
    Device<int> info(2);
    info.Put({-777, -777});
    auto status =
        aclsolverSpotrf(handle, static_cast<aclsolverFillMode_t>(7), n, a.data, ld, work.data, factorSize, info.data);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get()[0] == -1);
    status = aclsolverSpotrs(handle, static_cast<aclsolverFillMode_t>(7), n, 1, a.data, ld, b.data, ld, info.data);
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE);
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get()[0] == -1);
}

// 契约三：合法 device info + 空问题，正常行为不变（info[0] 回写 0）。
void RequireDeviceInfoEmptyProblem(aclsolverHandle_t handle, aclrtStream stream)
{
    Device<int> info(2);
    info.Put({-777, -777});
    auto status = aclsolverSpotrf(handle, ACLSOLVER_FILL_MODE_LOWER, 0, nullptr, 1, nullptr, 0, info.data);
    Require(status == ACLSOLVER_STATUS_SUCCESS);
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get()[0] == 0);
    status = aclsolverSpotrs(handle, ACLSOLVER_FILL_MODE_LOWER, 0, 0, nullptr, 1, nullptr, 1, info.data);
    Require(status == ACLSOLVER_STATUS_SUCCESS);
    Check(aclrtSynchronizeStream(stream));
    Require(info.Get()[0] == 0);
}

// 汇总入口：依次覆盖 issue #690 的三条行为契约（保持原单函数内的执行顺序）。
void RunSingleInfoSpan(aclsolverHandle_t handle, aclrtStream stream)
{
    RequireHostInfoGuard(handle, stream);
    RequireDeviceInfoErrorPath(handle, stream);
    RequireDeviceInfoEmptyProblem(handle, stream);
}

void RunPanelRegressions(aclsolverHandle_t handle, aclrtStream stream)
{
    RunLargeComplexRhs(handle, stream, ACLSOLVER_FILL_MODE_LOWER);
    RunLargeComplexRhs(handle, stream, ACLSOLVER_FILL_MODE_UPPER);
    RunMultiRowComplexRhs(handle, stream, ACLSOLVER_FILL_MODE_LOWER);
    RunMultiRowComplexRhs(handle, stream, ACLSOLVER_FILL_MODE_UPPER);
    for (bool upper : {false, true})
    {
        RunSubnormalFactor(handle, stream, upper);
        for (int n : {2, 9, 129}) RunSmallRhsSolve(handle, stream, upper, n, 0);
        RunSmallRhsSolve(handle, stream, upper, 130, 128);
    }
}

int main(int argc, char **argv)
{
    try
    {
        if (argc == 3 && (std::string(argv[1]) == "--benchmark" || std::string(argv[1]) == "--benchmark-list"))
        {
            Check(aclInit(nullptr));
            Check(aclrtSetDevice(0));
            if (std::string(argv[1]) == "--benchmark")
                RunNativeBenchmark(argv[2]);
            else
                RunBenchmarkList(argv[2]);
            Check(aclrtResetDevice(0));
            Check(aclFinalize());
            return 0;
        }
        Require(argc == 1 || (argc == 2 && std::string(argv[1]) == "--smoke"));
        Check(aclInit(nullptr));
        Check(aclrtSetDevice(0));
        aclrtStream stream = nullptr, returned = nullptr;
        aclsolverHandle_t handle = nullptr;
        Check(aclrtCreateStream(&stream));
        Check(aclsolverCreate(&handle));
        Check(aclsolverSetStream(handle, stream));
        Check(aclsolverGetStream(handle, &returned));
        Require(stream == returned);
        Run(handle, stream, false, argc == 1);
        Run(handle, stream, true, argc == 1);
        RunPanelRegressions(handle, stream);
        RunBatchedShortInfo(handle, stream);
        RunBatchedSolveErrorContract(handle, stream);
        RunSingleInfoSpan(handle, stream);
        for (bool complexFirst : {false, true})
            for (bool separateStreams : {false, true})
                for (bool upper : {false, true}) RunMixedScratch(complexFirst, separateStreams, upper);
        Check(aclsolverDestroy(handle));
        Check(aclrtDestroyStream(stream));
        Check(aclrtResetDevice(0));
        Check(aclFinalize());
        std::cout << "{\"test\":\"standalone-C-API/all-five/LOWER-and-UPPER/mixed-scratch-eight\",\"pass\":true}\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
