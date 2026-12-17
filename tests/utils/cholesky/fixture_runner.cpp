/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fixture_runner.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../test_utils.h"
#include "cann_ops_solver.h"

namespace CholeskyTest
{
namespace
{
constexpr size_t IO_CHUNK_BYTES = 8 * 1024 * 1024;
constexpr int INFO_SENTINEL = -999;
constexpr int DETERMINISM_RUNS = 2;

void Check(int status, const char* action)
{
    if (status != 0)
    {
        throw std::runtime_error(std::string(action) + ": status=" + std::to_string(status));
    }
}

class Session
{
   public:
    explicit Session(int device) : device_(device)
    {
        try
        {
            Check(aclInit(nullptr), "aclInit");
            initialized_ = true;
            Check(aclrtSetDevice(device_), "aclrtSetDevice");
            deviceSet_ = true;
            Check(aclrtCreateStream(&stream), "aclrtCreateStream");
            Check(aclsolverCreate(&handle), "aclsolverCreate");
            Check(aclsolverSetStream(handle, stream), "aclsolverSetStream");
        }
        catch (...)
        {
            Cleanup();
            throw;
        }
    }
    ~Session() { Cleanup(); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    aclrtStream stream = nullptr;
    aclsolverHandle_t handle = nullptr;

   private:
    void Cleanup() noexcept
    {
        if (stream)
        {
            aclrtSynchronizeStream(stream);
        }
        if (handle)
        {
            if (aclsolverDestroy(handle) != ACLSOLVER_STATUS_SUCCESS)
            {
                // Destroy preserves ownership on error; a retry also releases an emptied handle.
                aclsolverDestroy(handle);
            }
        }
        if (stream)
        {
            aclrtDestroyStream(stream);
        }
        if (deviceSet_)
        {
            aclrtResetDevice(device_);
        }
        if (initialized_)
        {
            aclFinalize();
        }
    }
    int device_;
    bool initialized_ = false;
    bool deviceSet_ = false;
};

class DeviceBuffer
{
   public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes)
    {
        if (bytes_)
        {
            Check(aclrtMalloc(&pointer_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        }
    }
    ~DeviceBuffer()
    {
        if (pointer_)
        {
            aclrtFree(pointer_);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    template <typename T>
    T* As() const
    {
        return static_cast<T*>(pointer_);
    }
    void Upload(const void* data) const
    {
        if (bytes_)
        {
            Check(aclrtMemcpy(pointer_, bytes_, data, bytes_, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
        }
    }
    void Reset(const void* deviceSource) const
    {
        if (bytes_)
        {
            Check(aclrtMemcpy(pointer_, bytes_, deviceSource, bytes_, ACL_MEMCPY_DEVICE_TO_DEVICE), "device reset");
        }
    }
    void Download(void* data) const
    {
        if (bytes_)
        {
            Check(aclrtMemcpy(data, bytes_, pointer_, bytes_, ACL_MEMCPY_DEVICE_TO_HOST), "download");
        }
    }
    size_t Bytes() const { return bytes_; }
    void CopyTo(void* destination) const
    {
        if (bytes_)
        {
            Check(aclrtMemcpy(destination, bytes_, pointer_, bytes_, ACL_MEMCPY_DEVICE_TO_DEVICE), "snapshot");
        }
    }
    void DownloadRange(void* destination, size_t offset, size_t count) const
    {
        Check(aclrtMemcpy(destination, count, As<char>() + offset, count, ACL_MEMCPY_DEVICE_TO_HOST), "chunk readback");
    }
    void Load(const std::string& path) const
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            throw std::runtime_error("missing input: " + path);
        }
        std::vector<char> chunk(std::min<size_t>(bytes_, IO_CHUNK_BYTES));
        for (size_t offset = 0; offset < bytes_; offset += chunk.size())
        {
            size_t count = std::min(chunk.size(), bytes_ - offset);
            if (!file.read(chunk.data(), count))
            {
                throw std::runtime_error("short input: " + path);
            }
            Check(aclrtMemcpy(As<char>() + offset, count, chunk.data(), count, ACL_MEMCPY_HOST_TO_DEVICE),
                  "chunk upload");
        }
        if (file.peek() != std::ifstream::traits_type::eof())
        {
            throw std::runtime_error("excess input: " + path);
        }
    }

   private:
    size_t bytes_;
    void* pointer_ = nullptr;
};

class MatrixBatch
{
   public:
    MatrixBatch(int count, size_t elements) : elements_(elements)
    {
        for (int j = 0; j < count; ++j)
        {
            buffers_.push_back(std::make_unique<DeviceBuffer>(elements_ * sizeof(aclsolverFloatComplex)));
            pointers.push_back(elements_ ? buffers_[j]->As<aclsolverFloatComplex>() : nullptr);
        }
    }
    void Reset(const DeviceBuffer& input) const
    {
        for (size_t j = 0; j < buffers_.size(); ++j)
        {
            buffers_[j]->Reset(elements_ ? input.As<aclsolverFloatComplex>() + j * elements_ : nullptr);
        }
    }
    void Snapshot(const DeviceBuffer& snapshot) const
    {
        size_t offset = 0;
        for (const auto& buffer : buffers_)
        {
            buffer->CopyTo(buffer->Bytes() ? snapshot.As<char>() + offset : nullptr);
            offset += buffer->Bytes();
        }
    }
    void SaveAndCompare(const std::string& path, const DeviceBuffer& first) const
    {
        std::ofstream file(path, std::ios::binary);
        if (!file)
        {
            throw std::runtime_error("cannot write output: " + path);
        }
        size_t base = 0;
        std::vector<char> actual(IO_CHUNK_BYTES), reference(actual.size());
        for (const auto& buffer : buffers_)
        {
            for (size_t offset = 0; offset < buffer->Bytes(); offset += actual.size())
            {
                size_t count = std::min(actual.size(), buffer->Bytes() - offset);
                buffer->DownloadRange(actual.data(), offset, count);
                first.DownloadRange(reference.data(), base + offset, count);
                if (std::memcmp(actual.data(), reference.data(), count))
                {
                    throw std::runtime_error("bitwise determinism failed: " + path);
                }
                if (!file.write(actual.data(), count))
                {
                    throw std::runtime_error("output write failed: " + path);
                }
            }
            base += buffer->Bytes();
        }
    }
    std::vector<aclsolverFloatComplex*> pointers;

   private:
    size_t elements_;
    std::vector<std::unique_ptr<DeviceBuffer>> buffers_;
};

template <typename T>
void Write(const std::string& path, const std::vector<T>& data)
{
    std::ofstream file(path, std::ios::binary);
    if (!file || !file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T)))
    {
        throw std::runtime_error("cannot write output: " + path);
    }
}

struct Fixture
{
    int index, n, nrhs, batch, upper, lda, ldb;
    int expectedStatus = ACLSOLVER_STATUS_SUCCESS;
    std::vector<int> expectedInfo;
};

int InvokeFixture(Session& session, Operation operation, const Fixture& f, aclsolverFillMode_t uplo,
                  const std::vector<aclsolverFloatComplex*>& pointersA,
                  const std::vector<aclsolverFloatComplex*>& pointersB, DeviceBuffer& arrayA, DeviceBuffer& arrayB,
                  DeviceBuffer& workspace, DeviceBuffer& deviceInfo, int lwork)
{
    int status = 0;
    switch (operation)
    {
        case Operation::Potrf:
            status = aclsolverCpotrf(session.handle, uplo, f.n, pointersA[0], f.lda,
                                     workspace.As<aclsolverFloatComplex>(), lwork, deviceInfo.As<int>());
            break;
        case Operation::Potri:
            status = aclsolverCpotri(session.handle, uplo, f.n, pointersA[0], f.lda,
                                     workspace.As<aclsolverFloatComplex>(), lwork, deviceInfo.As<int>());
            break;
        case Operation::Potrs:
            status = aclsolverCpotrs(session.handle, uplo, f.n, f.nrhs, pointersA[0], f.lda, pointersB[0], f.ldb,
                                     deviceInfo.As<int>());
            break;
        case Operation::PotrfBatched:
            status = aclsolverCpotrfBatched(session.handle, uplo, f.n, arrayA.As<aclsolverFloatComplex*>(), f.lda,
                                            deviceInfo.As<int>(), f.batch);
            break;
        case Operation::PotrsBatched:
            status =
                aclsolverCpotrsBatched(session.handle, uplo, f.n, f.nrhs, arrayA.As<aclsolverFloatComplex*>(), f.lda,
                                       arrayB.As<aclsolverFloatComplex*>(), f.ldb, deviceInfo.As<int>(), f.batch);
            break;
    }
    return status;
}

void RepeatFixture(Session& session, Operation operation, const Fixture& f, aclsolverFillMode_t uplo,
                   const std::string& stem, MatrixBatch& matricesA, MatrixBatch& matricesB, DeviceBuffer& resetA,
                   DeviceBuffer& resetB, DeviceBuffer& arrayA, DeviceBuffer& arrayB, DeviceBuffer& workspace,
                   DeviceBuffer& deviceInfo, int lwork, DeviceBuffer& firstA, DeviceBuffer& firstB,
                   std::vector<int>& info, std::vector<int>& firstInfo, int repeat)
{
    const auto& pointersA = matricesA.pointers;
    const auto& pointersB = matricesB.pointers;

    matricesA.Reset(resetA);
    matricesB.Reset(resetB);
    std::fill(info.begin(), info.end(), INFO_SENTINEL);
    deviceInfo.Upload(info.data());
    int status =
        InvokeFixture(session, operation, f, uplo, pointersA, pointersB, arrayA, arrayB, workspace, deviceInfo, lwork);
    Check(aclrtSynchronizeStream(session.stream), "synchronize");
    if (status != f.expectedStatus)
    {
        throw std::runtime_error("unexpected Cholesky status: " + stem + ": actual=" + std::to_string(status) +
                                 ", expected=" + std::to_string(f.expectedStatus));
    }
    deviceInfo.Download(info.data());
    // PotrfBatched 按 count 全量写 infoArray；其余接口只写首槽（Finish 的单槽 InfoKernel），
    // 其余槽必须保持哨兵——顺带验证 PotrsBatched 不会越界写入按 batchSize 分配的缓冲。
    const bool infoMismatch =
        operation == Operation::PotrfBatched
            ? info != f.expectedInfo
            : info[0] != f.expectedInfo[0] ||
                  std::any_of(info.begin() + 1, info.end(), [](int value) { return value != INFO_SENTINEL; });
    if (infoMismatch)
    {
        throw std::runtime_error("unexpected info: " + stem);
    }
    if (repeat == 0)
    {
        matricesA.Snapshot(firstA);
        matricesB.Snapshot(firstB);
        firstInfo = info;
    }
    else if (firstInfo != info)
    {
        throw std::runtime_error("bitwise determinism failed: " + stem);
    }
}

size_t StoredElements(const Fixture& f, bool rhs)
{
    const bool invalid = f.expectedStatus != ACLSOLVER_STATUS_SUCCESS;
    const int order = invalid ? std::max(1, f.n) : f.n;
    const int leading = rhs ? f.ldb : f.lda;
    const int columns = rhs ? f.nrhs : order;
    const int storageLeading = invalid ? std::max(order, leading) : leading;
    const int storageColumns = invalid ? std::max(1, columns) : columns;
    return static_cast<size_t>(storageLeading) * storageColumns;
}

std::vector<int> ReadExpectedInfo(const std::string& root, const std::string& stem, size_t count)
{
    std::vector<int> values(count);
    std::ifstream expected(root + "/input/" + stem + "-info.bin", std::ios::binary);
    if (!expected || !expected.read(reinterpret_cast<char*>(values.data()), count * sizeof(int)) ||
        expected.peek() != std::ifstream::traits_type::eof())
    {
        throw std::runtime_error("invalid expected info: " + stem);
    }
    return values;
}

size_t InfoSlots(Operation operation, int storageBatch)
{
    // PotrfBatched 与 PotrsBatched 的入口均按 batchSize 校验 info 的设备容量（issue #670），
    // 两者都按 storageBatch 分配。期望值与落盘按写入语义区分：PotrfBatched 按 batch 全量
    // 逐槽写；PotrsBatched 的 Finish 单槽写要求至少 max(batch, 1) 个槽位（cholesky_span.h
    // 口径）——合法零批量用例 storageBatch == 0 时也须保留 1 槽，否则空 info 向量与零字节
    // 设备缓冲会在 RepeatFixture 与落盘路径越界（issue #1342，接续未合入的 !1226）；
    // 非批量接口只写首槽。
    if (operation == Operation::PotrfBatched)
    {
        return static_cast<size_t>(storageBatch);
    }
    if (operation == Operation::PotrsBatched)
    {
        return static_cast<size_t>(std::max(1, storageBatch));
    }
    return 1;
}

// 缓冲大小查询（issue #1398 CodeCheck 超大函数整改）：potrf/potri 共用同一查询分支。
int BufferSizeFor(Session& session, Operation operation, const Fixture& f, aclsolverFillMode_t uplo,
                  const std::vector<aclsolverFloatComplex*>& pointersA)
{
    int lwork = 0;
    if (operation == Operation::Potrf)
    {
        Check(aclsolverCpotrf_bufferSize(session.handle, uplo, f.n, pointersA[0], f.lda, &lwork), "potrf bufferSize");
    }
    else if (operation == Operation::Potri)
    {
        Check(aclsolverCpotri_bufferSize(session.handle, uplo, f.n, pointersA[0], f.lda, &lwork), "potri bufferSize");
    }
    return lwork;
}

void RunCase(Session& session, Operation operation, const std::string& root, Fixture& f)
{
    const bool batched = operation == Operation::PotrfBatched || operation == Operation::PotrsBatched;
    const bool solve = operation == Operation::Potrs || operation == Operation::PotrsBatched;
    const auto uplo = f.upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    const std::string stem = std::to_string(f.index);
    const bool invalid = f.expectedStatus != ACLSOLVER_STATUS_SUCCESS;
    const int storageBatch = invalid ? std::max(1, f.batch) : f.batch;
    const size_t aElements = StoredElements(f, false);
    const size_t bElements = solve ? StoredElements(f, true) : 0;
    MatrixBatch matricesA(storageBatch, aElements), matricesB(storageBatch, bElements);
    const auto& pointersA = matricesA.pointers;
    const auto& pointersB = matricesB.pointers;
    DeviceBuffer resetA(aElements * storageBatch * sizeof(aclsolverFloatComplex)),
        resetB(bElements * storageBatch * sizeof(aclsolverFloatComplex));
    resetA.Load(root + "/input/" + stem + "-A.bin");
    resetB.Load(root + "/input/" + stem + "-B.bin");
    DeviceBuffer arrayA(batched ? storageBatch * sizeof(aclsolverFloatComplex*) : 0);
    DeviceBuffer arrayB(batched && solve ? storageBatch * sizeof(aclsolverFloatComplex*) : 0);
    arrayA.Upload(pointersA.data());
    arrayB.Upload(pointersB.data());
    // 期望值仍按写入语义读取：PotrfBatched 逐槽、其余只写首槽（槽位语义见 InfoSlots）。
    std::vector<int> info(InfoSlots(operation, storageBatch), INFO_SENTINEL);
    f.expectedInfo = ReadExpectedInfo(root, stem, operation == Operation::PotrfBatched ? info.size() : 1);
    DeviceBuffer deviceInfo(info.size() * sizeof(int));
    const int lwork = invalid ? 0 : BufferSizeFor(session, operation, f, uplo, pointersA);
    DeviceBuffer workspace(static_cast<size_t>(lwork) * sizeof(aclsolverFloatComplex));
    DeviceBuffer firstA(resetA.Bytes()), firstB(resetB.Bytes());
    std::vector<int> firstInfo;
    for (int repeat = 0; repeat < DETERMINISM_RUNS; ++repeat)
    {
        RepeatFixture(session, operation, f, uplo, stem, matricesA, matricesB, resetA, resetB, arrayA, arrayB,
                      workspace, deviceInfo, lwork, firstA, firstB, info, firstInfo, repeat);
    }
    matricesA.SaveAndCompare(root + "/output/" + stem + "-A.bin", firstA);
    matricesB.SaveAndCompare(root + "/output/" + stem + "-B.bin", firstB);
    // 落盘口径不变：只有 PotrfBatched 的输出 info 含逐矩阵槽位，其余接口（含按
    // storageBatch 分配 Device 缓冲的 PotrsBatched）仍只写首槽——fixtures.py 的
    // read_case/verify_invalid_case 按该尺寸校验。
    const std::ptrdiff_t reportedSlots =
        operation == Operation::PotrfBatched ? static_cast<std::ptrdiff_t>(info.size()) : 1;
    const std::vector<int> reportedInfo(info.begin(), info.begin() + reportedSlots);
    Write(root + "/output/" + stem + "-info.bin", reportedInfo);
    std::cout << "case " << f.index << ": NPU calls and bitwise determinism PASS" << std::endl;
}

const char* OperationName(Operation operation)
{
    switch (operation)
    {
        case Operation::Potrf:
            return "potrf";
        case Operation::Potri:
            return "potri";
        case Operation::Potrs:
            return "potrs";
        case Operation::PotrfBatched:
            return "potrf_batched";
        case Operation::PotrsBatched:
            return "potrs_batched";
    }
    return "unknown";
}

std::string PerfLabel(Operation operation, const Fixture& f)
{
    return std::string("op=") + OperationName(operation) + " case=" + std::to_string(f.index) +
           " n=" + std::to_string(f.n) + " rhs=" + std::to_string(f.nrhs) + " batch=" + std::to_string(f.batch);
}

// 性能模式（issue #1398）：仅对成功用例计时；每轮重建 A/B 与 info 哨兵，
// 调用后同步流，输出 [PERF] op=... case=... min/avg 墙钟耗时。
void RunPerfCase(Session& session, Operation operation, const std::string& root, const Fixture& f)
{
    if (f.expectedStatus != ACLSOLVER_STATUS_SUCCESS)
    {
        return;
    }
    const bool batched = operation == Operation::PotrfBatched || operation == Operation::PotrsBatched;
    const bool solve = operation == Operation::Potrs || operation == Operation::PotrsBatched;
    const auto uplo = f.upper ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    const std::string stem = std::to_string(f.index);
    const size_t aElements = StoredElements(f, false);
    const size_t bElements = solve ? StoredElements(f, true) : static_cast<size_t>(0);
    MatrixBatch matricesA(f.batch, aElements);
    MatrixBatch matricesB(f.batch, bElements);
    DeviceBuffer resetA(aElements * static_cast<size_t>(f.batch) * sizeof(aclsolverFloatComplex));
    DeviceBuffer resetB(bElements * static_cast<size_t>(f.batch) * sizeof(aclsolverFloatComplex));
    resetA.Load(root + "/input/" + stem + "-A.bin");
    if (bElements > 0)
    {
        resetB.Load(root + "/input/" + stem + "-B.bin");
    }
    DeviceBuffer arrayA(batched ? static_cast<size_t>(f.batch) * sizeof(aclsolverFloatComplex*)
                                : static_cast<size_t>(0));
    DeviceBuffer arrayB(batched && solve ? static_cast<size_t>(f.batch) * sizeof(aclsolverFloatComplex*)
                                         : static_cast<size_t>(0));
    arrayA.Upload(matricesA.pointers.data());
    if (batched && solve)
    {
        arrayB.Upload(matricesB.pointers.data());
    }
    std::vector<int> info(batched ? static_cast<size_t>(f.batch) : static_cast<size_t>(1), INFO_SENTINEL);
    DeviceBuffer deviceInfo(info.size() * sizeof(int));
    const int lwork = BufferSizeFor(session, operation, f, uplo, matricesA.pointers);
    DeviceBuffer workspace(static_cast<size_t>(lwork) * sizeof(aclsolverFloatComplex));

    SolverPerf::Measure(PerfLabel(operation, f),
                        [&]()
                        {
                            matricesA.Reset(resetA);
                            matricesB.Reset(resetB);
                            std::fill(info.begin(), info.end(), INFO_SENTINEL);
                            deviceInfo.Upload(info.data());
                            const int status =
                                InvokeFixture(session, operation, f, uplo, matricesA.pointers, matricesB.pointers,
                                              arrayA, arrayB, workspace, deviceInfo, lwork);
                            Check(aclrtSynchronizeStream(session.stream), "synchronize");
                            Check(status == ACLSOLVER_STATUS_SUCCESS ? 0 : 1, "perf invoke");
                        });
}

Fixture ParseFixture(const std::string& line)
{
    Fixture fixture{};
    std::istringstream fields(line);
    if (!(fields >> fixture.index >> fixture.n >> fixture.nrhs >> fixture.batch >> fixture.upper >> fixture.lda >>
          fixture.ldb))
    {
        throw std::runtime_error("invalid fixture manifest row");
    }
    fields >> std::ws;
    if (!fields.eof())
    {
        if (!(fields >> fixture.expectedStatus))
        {
            throw std::runtime_error("invalid expected fixture status");
        }
        fields >> std::ws;
        if (!fields.eof())
        {
            throw std::runtime_error("unexpected fixture manifest column");
        }
    }
    return fixture;
}

// CLI 设备号解析（issue #1398 CodeCheck 超大函数整改）：跳过可选 "perf" 前缀后的
// 位置参数，最多一个设备号；非整数抛异常，缺省 0。
int ParseRunDevice(bool perf, int argc, char** argv)
{
    const int deviceArg = perf ? 2 : 1;
    if (argc > deviceArg + 1)
    {
        throw std::runtime_error(perf ? "expected: perf [device]" : "expected at most one device ordinal");
    }
    if (argc < deviceArg + 1)
    {
        return 0;
    }
    std::size_t consumed = 0;
    const int device = std::stoi(argv[deviceArg], &consumed);
    if (argv[deviceArg][consumed] != '\0')
    {
        throw std::invalid_argument("device must be an integer");
    }
    return device;
}
}  // namespace

int Run(Operation operation, const char* name, int argc, char** argv)
{
    try
    {
        // 声明式冒烟（st/cases.json）的数据在 tests/<op>/assets/data；尚未迁移的
        // 存量算子（如 cpotrf_950）仍走 tests/<op>/data，按 manifest 是否存在回退。
        std::string root = "./tests/" + std::string(name) + "/assets/data";
        std::ifstream probe(root + "/input/manifest.tsv");
        if (!probe)
        {
            root = "./tests/" + std::string(name) + "/data";
        }
        const bool perf = argc >= 2 && std::string(argv[1]) == "perf";
        const int device = ParseRunDevice(perf, argc, argv);
        std::ifstream manifest(root + "/input/manifest.tsv");
        if (!manifest)
        {
            throw std::runtime_error("missing manifest under tests/" + std::string(name) +
                                     "; declared suites run via tests/common/solver_smoke/runner.py");
        }
        Session session(device);
        std::string line;
        int count = 0;
        while (std::getline(manifest, line))
        {
            Fixture fixture = ParseFixture(line);
            if (perf)
            {
                RunPerfCase(session, operation, root, fixture);
            }
            else
            {
                RunCase(session, operation, root, fixture);
            }
            ++count;
        }
        if (!manifest.eof() || count == 0)
        {
            throw std::runtime_error("invalid or empty manifest");
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << name << ": " << error.what() << '\n';
        return 1;
    }
}
}  // namespace CholeskyTest
