/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <algorithm>
#include <complex>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_solver.h"
#include "test_utils.h"

namespace ComplexSolverTest
{
inline void Require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

inline void Check(int status, const char* operation)
{
    Require(status == 0, std::string(operation) + ": status=" + std::to_string(status));
}

class DeviceBuffer
{
   public:
    // The policy defaults to normal pages, as before. A test that needs more than the normal-page pool of the
    // device (a few GB on some devices) passes ACL_MEM_MALLOC_HUGE_FIRST.
    explicit DeviceBuffer(size_t bytes, aclrtMemMallocPolicy policy = ACL_MEM_MALLOC_NORMAL_ONLY)
        : bytes_(std::max<size_t>(bytes, 1))
    {
        Check(aclrtMalloc(&pointer_, bytes_, policy), "aclrtMalloc");
    }
    ~DeviceBuffer()
    {
        if (pointer_ != nullptr) aclrtFree(pointer_);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    template <typename T>
    T* As() const
    {
        return static_cast<T*>(pointer_);
    }
    void Upload(const void* source, size_t bytes) const
    {
        Check(aclrtMemcpy(pointer_, bytes_, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
    }
    void Download(void* destination, size_t bytes) const
    {
        Check(aclrtMemcpy(destination, bytes, pointer_, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "download");
    }

   private:
    void* pointer_ = nullptr;
    size_t bytes_;
};

class Session
{
   public:
    explicit Session(int device) : device_(device)
    {
        try
        {
            Check(aclInit(nullptr), "aclInit");
            initialized_ = true;
            Check(aclrtSetDevice(device), "aclrtSetDevice");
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
    void Sync() const { Check(aclrtSynchronizeStream(stream), "stream synchronize"); }
    aclsolverHandle_t handle = nullptr;
    aclrtStream stream = nullptr;

   private:
    void Cleanup() noexcept
    {
        if (handle != nullptr)
        {
            (void)aclsolverDestroy(handle);
            handle = nullptr;
        }
        if (stream != nullptr)
        {
            (void)aclrtDestroyStream(stream);
            stream = nullptr;
        }
        if (deviceSet_)
        {
            (void)aclrtResetDevice(device_);
            deviceSet_ = false;
        }
        if (initialized_)
        {
            (void)aclFinalize();
            initialized_ = false;
        }
    }
    int device_;
    bool initialized_ = false;
    bool deviceSet_ = false;
};

inline std::vector<aclFloatComplex> ReadMatrix(const std::string& path, int m, int n, int batch)
{
    std::vector<aclFloatComplex> rowMajor(static_cast<size_t>(m) * n * batch);
    std::ifstream input(path, std::ios::binary);
    Require(bool(input), "open " + path);
    input.read(reinterpret_cast<char*>(rowMajor.data()), rowMajor.size() * sizeof(aclFloatComplex));
    Require(input.gcount() == static_cast<std::streamsize>(rowMajor.size() * sizeof(aclFloatComplex)), "short input");
    Require(input.peek() == std::char_traits<char>::eof() && !input.bad(), "extra input or read error: " + path);
    std::vector<aclFloatComplex> columnMajor(rowMajor.size());
    for (int b = 0; b < batch; ++b)
        for (int row = 0; row < m; ++row)
            for (int col = 0; col < n; ++col)
                columnMajor[static_cast<size_t>(b) * m * n + col * m + row] =
                    rowMajor[static_cast<size_t>(b) * m * n + row * n + col];
    return columnMajor;
}

inline void WriteMatrix(const std::string& path, const std::vector<aclFloatComplex>& matrix, int m, int n, int batch)
{
    std::vector<aclFloatComplex> rowMajor(matrix.size());
    for (int b = 0; b < batch; ++b)
        for (int row = 0; row < m; ++row)
            for (int col = 0; col < n; ++col)
                rowMajor[static_cast<size_t>(b) * m * n + row * n + col] =
                    matrix[static_cast<size_t>(b) * m * n + col * m + row];
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(rowMajor.data()), rowMajor.size() * sizeof(aclFloatComplex));
    output.close();
    Require(bool(output), "write " + path);
}

inline void Factor(const Session& session, int m, int n, aclFloatComplex* matrix, int lda, int* pivots, int* info)
{
    int elements = -1;
    Check(aclsolverCgetrf_bufferSize(session.handle, m, n, matrix, lda, &elements), "getrf workspace query");
    DeviceBuffer workspace(static_cast<size_t>(elements) * sizeof(aclFloatComplex));
    Check(aclsolverCgetrf(session.handle, m, n, matrix, lda, elements == 0 ? nullptr : workspace.As<aclFloatComplex>(),
                          pivots, info),
          "Cgetrf");
    session.Sync();
    int factorInfo = 0;
    Check(aclrtMemcpy(&factorInfo, sizeof(factorInfo), info, sizeof(factorInfo), ACL_MEMCPY_DEVICE_TO_HOST),
          "download Cgetrf info");
    Require(factorInfo == 0, "nonzero Device info from Cgetrf");
}

inline void CheckInfo(const DeviceBuffer& info, int batch)
{
    std::vector<int> values(batch);
    info.Download(values.data(), values.size() * sizeof(int));
    Require(std::all_of(values.begin(), values.end(), [](int value) { return value == 0; }), "nonzero Device info");
}

// 已迁入声明式冒烟框架（tests/<op>/st/cases.json）的算子把数据读写在
// tests/<op>/assets/data/，其余算子仍用旧的 tests/<op>/data/：目录由调用方给出，
// 避免迁移一个算子顺带改动共用本头的其它测试程序的数据位置。
inline bool UsesDeclaredData(const std::string& op)
{
    return op == "cgetrf" || op == "cgetri" || op == "cgetri_batched" || op == "cmatinv_batched";
}

inline std::string DataDirectory(const std::string& op)
{
    return "./tests/" + op + (UsesDeclaredData(op) ? "/assets/data/" : "/data/");
}

// Only reference APIs used by this test, including in unoptimized subset builds.
template <bool inverse>
inline void RunSingle(const Session& session, int m, int n, const std::string& op)
{
    const std::string directory = DataDirectory(op);
    auto matrix = ReadMatrix(directory + "input/A_gm.bin", m, n, 1);
    size_t bytes = matrix.size() * sizeof(aclFloatComplex);
    DeviceBuffer a(bytes), pivots(std::min(m, n) * sizeof(int)), info(sizeof(int));
    a.Upload(matrix.data(), bytes);
    Factor(session, m, n, a.As<aclFloatComplex>(), m, pivots.As<int>(), info.As<int>());
    if constexpr (inverse)
    {
        int elements = 0;
        Check(aclsolverCgetri_bufferSize(session.handle, n, a.As<aclFloatComplex>(), m, &elements), "getri query");
        DeviceBuffer workspace(static_cast<size_t>(elements) * sizeof(aclFloatComplex));
        Check(aclsolverCgetri(session.handle, n, a.As<aclFloatComplex>(), m, pivots.As<int>(),
                              workspace.As<aclFloatComplex>(), elements, info.As<int>()),
              "Cgetri");
        session.Sync();
        CheckInfo(info, 1);
    }
    a.Download(matrix.data(), bytes);
    WriteMatrix(directory + "output/A_gm.bin", matrix, m, n, 1);
    if constexpr (!inverse)
    {
        std::vector<int> values(std::min(m, n));
        pivots.Download(values.data(), values.size() * sizeof(int));
        std::ofstream output(directory + "output/W_gm.bin", std::ios::binary);
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(int));
        output.close();
        Require(bool(output), "write pivots");
    }
}

template <bool direct>
inline void RunBatched(const Session& session, int n, int batch, const std::string& op)
{
    auto matrix = ReadMatrix(DataDirectory(op) + "input/A_gm.bin", n, n, batch);
    size_t bytes = matrix.size() * sizeof(aclFloatComplex);
    DeviceBuffer a(bytes), c(bytes), pivots(static_cast<size_t>(n) * static_cast<size_t>(batch) * sizeof(int)),
        info(static_cast<size_t>(batch) * sizeof(int));
    DeviceBuffer aArray(static_cast<size_t>(batch) * sizeof(void*)), cArray(static_cast<size_t>(batch) * sizeof(void*));
    a.Upload(matrix.data(), bytes);
    std::vector<aclFloatComplex*> inputs(batch), outputs(batch);
    for (int b = 0; b < batch; ++b)
    {
        inputs[b] = a.As<aclFloatComplex>() + static_cast<size_t>(b) * n * n;
        outputs[b] = c.As<aclFloatComplex>() + static_cast<size_t>(b) * n * n;
        if constexpr (!direct) Factor(session, n, n, inputs[b], n, pivots.As<int>() + b * n, info.As<int>() + b);
    }
    aArray.Upload(inputs.data(), batch * sizeof(void*));
    cArray.Upload(outputs.data(), batch * sizeof(void*));
    if constexpr (direct)
        Check(aclsolverCmatinvBatched(session.handle, n, aArray.As<const aclFloatComplex*>(), n,
                                      cArray.As<aclFloatComplex*>(), n, info.As<int>(), batch),
              "CmatinvBatched");
    else
        Check(aclsolverCgetriBatched(session.handle, n, aArray.As<const aclFloatComplex*>(), n, pivots.As<int>(),
                                     cArray.As<aclFloatComplex*>(), n, info.As<int>(), batch),
              "CgetriBatched");
    session.Sync();
    CheckInfo(info, batch);
    c.Download(matrix.data(), bytes);
    WriteMatrix(DataDirectory(op) + "output/Ainv_gm.bin", matrix, n, n, batch);
}

// 性能模式（issue #1398）：LU 会话族共用的计时入口，避免各测试 main 复制相同代码。
// 计时口径为端到端（RunSingle/RunBatched 内含输入读取与结果校验）。
template <bool inverse>
inline void RunPerfSingle(const Session& session, int m, int n, const std::string& op)
{
    SolverPerf::Measure("op=" + op + " m=" + std::to_string(m) + " n=" + std::to_string(n),
                        [&]() { RunSingle<inverse>(session, m, n, op); });
}

template <bool direct>
inline void RunPerfBatched(const Session& session, int n, int batch, const std::string& op)
{
    SolverPerf::Measure("op=" + op + " n=" + std::to_string(n) + " batch=" + std::to_string(batch),
                        [&]() { RunBatched<direct>(session, n, batch, op); });
}
}  // namespace ComplexSolverTest
