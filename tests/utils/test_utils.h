/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_utils.h
 * \brief Test utilities for ops-solver
 */

#ifndef TEST_UTILS_H
#define TEST_UTILS_H
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_solver.h"
#include "cann_ops_solver_common.h"

typedef enum
{
    DT_UNDEFINED = -1,
    FLOAT = 0,
    HALF = 1,
    INT8_T = 2,
    INT32_T = 3,
    UINT8_T = 4,
    INT16_T = 6,
    UINT16_T = 7,
    UINT32_T = 8,
    INT64_T = 9,
    UINT64_T = 10,
    DOUBLE = 11,
    BOOL = 12,
    STRING = 13,
    COMPLEX64 = 16,
    COMPLEX128 = 17,
    BF16 = 27
} printDataType;

#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stdout, "[ERROR]  " fmt "\n", ##args)

#define CHECK_ACL(x)                                                                        \
    do                                                                                      \
    {                                                                                       \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_SUCCESS)                                                           \
        {                                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << __ret << std::endl; \
            const char* __recent_msg = aclGetRecentErrMsg();                                \
            if (__recent_msg != nullptr)                                                    \
            {                                                                               \
                std::cerr << "recent error message: " << __recent_msg << std::endl;         \
            }                                                                               \
            return __ret;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_SOLVERDN(x)                                                                          \
    do                                                                                             \
    {                                                                                              \
        aclsolverStatus_t __ret = x;                                                               \
        if (__ret != ACLSOLVER_STATUS_SUCCESS)                                                     \
        {                                                                                          \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclsolverStatus:" << __ret << std::endl; \
            return -1;                                                                             \
        }                                                                                          \
    } while (0)

#define CHECK_RET(cond, return_expr) \
    do                               \
    {                                \
        if (!(cond))                 \
        {                            \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...) printf(message, ##__VA_ARGS__)

// 各测试 main() 共用的严格整数 CLI 解析（避免跨测试文件重复块）：空串/非数字/
// 溢出一律拒绝，成功时写出解析后的 int 值。
bool ParseIntArg(const char* value, int& out)
{
    if (value == nullptr || *value == '\0')
    {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed < INT_MIN || parsed > INT_MAX)
    {
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

// 测试程序 CLI 严格整数解析（issue #1398）：与 std::stoi 语义一致，非法/溢出抛异常，
// 供 LU 族测试 main 共用（避免各文件复制同一实现，保持 "invalid integer argument for" 文本）。
inline int ParseIntArg(const char* value, const char* name)
{
    const std::string text(value);
    std::size_t consumed = 0;
    const int parsed = std::stoi(text, &consumed);
    if (consumed != text.size())
    {
        throw std::invalid_argument(std::string("invalid integer argument for ") + name + ": " + text);
    }
    return parsed;
}

// 测试程序 CLI 可选 "perf" 前缀与位置参数解析（issue #1398）：argv[1]=="perf" 时跳过该
// 前缀，按 names 顺序严格解析最多 count 个整数到 values（缺省保持调用方初值）。
inline bool ParsePerfArgs(int argc, char** argv, int count, const char* const* names, int* values)
{
    const bool perf = argc > 1 && std::string(argv[1]) == "perf";
    const int base = perf ? 1 : 0;
    if (argc > base + count + 1)
    {
        throw std::invalid_argument("too many CLI arguments");
    }
    for (int i = 0; i < count; ++i)
    {
        if (argc > base + i + 1)
        {
            values[i] = ParseIntArg(argv[base + i + 1], names[i]);
        }
    }
    return perf;
}

// getrs 系常规 CLI 位置参数解析（issue #1398）：[deviceId] [N] [NRHS]，失败时输出与
// 既有测试一致的错误信息并返回 false。
inline bool ParseGetrsCliArgs(int argc, char** argv, int& deviceId, int& n, int& nrhs)
{
    if (argc > 4)
    {
        std::cerr << "Error: too many CLI arguments." << std::endl;
        return false;
    }
    if ((argc > 1 && !ParseIntArg(argv[1], deviceId)) || (argc > 2 && !ParseIntArg(argv[2], n)) ||
        (argc > 3 && !ParseIntArg(argv[3], nrhs)))
    {
        std::cerr << "Error: invalid integer CLI argument." << std::endl;
        return false;
    }
    if (deviceId < 0 || n <= 0 || nrhs <= 0)
    {
        std::cerr << "Error: deviceId must be >= 0 and N, NRHS must be > 0." << std::endl;
        return false;
    }
    return true;
}

bool ReadFile(const std::string& filePath, size_t& fileSize, void* buffer, size_t bufferSize)
{
    struct stat sBuf;
    int fileStatus = stat(filePath.data(), &sBuf);
    if (fileStatus == -1)
    {
        ERROR_LOG("failed to get file: %s", filePath.c_str());
        return false;
    }
    if (S_ISREG(sBuf.st_mode) == 0)
    {
        ERROR_LOG("%s is not a file, please enter a file", filePath.c_str());
        return false;
    }

    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open())
    {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    std::filebuf* buf = file.rdbuf();
    std::streamoff rawSize = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (rawSize <= 0)
    {
        ERROR_LOG("invalid or empty file size: %s", filePath.c_str());
        return false;
    }
    size_t size = static_cast<size_t>(rawSize);
    if (size > bufferSize)
    {
        ERROR_LOG("file size is larger than buffer size: %s", filePath.c_str());
        return false;
    }
    if (buf->pubseekpos(0, std::ios::in) < 0)
    {
        ERROR_LOG("seek file start failed: %s", filePath.c_str());
        return false;
    }
    std::streamsize readBytes = buf->sgetn(static_cast<char*>(buffer), static_cast<std::streamsize>(size));
    file.close();
    if (readBytes < 0 || static_cast<size_t>(readBytes) != size)
    {
        ERROR_LOG("short read on file: %s", filePath.c_str());
        return false;
    }
    fileSize = size;
    return true;
}

bool WriteFile(const std::string& filePath, const void* buffer, size_t size)
{
    if (buffer == nullptr)
    {
        ERROR_LOG("Write file failed. buffer is nullptr");
        return false;
    }

    size_t pos = filePath.find_last_of("/\\");
    if (pos != std::string::npos) mkdir(filePath.substr(0, pos).c_str(), 0755);

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0)
    {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    const auto* data = static_cast<const uint8_t*>(buffer);
    size_t written = 0;
    while (written < size)
    {
        ssize_t n = write(fd, data + written, size - written);
        if (n < 0 && errno == EINTR)
        {
            continue;
        }
        if (n <= 0)
        {
            (void)close(fd);
            ERROR_LOG("Write file Failed.");
            return false;
        }
        written += static_cast<size_t>(n);
    }
    (void)close(fd);

    return true;
}

template <typename T>
void DoPrintData(const T* data, size_t count, size_t elementsPerRow)
{
    assert(elementsPerRow != 0);
    for (size_t i = 0; i < count; ++i)
    {
        std::cout << std::setw(10) << data[i];
        if (i % elementsPerRow == elementsPerRow - 1)
        {
            std::cout << std::endl;
        }
    }
}

void DoPrintHalfData(const aclFloat16* data, size_t count, size_t elementsPerRow)
{
    assert(elementsPerRow != 0);
    for (size_t i = 0; i < count; ++i)
    {
        std::cout << std::setw(10) << std::setprecision(6) << aclFloat16ToFloat(data[i]);
        if (i % elementsPerRow == elementsPerRow - 1)
        {
            std::cout << std::endl;
        }
    }
}

void PrintData(const void* data, size_t count, printDataType dataType, size_t elementsPerRow = 16)
{
    if (data == nullptr)
    {
        ERROR_LOG("Print data failed. data is nullptr");
        return;
    }

    switch (dataType)
    {
        case BOOL:
            DoPrintData(reinterpret_cast<const bool*>(data), count, elementsPerRow);
            break;
        case INT8_T:
            DoPrintData(reinterpret_cast<const int8_t*>(data), count, elementsPerRow);
            break;
        case UINT8_T:
            DoPrintData(reinterpret_cast<const uint8_t*>(data), count, elementsPerRow);
            break;
        case INT16_T:
            DoPrintData(reinterpret_cast<const int16_t*>(data), count, elementsPerRow);
            break;
        case UINT16_T:
            DoPrintData(reinterpret_cast<const uint16_t*>(data), count, elementsPerRow);
            break;
        case INT32_T:
            DoPrintData(reinterpret_cast<const int32_t*>(data), count, elementsPerRow);
            break;
        case UINT32_T:
            DoPrintData(reinterpret_cast<const uint32_t*>(data), count, elementsPerRow);
            break;
        case INT64_T:
            DoPrintData(reinterpret_cast<const int64_t*>(data), count, elementsPerRow);
            break;
        case UINT64_T:
            DoPrintData(reinterpret_cast<const uint64_t*>(data), count, elementsPerRow);
            break;
        case HALF:
            DoPrintHalfData(reinterpret_cast<const aclFloat16*>(data), count, elementsPerRow);
            break;
        case FLOAT:
            DoPrintData(reinterpret_cast<const float*>(data), count, elementsPerRow);
            break;
        case DOUBLE:
            DoPrintData(reinterpret_cast<const double*>(data), count, elementsPerRow);
            break;
        default:
            ERROR_LOG("Unsupported type: %d", dataType);
    }
    std::cout << std::endl;
}

template <typename T>
void PrintPartOfMatrix(uint8_t* data, int rows, int cols, int m, int n)
{
    T* mat = reinterpret_cast<T*>(data);
    for (int i = 0; i < std::min(rows, m); ++i)
    {
        for (int j = 0; j < std::min(cols, n); ++j)
        {
            printf("%f ", static_cast<float>(mat[i * cols + j]));
        }
        printf("\n");
    }
}

inline void printTensor(const std::complex<float>* data, int64_t batch, int64_t rows, int64_t cols)
{
    for (int64_t b = 0; b < batch; ++b)
    {
        for (int64_t i = 0; i < rows; ++i)
        {
            for (int64_t j = 0; j < cols; ++j)
            {
                std::cout << data[b * rows * cols + i * cols + j] << " ";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }
}

inline bool allclose(const std::complex<float>* a, const std::complex<float>* b, int64_t size, float rtol, float atol)
{
    for (int64_t i = 0; i < size; ++i)
    {
        float dr = std::abs(a[i].real() - b[i].real());
        float di = std::abs(a[i].imag() - b[i].imag());
        if (dr > atol + rtol * std::abs(a[i].real()) || di > atol + rtol * std::abs(a[i].imag()))
        {
            std::cout << "[Failed] verification failed!" << std::endl;
            return false;
        }
    }
    std::cout << "[Success] verification passed." << std::endl;
    return true;
}

// 分配 Host 内存并按精确字节数读取单个 getrs 输入文件；失败时释放已分配缓冲并置空。
template <typename T>
inline aclError AllocAndReadGetrsFile(const std::string& dataDir, const char* fileName, size_t expectedSize, T** buf)
{
    aclError ret = aclrtMallocHost(reinterpret_cast<void**>(buf), expectedSize);
    if (ret != ACL_SUCCESS)
    {
        *buf = nullptr;
        LOG_PRINT("aclrtMallocHost failed for %s. errorCode is %d\n", fileName, static_cast<int32_t>(ret));
        return ret;
    }
    size_t actualSize = expectedSize;
    if (!ReadFile(dataDir + "/input/" + fileName, actualSize, *buf, expectedSize) || actualSize != expectedSize)
    {
        LOG_PRINT("ReadFile %s failed.\n", fileName);
        (void)aclrtFreeHost(*buf);
        *buf = nullptr;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

// getrs 系输入加载失败回收（issue #637）：按 W/B/A 逆序释放已分配的 Host 缓冲。
template <typename T>
void ReleaseGetrsInputs(T** a, T** b, int32_t** ipiv)
{
    if (*ipiv != nullptr)
    {
        (void)aclrtFreeHost(*ipiv);
        *ipiv = nullptr;
    }
    if (*b != nullptr)
    {
        (void)aclrtFreeHost(*b);
        *b = nullptr;
    }
    if (*a != nullptr)
    {
        (void)aclrtFreeHost(*a);
        *a = nullptr;
    }
}

// getrs 系测试公共输入加载（issue #637）：按 dtype 读取 A/B/W 三份 Host 数据，dataDir 为算子数据目录
template <typename T>
aclError LoadGetrsInputs(const std::string& dataDir, int n, int nrhs, T** a, T** b, int32_t** ipiv)
{
    if (a == nullptr || b == nullptr || ipiv == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    *a = nullptr;
    *b = nullptr;
    *ipiv = nullptr;
    if (n <= 0 || nrhs <= 0)
    {
        LOG_PRINT("Invalid getrs dimensions: n=%d nrhs=%d.\n", n, nrhs);
        return ACL_ERROR_INVALID_PARAM;
    }
    const size_t nCount = static_cast<size_t>(n);
    const size_t nrhsCount = static_cast<size_t>(nrhs);
    const size_t maxElems = static_cast<size_t>(-1) / sizeof(T);
    if (nCount > maxElems / nCount || nCount > maxElems / nrhsCount)
    {
        LOG_PRINT("Getrs buffer size overflow: n=%d nrhs=%d.\n", n, nrhs);
        return ACL_ERROR_INVALID_PARAM;
    }
    aclError ret = AllocAndReadGetrsFile(dataDir, "A_gm.bin", nCount * nCount * sizeof(T), a);
    if (ret == ACL_SUCCESS)
    {
        ret = AllocAndReadGetrsFile(dataDir, "B_gm.bin", nCount * nrhsCount * sizeof(T), b);
    }
    if (ret == ACL_SUCCESS)
    {
        ret = AllocAndReadGetrsFile(dataDir, "W_gm.bin", nCount * sizeof(int32_t), ipiv);
    }
    if (ret != ACL_SUCCESS)
    {
        ReleaseGetrsInputs(a, b, ipiv);
    }
    return ret;
}

// getrs 系测试公共初始化（issue #637）：aclInit、选卡、创建流与算子句柄并绑定流
inline aclError InitGetrsTest(int deviceId, aclrtStream* stream, aclsolverHandle_t* handle)
{
    if (stream == nullptr || handle == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    *stream = nullptr;
    *handle = nullptr;
    CHECK_ACL(aclInit(nullptr));
    aclError ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS)
    {
        (void)aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret == ACL_SUCCESS)
    {
        ret = static_cast<aclError>(aclsolverCreate(handle));
    }
    if (ret == ACL_SUCCESS)
    {
        ret = static_cast<aclError>(aclsolverSetStream(*handle, *stream));
    }
    if (ret != ACL_SUCCESS)
    {
        if (*handle != nullptr)
        {
            (void)aclsolverDestroy(*handle);
            *handle = nullptr;
        }
        if (*stream != nullptr)
        {
            (void)aclrtDestroyStream(*stream);
            *stream = nullptr;
        }
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return ret;
    }
    return ACL_SUCCESS;
}

// getrs 系测试公共清理（issue #637）：释放 Host 内存、销毁流与句柄、复位设备并逆初始化
template <typename T>
aclError DestroyGetrsTest(aclrtStream stream, aclsolverHandle_t handle, int deviceId, T* a, T* b, int32_t* ipiv)
{
    if (a != nullptr)
    {
        CHECK_ACL(aclrtFreeHost(a));
    }
    if (b != nullptr)
    {
        CHECK_ACL(aclrtFreeHost(b));
    }
    if (ipiv != nullptr)
    {
        CHECK_ACL(aclrtFreeHost(ipiv));
    }
    CHECK_ACL(aclrtDestroyStream(stream));
    if (handle != nullptr)
    {
        CHECK_ACL(aclsolverDestroy(handle));
    }
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
    return ACL_SUCCESS;
}

// getrs 系多 trans 档扫描（issue #637）：逐档从备份恢复 B、调用算子并按档落盘输出。
// trans=0 输出沿用 <outBase>.bin，非零档追加 _trans<t> 后缀；apiCall 封装各算子 API 差异，
// printCols 为 X 打印列数（实数 nrhs、复数交错布局 nrhs*2）。
inline std::string GetrsTransOutputPath(const std::string& outBase, int trans)
{
    return outBase + (trans == 0 ? std::string(".bin") : "_trans" + std::to_string(trans) + ".bin");
}

template <typename T, typename ApiFn>
aclError RunGetrsTransSweep(ApiFn apiCall, const int* transList, int transCount, int64_t n, int64_t nrhs, T* a,
                            int64_t lda, int32_t* ipiv, const std::vector<T>& bBackup, T* b, int64_t ldb,
                            const std::string& outBase, int printCols)
{
    const size_t bBytes = bBackup.size() * sizeof(T);
    // 清理上一次运行可能残留的输出文件（检视采纳）：避免本轮二进制未产出时
    // 校验脚本读到旧文件造成结果来源不可信
    for (int i = 0; i < transCount; ++i)
    {
        const std::string outPath = GetrsTransOutputPath(outBase, transList[i]);
        (void)remove(outPath.c_str());
    }
    for (int i = 0; i < transCount; ++i)
    {
        const int trans = transList[i];
        std::copy(bBackup.begin(), bBackup.end(), b);
        int32_t info = 0;
        std::cout << "[Run] trans=" << trans << std::endl;
        auto ret = apiCall(static_cast<uint64_t>(trans), n, nrhs, a, lda, ipiv, b, ldb, &info);
        CHECK_RET(ret == ACL_SUCCESS, ERROR_LOG("aclsolver getrs call failed at trans=%d, ERROR: %d", trans, ret);
                  return ret);
        std::cout << "[Output] X (trans=" << trans << "):" << std::endl;
        PrintPartOfMatrix<float>((uint8_t*)b, static_cast<int>(n), printCols, 8, 8);
        const std::string outPath = GetrsTransOutputPath(outBase, trans);
        CHECK_RET(WriteFile(outPath, b, bBytes), ERROR_LOG("WriteFile %s failed.", outPath.c_str());
                  return ACL_ERROR_INVALID_PARAM);
    }
    return ACL_SUCCESS;
}

// issue #810/#811 流守卫负向骨架（getrs/cheevj 负向 argv 模式共享，检视 #665 后收敛
// 至此消除跨测试文件重复块）：统一承担 acl 生命周期与断言输出，算子调用经回调注入。
// nullCall 以 nullptr handle 调算子；unboundCall 以 Create 后未绑定流的 handle 调算子；
// 预期语义：两处均被入口以 ACL_ERROR_INVALID_PARAM 拒绝，源点 SetStream(nullptr)
// 返回 ACLSOLVER_STATUS_INVALID_VALUE。
template <typename NullCall, typename UnboundCall>
inline int RunHandleStreamGuardNeg(int deviceId, NullCall nullCall, UnboundCall unboundCall)
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));

    const int nullHandleRet = nullCall();
    std::cout << "nullptr handle -> ret=" << nullHandleRet << std::endl;

    aclsolverHandle_t bareHandle = nullptr;
    CHECK_ACL(aclsolverCreate(&bareHandle));
    const int unboundRet = unboundCall(bareHandle);
    std::cout << "unbound-stream handle -> ret=" << unboundRet << std::endl;

    // 源点层（issue #811）：SetStream 注入空流须被拒绝，handle 原绑定不变。
    const int setNullRet = aclsolverSetStream(bareHandle, nullptr);
    std::cout << "SetStream(nullptr) -> ret=" << setNullRet << std::endl;

    CHECK_ACL(aclsolverDestroy(bareHandle));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    const bool negPass = nullHandleRet == ACL_ERROR_INVALID_PARAM && unboundRet == ACL_ERROR_INVALID_PARAM &&
                         setNullRet == ACLSOLVER_STATUS_INVALID_VALUE;
    std::cout << (negPass ? "[Success] stream guard negative cases rejected as expected."
                          : "[Failed] stream guard negative cases not rejected.")
              << std::endl;
    return negPass ? 0 : 1;
}

// issue #897 未绑定流守卫断言骨架（8 处 arch35 入口负向用例共享，避免跨测试文件重复块）：
// 在已有 acl 会话内创建未绑定流的 handle 调用被测入口，断言第二段守卫以
// ACLSOLVER_STATUS_INVALID_VALUE 确定性地拒绝执行（不再静默改跑默认流），随后销毁。
// unboundCall 以 bare handle 调用被测入口，入参用占位 host 参数即可——守卫先于任何
// 设备侧动作。仅适于返回 aclsolverStatus_t 的入口；调用方自行把 false 并入 ok 统计。
template <typename UnboundCall>
inline bool ExpectUnboundStreamReject(const char* label, UnboundCall unboundCall)
{
    aclsolverHandle_t bareHandle = nullptr;
    if (aclsolverCreate(&bareHandle) != ACLSOLVER_STATUS_SUCCESS)
    {
        LOG_PRINT("%s: aclsolverCreate failed.\n", label);
        return false;
    }
    const aclsolverStatus_t unboundRet = unboundCall(bareHandle);
    LOG_PRINT("%s: unbound-stream handle -> ret=%d\n", label, static_cast<int>(unboundRet));
    (void)aclsolverDestroy(bareHandle);
    const bool pass = unboundRet == ACLSOLVER_STATUS_INVALID_VALUE;
    LOG_PRINT("%s\n", pass ? "[Success] unbound-stream handle rejected as expected."
                           : "[Failed] unbound-stream handle not rejected.");
    return pass;
}

// getrs 系流守卫负向用例统一入口（issue #810/#811，检视 #665 CodeCheck 重复代码收敛）：
// sgetrs/cgetrs 测试共享的 "neg" argv 分发与守卫断言骨架。argv[1]=="neg" 时构造 n=4
// 的合法 host 参数（ipiv 取 1..n 序列），委托 RunHandleStreamGuardNeg 断言 nullptr
// handle 与未绑定流 handle 两类场景（预期均被入口确定性拒绝），返回其进程退出码；
// 非 neg 模式返回 -1，主流程继续正常回归。apiCall 注入算子差异（aclsolverSgetrs 与
// aclsolverCgetrs 原型同构，可直接传函数指针），T 为入参元素类型（sgetrs 为 float、
// cgetrs 为 aclFloatComplex）。调用方必须在整数参数的严格校验之前调用本函数："neg" 不是
// 整数，校验先执行会让该模式永远不可达。
template <typename T, typename ApiFn>
int RunGetrsStreamGuardNegCase(int argc, char** argv, ApiFn apiCall)
{
    if (argc <= 1 || std::string(argv[1]) != "neg")
    {
        return -1;
    }

    // "neg" 不是整数，本函数先于调用方的严格 CLI 校验执行，其后的 deviceId 须在此严格解析：
    // atoi 会把非数字静默当成 0（同 issue #1009 的 cheevj_test 口径）
    int negDeviceId = 0;
    if (argc > 3)
    {
        LOG_PRINT("Error: too many CLI arguments for neg mode.\n");
        return 1;
    }
    if (argc > 2)
    {
        char* end = nullptr;
        errno = 0;
        const long long parsed = std::strtoll(argv[2], &end, 10);
        // 溢出判定先于上界比较，不依赖 long 的位宽
        const bool valid = errno != ERANGE && end != argv[2] && *end == '\0';
        if (!valid || parsed < 0 || parsed > INT32_MAX)
        {
            LOG_PRINT("Error: invalid device id for neg mode: %s\n", argv[2]);
            return 1;
        }
        negDeviceId = static_cast<int>(parsed);
    }

    constexpr int64_t negN = 4;
    constexpr int64_t negNRHS = 1;
    T aNeg[negN * negN] = {};
    T bNeg[negN * negNRHS] = {};
    int32_t pivNeg[negN] = {1, 2, 3, 4};
    int32_t infoNeg = 0;

    auto nullCall = [&] { return apiCall(nullptr, 0, negN, negNRHS, aNeg, negN, pivNeg, bNeg, negNRHS, &infoNeg); };
    auto unboundCall = [&](aclsolverHandle_t handle)
    { return apiCall(handle, 0, negN, negNRHS, aNeg, negN, pivNeg, bNeg, negNRHS, &infoNeg); };
    return RunHandleStreamGuardNeg(negDeviceId, nullCall, unboundCall);
}

// issue #810/#811 流守卫负向骨架（spotrf/cpotrf 无条件负向段共享，检视 #665 后收敛
// 至此消除跨测试文件重复块）：复用主流程的 acl 上下文，不重复 aclInit/Finalize。
// 回调语义与 RunHandleStreamGuardNeg 一致；返回 ACL_SUCCESS 表示全部按预期拒绝。
template <typename NullCall, typename UnboundCall>
inline aclError CheckHandleStreamGuardsCommon(NullCall nullCall, UnboundCall unboundCall)
{
    const int nullHandleRet = nullCall();
    LOG_PRINT("nullptr handle -> ret=%d\n", nullHandleRet);

    aclsolverHandle_t bareHandle = nullptr;
    CHECK_ACL(aclsolverCreate(&bareHandle));
    const int unboundRet = unboundCall(bareHandle);
    LOG_PRINT("unbound-stream handle -> ret=%d\n", unboundRet);

    // 源点层（issue #811）：SetStream 注入空流须被拒绝，handle 原绑定不变。
    const int setNullRet = aclsolverSetStream(bareHandle, nullptr);
    LOG_PRINT("SetStream(nullptr) -> ret=%d\n", setNullRet);

    CHECK_ACL(aclsolverDestroy(bareHandle));
    const bool negPass = nullHandleRet == ACL_ERROR_INVALID_PARAM && unboundRet == ACL_ERROR_INVALID_PARAM &&
                         setNullRet == ACLSOLVER_STATUS_INVALID_VALUE;
    LOG_PRINT("%s\n", negPass ? "[Success] stream guard negative cases rejected as expected."
                              : "[Failed] stream guard negative cases not rejected.");
    return negPass ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}
namespace SolverPerf
{
inline int Repeats()
{
    // 仅接受十进制正整数（1..100000），非法取值回退默认 3；不使用异常/C 库解析。
    const char* value = std::getenv("SOLVER_PERF_REPEAT");
    if (value == nullptr || *value == '\0')
    {
        return 3;
    }
    int parsed = 0;
    for (const char* p = value; *p != '\0'; ++p)
    {
        if (*p < '0' || *p > '9')
        {
            return 3;
        }
        parsed = parsed * 10 + (*p - '0');
        if (parsed > 100000)
        {
            return 3;
        }
    }
    return parsed >= 1 ? parsed : 3;
}

// 计时 function（内部需完成 aclrtSynchronizeStream），输出一行 [PERF]。
template <typename Fn>
inline void Measure(const std::string& label, Fn&& fn)
{
    fn();  // warmup：避免首次下发/缓存冷启动混入统计
    const int repeats = Repeats();
    if (repeats == 0)
    {
        return;  // 防御除零（Repeats 已保证 >= 1）
    }
    double best = std::numeric_limits<double>::max();
    double sum = 0.0;
    for (int i = 0; i < repeats; ++i)
    {
        const auto start = std::chrono::steady_clock::now();
        fn();
        const double micros =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        best = std::min(best, micros);
        sum += micros;
    }
    std::cout << "[PERF] " << label << " min_us=" << best << " avg_us=" << (sum / repeats) << " repeats=" << repeats
              << std::endl;
}
}  // namespace SolverPerf

// getrs 系性能模式参数解析（issue #1398）：[perf] [deviceId] [N] [NRHS]，缺省 0/32/32。
inline bool ParseGetrsPerfArgs(int argc, char** argv, int& deviceId, int& n, int& nrhs)
{
    deviceId = 0;
    n = 32;
    nrhs = 32;
    if (argc > 5 || (argc > 2 && !ParseIntArg(argv[2], deviceId)) || (argc > 3 && !ParseIntArg(argv[3], n)) ||
        (argc > 4 && !ParseIntArg(argv[4], nrhs)))
    {
        return false;
    }
    return deviceId >= 0 && n > 0 && nrhs > 0;
}

// getrs 系性能模式（issue #1398）：sgetrs/cgetrs 测试共享的 "perf" argv 分发与计时骨架。
// argv[1]=="perf" 时按 [perf] [deviceId] [N] [NRHS] 解析并加载输入，固定 trans=N 逐轮
// 从 B 备份恢复后求解并同步计时，输出 [PERF]；失败以标志位返回并走统一清理路径。
// 非 perf 模式返回 -1，主流程继续正常回归。
template <typename T, typename ApiFn>
int RunGetrsPerfCase(int argc, char** argv, ApiFn apiCall, const std::string& dataDir, const char* label)
{
    if (argc <= 1 || std::string(argv[1]) != "perf")
    {
        return -1;
    }
    int deviceId = 0;
    int n = 0;
    int nrhs = 0;
    if (!ParseGetrsPerfArgs(argc, argv, deviceId, n, nrhs))
    {
        std::cerr << "Error: invalid CLI arguments for perf mode." << std::endl;
        return 1;
    }
    aclrtStream stream = nullptr;
    aclsolverHandle_t handle = nullptr;
    CHECK_ACL(InitGetrsTest(deviceId, &stream, &handle));
    T* a = nullptr;
    T* b = nullptr;
    int32_t* ipiv = nullptr;
    const auto loadRet = LoadGetrsInputs<T>(dataDir, n, nrhs, &a, &b, &ipiv);
    if (loadRet != ACL_SUCCESS)
    {
        (void)DestroyGetrsTest(stream, handle, deviceId, a, b, ipiv);
        return loadRet;
    }
    const std::vector<T> backup(b, b + static_cast<size_t>(n) * static_cast<size_t>(nrhs));
    bool ok = true;
    SolverPerf::Measure(std::string("op=") + label + " n=" + std::to_string(n) + " nrhs=" + std::to_string(nrhs),
                        [&]()
                        {
                            std::copy(backup.begin(), backup.end(), b);
                            int32_t info = 0;
                            const auto ret = apiCall(handle, 0, n, nrhs, a, n, ipiv, b, nrhs, &info);
                            if (ret != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS)
                            {
                                ok = false;
                            }
                        });
    const auto cleanupRet = DestroyGetrsTest(stream, handle, deviceId, a, b, ipiv);
    if (cleanupRet != ACL_SUCCESS)
    {
        return cleanupRet;
    }
    return ok ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

// getrs 系特殊模式统一分发（issue #1398）：先 "neg" 后 "perf"，均先于严格 CLI 校验。
template <typename T, typename ApiFn>
int RunGetrsSpecialCase(int argc, char** argv, ApiFn apiCall, const std::string& dataDir, const char* label)
{
    const int negRet = RunGetrsStreamGuardNegCase<T>(argc, argv, apiCall);
    if (negRet >= 0)
    {
        return negRet;
    }
    return RunGetrsPerfCase<T>(argc, argv, apiCall, dataDir, label);
}

#endif  // TEST_UTILS_H
