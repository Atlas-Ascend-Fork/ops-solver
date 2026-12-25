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
 * \file cheevj_test.cpp
 * \brief
 */

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "../utils/acl_runtime_guard.h"
#include "../utils/test_utils.h"
#include "acl/acl.h"
#include "cann_ops_solver.h"

// 负向用例入口前置声明（定义见本文件后文），供匿名命名空间内 RunNegDispatch 引用
int32_t RunStreamGuardNegCase(int32_t deviceId);
int32_t RunZeroOrderGuardCase(int32_t deviceId);

namespace
{
constexpr const char* INPUT_A_PATH = "./tests/cheevj/assets/data/input/A_gm.bin";
constexpr const char* OUTPUT_W_PATH = "./tests/cheevj/assets/data/output/W_gm.bin";
constexpr const char* OUTPUT_V_PATH = "./tests/cheevj/assets/data/output/V_gm.bin";

// 声明式冒烟套件（st/cases.json）的输入/输出文件按行主序落盘，而 aclsolverCheevj 的
// 接口按列主序（A[row + column * lda]）消费，故读写两向各做一次存储序置换（不取共轭：
// 这是内存布局的置换，不是共轭转置）。与本仓 cgeqrf/cgetrf 的声明迁移做法同构。
void TransposeStorageOrder(const std::complex<float>* source, std::complex<float>* target, int64_t order)
{
    for (int64_t row = 0; row < order; ++row)
    {
        for (int64_t col = 0; col < order; ++col)
        {
            target[static_cast<size_t>(col) * order + row] = source[static_cast<size_t>(row) * order + col];
        }
    }
}

char NormalizeOption(const char* arg)
{
    if (arg == nullptr || arg[0] == '\0' || arg[1] != '\0')
    {
        return '\0';
    }
    return static_cast<char>(std::toupper(static_cast<unsigned char>(arg[0])));
}

// 严格命令行整数解析（issue #1009）：strtoll + errno 校验，非数字、残留字符、
// 溢出（ERANGE）与空串一律拒绝；int32/int64 范围约束由调用点按用途收紧
bool ParseCliInt(const char* value, long long& out)
{
    errno = 0;
    char* end = nullptr;
    const long long parsed = value != nullptr ? std::strtoll(value, &end, 10) : 0;
    const bool ok = value != nullptr && *value != '\0' && errno == 0 && end != value && *end == '\0';
    if (!ok)
    {
        return false;
    }
    out = parsed;
    return true;
}

// neg/negzero 负向用例分发独立成函数（issue #1009）：设备号严格解析（int32 范围
// 收紧）后按模式分发，避免抬高 main 圈复杂度
int32_t RunNegDispatch(int32_t argc, char* argv[])
{
    if (argc > 3)
    {
        std::cerr << "Error: too many CLI arguments for neg mode." << std::endl;
        return 1;
    }
    long long negDeviceParsed = 0;
    if (argc > 2 &&
        (!ParseCliInt(argv[2], negDeviceParsed) || negDeviceParsed < INT32_MIN || negDeviceParsed > INT32_MAX))
    {
        std::cerr << "Error: invalid integer CLI argument." << std::endl;
        return 1;
    }
    return std::string(argv[1]) == "neg" ? RunStreamGuardNegCase(static_cast<int32_t>(negDeviceParsed))
                                         : RunZeroOrderGuardCase(static_cast<int32_t>(negDeviceParsed));
}

// deviceId/n 严格解析独立成函数（issue #1009）：非法参数报错拒绝；未传参时保留
// 原默认值（deviceId=0、n=8），不改变既有无参/单参调用行为
bool ParseCliArgs(int32_t argc, char* argv[], int32_t& deviceId, int64_t& n)
{
    long long deviceParsed = 0;
    long long nParsed = 0;
    if ((argc > 1 && (!ParseCliInt(argv[1], deviceParsed) || deviceParsed < INT32_MIN || deviceParsed > INT32_MAX)) ||
        (argc > 2 && !ParseCliInt(argv[2], nParsed)))
    {
        std::cerr << "Error: invalid integer CLI argument." << std::endl;
        return false;
    }
    deviceId = (argc > 1) ? static_cast<int32_t>(deviceParsed) : 0;
    n = (argc > 2) ? nParsed : 8;
    return true;
}

aclsolverEigMode_t ParseJobz(char jobz)
{
    return jobz == 'N' ? ACLSOLVER_EIG_MODE_NOVECTOR : ACLSOLVER_EIG_MODE_VECTOR;
}

aclsolverFillMode_t ParseUplo(char uplo) { return uplo == 'U' ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER; }

void PrintComplexColumnMajor(const std::complex<float>* data, int64_t rows, int64_t cols, int64_t maxRows,
                             int64_t maxCols)
{
    for (int64_t row = 0; row < std::min(rows, maxRows); ++row)
    {
        for (int64_t col = 0; col < std::min(cols, maxCols); ++col)
        {
            const auto value = data[col * rows + row];
            std::cout << "(" << value.real() << "," << value.imag() << ") ";
        }
        std::cout << std::endl;
    }
}

void PrintVector(const float* data, int64_t size, int64_t maxSize)
{
    for (int64_t i = 0; i < std::min(size, maxSize); ++i)
    {
        std::cout << data[i] << " ";
    }
    std::cout << std::endl;
}

bool WriteResults(char jobz, const std::complex<float>* matrix, int64_t n, const std::vector<float>& eigenvalues,
                  size_t matrixBytes)
{
    std::cout << "[Output] W:" << std::endl;
    PrintVector(eigenvalues.data(), n, 16);
    if (!WriteFile(OUTPUT_W_PATH, eigenvalues.data(), static_cast<size_t>(n) * sizeof(float)))
    {
        return false;
    }
    if (jobz == 'V')
    {
        std::cout << "[Output] V:" << std::endl;
        PrintComplexColumnMajor(matrix, n, n, 8, 8);
        // 特征向量按行主序落盘，供 solver_smoke.compare.eigen_residual 读回判定。
        std::vector<std::complex<float>> vectorsRowMajor(static_cast<size_t>(n) * static_cast<size_t>(n));
        TransposeStorageOrder(matrix, vectorsRowMajor.data(), n);
        if (!WriteFile(OUTPUT_V_PATH, vectorsRowMajor.data(), matrixBytes))
        {
            return false;
        }
    }
    return true;
}
}  // namespace

// 负向用例（issue #810/#811）：nullptr handle 与未绑定流的 handle 必须被确定性拒绝
// （公共入口 aclsolverCheevj 显式守卫返回 ACL_ERROR_INVALID_PARAM），不再静默改跑
// 默认流；入口守卫先于任何设备侧动作，传入占位 host 参数即可验证守卫本身，不产生
// 设备侧行为。生命周期与断言输出收敛至 test_utils.h 的 RunHandleStreamGuardNeg
// （检视 #665）。
int32_t RunStreamGuardNegCase(int32_t deviceId)
{
    constexpr int64_t negN = 4;
    std::complex<float> negA[negN * negN] = {};
    float negW[negN] = {};
    int32_t infoNeg = 0;

    auto nullCall = [&]
    {
        return aclsolverCheevj(nullptr, ACLSOLVER_EIG_MODE_VECTOR, ACLSOLVER_FILL_MODE_LOWER, negN, negA, negN, negW,
                               &infoNeg);
    };
    auto unboundCall = [&](aclsolverHandle_t handle)
    {
        return aclsolverCheevj(handle, ACLSOLVER_EIG_MODE_VECTOR, ACLSOLVER_FILL_MODE_LOWER, negN, negA, negN, negW,
                               &infoNeg);
    };
    return RunHandleStreamGuardNeg(deviceId, nullCall, unboundCall);
}

// n==0 边界负向用例（issue #810 检视 #665 P3）：handle/stream 守卫先于 n==0 快速
// 返回，nullptr handle 与未绑定流的 handle 即使 n==0 也必须返回
// ACL_ERROR_INVALID_PARAM；有效 handle 在 n==0 下保持返回 ACL_SUCCESS 的既有行为。
int32_t RunZeroOrderGuardCase(int32_t deviceId)
{
    AclRuntimeGuard runtime{deviceId};
    CHECK_ACL(aclInit(nullptr));
    runtime.initialized = true;
    CHECK_ACL(aclrtSetDevice(deviceId));
    runtime.deviceSet = true;

    auto zeroCall = [](aclsolverHandle_t handle)
    {
        int32_t info = 0;
        std::complex<float> a[1] = {};
        float w[1] = {};
        return aclsolverCheevj(handle, ACLSOLVER_EIG_MODE_VECTOR, ACLSOLVER_FILL_MODE_LOWER, 0, a, 1, w, &info);
    };

    const auto nullRet = zeroCall(nullptr);
    std::cout << "n==0 nullptr handle -> ret=" << nullRet << std::endl;
    bool nullPass = (nullRet == ACL_ERROR_INVALID_PARAM);

    CHECK_ACL(aclsolverCreate(&runtime.handle));
    const auto unboundRet = zeroCall(runtime.handle);
    std::cout << "n==0 unbound-stream handle -> ret=" << unboundRet << std::endl;
    bool unboundPass = (unboundRet == ACL_ERROR_INVALID_PARAM);

    // 行为保持：有效 handle + n==0 仍成功返回，快速返回语义不变。
    CHECK_ACL(aclrtCreateStream(&runtime.stream));
    CHECK_ACL(aclsolverSetStream(runtime.handle, runtime.stream));
    const auto validRet = zeroCall(runtime.handle);
    std::cout << "n==0 bound handle -> ret=" << validRet << std::endl;
    bool validPass = (validRet == ACL_SUCCESS);

    bool zeroPass = nullPass && unboundPass && validPass;
    std::cout << (zeroPass ? "[Success] n==0 guard cases behaved as expected."
                           : "[Failed] n==0 guard cases misbehaved.")
              << std::endl;
    return zeroPass ? 0 : 1;
}
static int32_t ProcessExitStatus(int32_t status)
{
    return status >= 0 && status <= std::numeric_limits<uint8_t>::max() ? status : 1;
}

// 资源与运行时状态聚合（issue #257 cleanup 范式的拆分载体）：main 只保留编排，
// 初始化/清理/装载数据分段为静态函数，保持超大函数规则阈值内（同 !201
// BatchedErrorCount 整改口径），各步失败话术与退出码语义保持不变。
struct CheevjRuntime
{
    int32_t deviceId = 0;
    bool aclInitialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    aclsolverHandle_t handle = nullptr;
    std::complex<float>* A = nullptr;
};

static void CleanupRuntime(CheevjRuntime& rt)
{
    if (rt.A != nullptr)
    {
        (void)aclrtFreeHost(rt.A);
        rt.A = nullptr;
    }
    if (rt.handle != nullptr)
    {
        (void)aclsolverDestroy(rt.handle);
        rt.handle = nullptr;
    }
    if (rt.stream != nullptr)
    {
        (void)aclrtDestroyStream(rt.stream);
        rt.stream = nullptr;
    }
    if (rt.deviceSet)
    {
        (void)aclrtResetDevice(rt.deviceId);
        rt.deviceSet = false;
    }
    if (rt.aclInitialized)
    {
        (void)aclFinalize();
        rt.aclInitialized = false;
    }
}

// 初始化 ACL 运行时与求解器句柄；任一步失败返回底层错误码，已获取资源由调用方
// 统一 CleanupRuntime（aclInit 失败时聚合态尚为空，等价于原实现不清理直接返回）
static aclError InitRuntime(CheevjRuntime& rt)
{
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    rt.aclInitialized = true;
    ret = aclrtSetDevice(rt.deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    rt.deviceSet = true;
    ret = aclrtCreateStream(&rt.stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    ret = aclsolverCreate(&rt.handle);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverCreate failed. ERROR: %d\n", ret); return ret);
    ret = aclsolverSetStream(rt.handle, rt.stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverSetStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

// 装载声明式套件的行主序输入并置换为接口消费的列主序缓冲；返回值即进程退出码
// 候选（0=成功，分配失败透传底层错误码经 ProcessExitStatus 折算，读回失败为 1），
// 失败话术与原 main 逐字一致
static int32_t LoadInputMatrix(CheevjRuntime& rt, int64_t n, size_t matrixBytes)
{
    const size_t matrixElements = static_cast<size_t>(n) * static_cast<size_t>(n);
    aclError ret = aclrtMallocHost(reinterpret_cast<void**>(&rt.A), matrixBytes);
    if (ret != ACL_SUCCESS)
    {
        LOG_PRINT("aclrtMallocHost failed. ERROR: %d\n", ret);
        return ProcessExitStatus(ret);
    }
    size_t readSize = matrixBytes;
    std::vector<std::complex<float>> rowMajorInput(matrixElements);
    if (!(ReadFile(INPUT_A_PATH, readSize, rowMajorInput.data(), matrixBytes) && readSize == matrixBytes))
    {
        LOG_PRINT("Read input matrix failed: %s\n", INPUT_A_PATH);
        return 1;
    }
    TransposeStorageOrder(rowMajorInput.data(), rt.A, n);
    return 0;
}

int32_t main(int32_t argc, char* argv[])
{
    // 负向用例分发（issue #1009，RunNegDispatch 见上）："neg"/"negzero" 不是整数，
    // 须先于 deviceId/n 的严格校验分发
    if (argc > 1 && (std::string(argv[1]) == "neg" || std::string(argv[1]) == "negzero"))
    {
        return ProcessExitStatus(RunNegDispatch(argc, argv));
    }

    // 严格命令行整数解析（issue #1009，ParseCliArgs/ParseCliInt 见上）：非数字、
    // 残留字符、溢出与超范围参数报错退出，不再静默按 0 继续
    int32_t deviceId = 0;
    int64_t n = 8;
    if (argc > 5)
    {
        std::cerr << "Error: too many CLI arguments." << std::endl;
        return 1;
    }
    CHECK_RET(ParseCliArgs(argc, argv, deviceId, n), return 1);
    char jobzChar = (argc > 3) ? NormalizeOption(argv[3]) : 'V';
    char uploChar = (argc > 4) ? NormalizeOption(argv[4]) : 'L';
    CHECK_RET(n > 0, LOG_PRINT("cheevj_test requires n > 0.\n"); return 1);
    CHECK_RET(jobzChar == 'V' || jobzChar == 'N',
              LOG_PRINT("jobz must be V or N, got %s.\n", (argc > 3 && argv[3] != nullptr) ? argv[3] : "");
              return 1);
    CHECK_RET(uploChar == 'L' || uploChar == 'U',
              LOG_PRINT("uplo must be L or U, got %s.\n", (argc > 4 && argv[4] != nullptr) ? argv[4] : "");
              return 1);
    CHECK_RET(static_cast<uint64_t>(n) <=
                  std::numeric_limits<size_t>::max() / static_cast<uint64_t>(n) / sizeof(std::complex<float>),
              LOG_PRINT("Matrix byte size overflows size_t.\n");
              return 1);

    // 资源句柄聚合于 CheevjRuntime（issue #257 范式）：所有错误路径统一
    // CleanupRuntime 后返回，清理内容与顺序与原 cleanup lambda 一致
    CheevjRuntime rt;
    rt.deviceId = deviceId;
    aclError initRet = InitRuntime(rt);
    CHECK_RET(initRet == ACL_SUCCESS, CleanupRuntime(rt); return ProcessExitStatus(initRet));

    const size_t matrixElements = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t aMatrixFileSize = matrixElements * sizeof(std::complex<float>);
    const int32_t loadStatus = LoadInputMatrix(rt, n, aMatrixFileSize);
    CHECK_RET(loadStatus == 0, CleanupRuntime(rt); return loadStatus);
    // 声明式套件把输入按行主序写到 assets/data/input/，接口按列主序消费，LoadInputMatrix
    // 已按文件顺序读回并置换到 A（jobz=N 的输入不变校验仍以列主序缓冲区为准）。
    const std::vector<std::complex<float>> inputA(rt.A, rt.A + matrixElements);

    std::vector<float> W(n, 0.0f);
    std::vector<int32_t> info(1, 0);

    std::cout << "[Input] A (column-major Hermitian):" << std::endl;
    PrintComplexColumnMajor(rt.A, n, n, 8, 8);

    auto ret = aclsolverCheevj(rt.handle, ParseJobz(jobzChar), ParseUplo(uploChar), n, rt.A, n, W.data(), info.data());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverCheevj failed. ERROR: %d\n", ret); CleanupRuntime(rt);
              return ProcessExitStatus(ret));
    CHECK_RET(info[0] == 0, LOG_PRINT("aclsolverCheevj returned info: %d\n", info[0]); CleanupRuntime(rt);
              return ProcessExitStatus(info[0]));
    if (jobzChar == 'N')
    {
        CHECK_RET(std::memcmp(inputA.data(), rt.A, aMatrixFileSize) == 0,
                  LOG_PRINT("aclsolverCheevj modified A for jobz=N.\n");
                  CleanupRuntime(rt); return 1);
    }

    CHECK_RET(WriteResults(jobzChar, rt.A, n, W, aMatrixFileSize), LOG_PRINT("WriteResults failed.\n");
              CleanupRuntime(rt); return 1);

    CleanupRuntime(rt);
    return 0;
}
