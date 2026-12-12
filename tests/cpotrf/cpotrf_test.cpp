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
 * \file cpotrf_test.cpp
 * \brief Test program for aclsolverCpotrf (Cholesky factorization)
 */

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <vector>

#include "../utils/test_utils.h"
#include "acl/acl.h"
#include "cann_ops_solver.h"

// 负向用例 Device 缓冲组 RAII（issue #670/#897 两个负向函数共用）：三块 Device 缓冲
// 的释放收敛到一个结构，析构时逐块判空回收，消除负向函数间重复的 malloc/free
// 脚手架（CodeCheck 重复代码整改）；缓冲区分配仍由各用例按自身语义执行。
struct NegDeviceBuffers
{
    void* negA = nullptr;
    void* negWorkspace = nullptr;
    void* negInfo = nullptr;
    ~NegDeviceBuffers()
    {
        if (negA != nullptr)
        {
            (void)aclrtFree(negA);
        }
        if (negWorkspace != nullptr)
        {
            (void)aclrtFree(negWorkspace);
        }
        if (negInfo != nullptr)
        {
            (void)aclrtFree(negInfo);
        }
    }
};

// 负向用例（issue #670）：info 容量不足（1 字节 < sizeof(int)）时必须在任何设备写
// 之前拒绝并返回 INVALID_VALUE；对齐实数 spotrfBatched 的 CheckInfoSpan 设备范围
// 校验口径，正常 Device info 的错误回写行为不变。
static aclError CheckUndersizedInfoSpan(aclsolverHandle_t handle)
{
    const int negN = 64;
    NegDeviceBuffers neg;
    CHECK_RET(aclrtMalloc(&neg.negA, static_cast<size_t>(negN) * negN * sizeof(aclFloatComplex),
                          ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(aclrtMalloc(&neg.negWorkspace, static_cast<size_t>(negN) * negN * sizeof(aclFloatComplex),
                          ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(aclrtMalloc(&neg.negInfo, 1, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return ACL_ERROR_INVALID_PARAM);
    auto negRet = aclsolverCpotrf(handle, ACLSOLVER_FILL_MODE_UPPER, negN, (aclsolverFloatComplex*)neg.negA, negN,
                                  (aclsolverFloatComplex*)neg.negWorkspace, negN * negN, (int32_t*)neg.negInfo);
    CHECK_RET(negRet == ACLSOLVER_STATUS_INVALID_VALUE,
              LOG_PRINT("undersized info expected ACLSOLVER_STATUS_INVALID_VALUE, got %d\n", negRet);
              return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

// 负向用例（issue #810/#811）：nullptr handle 与未绑定流的 handle 必须在 host 入口
// 被确定性拒绝，不再静默改跑默认流；入口守卫先于任何设备侧动作，传入占位 host
// 参数即可验证守卫本身，不产生设备侧行为；公共骨架收敛至 test_utils.h 的
// CheckHandleStreamGuardsCommon（检视 #665）。
static aclError CheckHandleStreamGuards(void)
{
    constexpr int64_t negN = 4;
    std::complex<float> negA[negN * negN] = {};
    int32_t infoNeg = 0;

    auto nullCall = [&] { return aclsolverCpotrf(nullptr, 'L', negN, negA, negN, &infoNeg); };
    auto unboundCall = [&](aclsolverHandle_t handle)
    { return aclsolverCpotrf(handle, 'L', negN, negA, negN, &infoNeg); };
    return CheckHandleStreamGuardsCommon(nullCall, unboundCall);
}

// 负向用例（issue #897）：未绑定流的 handle 调 C-ABI 执行入口须被 GetStream 之后的
// 空流守卫以 INVALID_VALUE 拒绝，不再静默改跑默认流。参数全部合法（设备
// A/workspace/info，足以穿透 FactorArg 与 DeviceSpan 校验直达守卫），守卫先于任何
// 分解 kernel 下发；骨架复用 test_utils.h 的 ExpectUnboundStreamReject。
static aclError CheckUnboundStreamGuardCapi(void)
{
    constexpr int negN = 64;
    NegDeviceBuffers neg;
    CHECK_RET(aclrtMalloc(&neg.negA, static_cast<size_t>(negN) * negN * sizeof(aclFloatComplex),
                          ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(aclrtMalloc(&neg.negWorkspace, static_cast<size_t>(negN) * negN * sizeof(aclFloatComplex),
                          ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(aclrtMalloc(&neg.negInfo, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              return ACL_ERROR_INVALID_PARAM);
    const bool negPass = ExpectUnboundStreamReject(
        "aclsolverCpotrf",
        [&](aclsolverHandle_t bare)
        {
            return aclsolverCpotrf(bare, ACLSOLVER_FILL_MODE_UPPER, negN, (aclsolverFloatComplex*)neg.negA, negN,
                                   (aclsolverFloatComplex*)neg.negWorkspace, negN * negN, (int32_t*)neg.negInfo);
        });
    return negPass ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

namespace
{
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

bool ReadExactMatrixFile(const char* path, void* buffer, size_t expectedSize)
{
    size_t actualSize = 0;
    if (!ReadFile(path, actualSize, buffer, expectedSize) || actualSize != expectedSize)
    {
        LOG_PRINT("ReadFile %s failed or size mismatch (got %zu, expected %zu).\n", path, actualSize, expectedSize);
        return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv)
{
    int deviceId = 0;
    int N = 128;
    if ((argc > 1 && !ParseIntArg(argv[1], deviceId)) || (argc > 2 && !ParseIntArg(argv[2], N)))
    {
        LOG_PRINT("cpotrf_test requires valid integer arguments for deviceId and N.\n");
        return ACL_ERROR_INVALID_PARAM;
    }
    CHECK_RET(N > 0, LOG_PRINT("cpotrf_test requires N > 0, got %d.\n", N); return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(static_cast<uint64_t>(N) <=
                  std::numeric_limits<size_t>::max() / static_cast<uint64_t>(N) / (2U * sizeof(float)),
              LOG_PRINT("Matrix byte size overflows size_t for N=%d.\n", N);
              return ACL_ERROR_INVALID_PARAM);

    const size_t aMatrixFileSize = static_cast<size_t>(N) * static_cast<size_t>(N) * 2U * sizeof(float);
    bool aclInitialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    aclsolverHandle_t handle = nullptr;
    std::complex<float>* A = nullptr;
    auto cleanup = [&]() -> aclError
    {
        aclError firstErr = ACL_SUCCESS;
        auto recordErr = [&](aclError err)
        {
            if (err != ACL_SUCCESS && firstErr == ACL_SUCCESS)
            {
                firstErr = err;
            }
        };
        if (A != nullptr)
        {
            recordErr(aclrtFreeHost(A));
            A = nullptr;
        }
        if (stream != nullptr)
        {
            recordErr(aclrtDestroyStream(stream));
            stream = nullptr;
        }
        if (handle != nullptr)
        {
            recordErr(aclsolverDestroy(handle));
            handle = nullptr;
        }
        if (deviceSet)
        {
            recordErr(aclrtResetDevice(deviceId));
            deviceSet = false;
        }
        if (aclInitialized)
        {
            recordErr(aclFinalize());
            aclInitialized = false;
        }
        return firstErr;
    };

    aclError initRet = aclInit(nullptr);
    CHECK_RET(initRet == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", initRet); return initRet);
    aclInitialized = true;

    initRet = aclrtSetDevice(deviceId);
    CHECK_RET(initRet == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", initRet); cleanup();
              return initRet);
    deviceSet = true;

    initRet = aclrtCreateStream(&stream);
    CHECK_RET(initRet == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", initRet); cleanup();
              return initRet);

    initRet = aclsolverCreate(&handle);
    CHECK_RET(initRet == ACL_SUCCESS, LOG_PRINT("aclsolverCreate failed. ERROR: %d\n", initRet); cleanup();
              return initRet);

    initRet = aclsolverSetStream(handle, stream);
    CHECK_RET(initRet == ACL_SUCCESS, LOG_PRINT("aclsolverSetStream failed. ERROR: %d\n", initRet); cleanup();
              return initRet);

    initRet = aclrtMallocHost((void**)(&A), aMatrixFileSize);
    CHECK_RET(initRet == ACL_SUCCESS, LOG_PRINT("aclrtMallocHost A failed. ERROR: %d\n", initRet); cleanup();
              return initRet);
    CHECK_RET(ReadExactMatrixFile("./tests/cpotrf/assets/data/input/A_gm.bin", A, aMatrixFileSize), cleanup();
              return ACL_ERROR_INVALID_PARAM);

    auto negSpanRet = CheckUndersizedInfoSpan(handle);
    CHECK_RET(negSpanRet == ACL_SUCCESS, LOG_PRINT("undersized info span negative case failed: %d\n", negSpanRet);
              cleanup(); return negSpanRet);

    auto negGuardRet = CheckHandleStreamGuards();
    CHECK_RET(negGuardRet == ACL_SUCCESS, LOG_PRINT("handle/stream guard negative case failed: %d\n", negGuardRet);
              cleanup(); return negGuardRet);

    auto negUnboundCapiRet = CheckUnboundStreamGuardCapi();
    CHECK_RET(negUnboundCapiRet == ACL_SUCCESS,
              LOG_PRINT("unbound-stream C-ABI guard negative case failed: %d\n", negUnboundCapiRet);
              cleanup(); return negUnboundCapiRet);

    std::cout << "[Input] A:" << std::endl;
    PrintPartOfMatrix<float>((uint8_t*)A, N, 2 * N, 8, 8);

    int32_t infoVal = 0;
    int32_t* info = &infoVal;

    // Upper Cholesky
    auto ret = aclsolverCpotrf(handle, 'U', N, A, N, info);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverCpotrf (U) failed. ERROR: %d\n", ret); cleanup(); return ret);

    std::cout << "[Output] A (U):" << std::endl;
    PrintPartOfMatrix<float>((uint8_t*)A, N, 2 * N, 8, 8);

    CHECK_RET(WriteFile("./tests/cpotrf/assets/data/output/U_gm.bin", A, aMatrixFileSize),
              LOG_PRINT("WriteFile U_gm.bin failed.\n");
              cleanup(); return ACL_ERROR_INVALID_PARAM);

    // Re-read original matrix for lower factorization
    CHECK_RET(ReadExactMatrixFile("./tests/cpotrf/assets/data/input/A_gm.bin", A, aMatrixFileSize), cleanup();
              return ACL_ERROR_INVALID_PARAM);

    ret = aclsolverCpotrf(handle, 'L', N, A, N, info);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverCpotrf (L) failed. ERROR: %d\n", ret); cleanup(); return ret);

    std::cout << "[Output] A (L):" << std::endl;
    PrintPartOfMatrix<float>((uint8_t*)A, N, 2 * N, 8, 8);

    CHECK_RET(WriteFile("./tests/cpotrf/assets/data/output/L_gm.bin", A, aMatrixFileSize),
              LOG_PRINT("WriteFile L_gm.bin failed.\n");
              cleanup(); return ACL_ERROR_INVALID_PARAM);

    auto cleanupRet = cleanup();
    CHECK_RET(cleanupRet == ACL_SUCCESS, return cleanupRet);

    return 0;
}
