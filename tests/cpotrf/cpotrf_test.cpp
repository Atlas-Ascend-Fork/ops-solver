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

bool ParseArgs(int argc, char** argv, bool& perf, int& deviceId, int& N)
{
    perf = argc > 1 && std::string(argv[1]) == "perf";
    const int argBase = perf ? 1 : 0;
    if ((argc > argBase + 1 && !ParseIntArg(argv[argBase + 1], deviceId)) ||
        (argc > argBase + 2 && !ParseIntArg(argv[argBase + 2], N)) || argc > argBase + 3)
    {
        LOG_PRINT("cpotrf_test requires valid integer arguments: [perf] [deviceId] [N].\n");
        return false;
    }
    return true;
}

// 运行期资源状态（CodeCheck 超大函数整改）：main 内的初始化/清理 lambda 收敛到结构方法，
// 保持原有释放顺序与首错返回语义。
struct CpotrfRuntime
{
    int deviceId = 0;
    bool aclInitialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    aclsolverHandle_t handle = nullptr;
    std::complex<float>* A = nullptr;

    aclError Cleanup()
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
    }

    aclError Fail(aclError ret, const char* action)
    {
        LOG_PRINT("%s failed. ERROR: %d\n", action, ret);
        (void)Cleanup();
        return ret;
    }

    aclError Init()
    {
        aclError ret = aclInit(nullptr);
        if (ret != ACL_SUCCESS)
        {
            LOG_PRINT("aclInit failed. ERROR: %d\n", ret);
            return ret;
        }
        aclInitialized = true;
        if ((ret = aclrtSetDevice(deviceId)) != ACL_SUCCESS)
        {
            return Fail(ret, "aclrtSetDevice");
        }
        deviceSet = true;
        if ((ret = aclrtCreateStream(&stream)) != ACL_SUCCESS)
        {
            return Fail(ret, "aclrtCreateStream");
        }
        if ((ret = aclsolverCreate(&handle)) != ACL_SUCCESS)
        {
            return Fail(ret, "aclsolverCreate");
        }
        if ((ret = aclsolverSetStream(handle, stream)) != ACL_SUCCESS)
        {
            return Fail(ret, "aclsolverSetStream");
        }
        return ACL_SUCCESS;
    }

    aclError AllocAndLoad(size_t bytes)
    {
        aclError ret = aclrtMallocHost((void**)(&A), bytes);
        if (ret != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtMallocHost A failed. ERROR: %d\n", ret);
            return ret;
        }
        if (!ReadExactMatrixFile("./tests/cpotrf/assets/data/input/A_gm.bin", A, bytes))
        {
            return ACL_ERROR_INVALID_PARAM;
        }
        return ACL_SUCCESS;
    }
};

// 性能模式（issue #1398）：固定 UPLO=U，每轮从原始输入恢复 A 后调用并同步，
// 输出 [PERF] op=cpotrf ... min/avg 墙钟耗时；失败以标志位返回，不抛出异常。
aclError RunPerf(CpotrfRuntime& rt, int N, size_t aMatrixFileSize)
{
    const size_t aElements = aMatrixFileSize / sizeof(std::complex<float>);
    std::vector<std::complex<float>> pristine(rt.A, rt.A + aElements);
    bool perfOk = true;
    SolverPerf::Measure("op=cpotrf n=" + std::to_string(N) + " uplo=U",
                        [&]()
                        {
                            std::copy(pristine.begin(), pristine.end(), rt.A);
                            int32_t perfInfo = 0;
                            const auto perfRet = aclsolverCpotrf(rt.handle, 'U', N, rt.A, N, &perfInfo);
                            if (perfRet != ACL_SUCCESS || aclrtSynchronizeStream(rt.stream) != ACL_SUCCESS)
                            {
                                perfOk = false;
                            }
                        });
    const auto cleanupRet = rt.Cleanup();
    if (!perfOk)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    return cleanupRet;
}

aclError RunNegativeCases(aclsolverHandle_t handle)
{
    auto ret = CheckUndersizedInfoSpan(handle);
    if (ret != ACL_SUCCESS)
    {
        LOG_PRINT("undersized info span negative case failed: %d\n", ret);
        return ret;
    }
    ret = CheckHandleStreamGuards();
    if (ret != ACL_SUCCESS)
    {
        LOG_PRINT("handle/stream guard negative case failed: %d\n", ret);
        return ret;
    }
    ret = CheckUnboundStreamGuardCapi();
    if (ret != ACL_SUCCESS)
    {
        LOG_PRINT("unbound-stream C-ABI guard negative case failed: %d\n", ret);
        return ret;
    }
    return ACL_SUCCESS;
}

aclError RunFactorizations(CpotrfRuntime& rt, int N, size_t aMatrixFileSize)
{
    std::cout << "[Input] A:" << std::endl;
    PrintPartOfMatrix<float>((uint8_t*)rt.A, N, 2 * N, 8, 8);

    int32_t infoVal = 0;
    int32_t* info = &infoVal;

    // Upper Cholesky
    infoVal = 0;
    auto ret = aclsolverCpotrf(rt.handle, 'U', N, rt.A, N, info);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverCpotrf (U) failed. ERROR: %d\n", ret); return ret);
    CHECK_RET(infoVal == 0, LOG_PRINT("aclsolverCpotrf (U) failed. info: %d\n", infoVal);
              return ACL_ERROR_INVALID_PARAM);

    std::cout << "[Output] A (U):" << std::endl;
    PrintPartOfMatrix<float>((uint8_t*)rt.A, N, 2 * N, 8, 8);

    CHECK_RET(WriteFile("./tests/cpotrf/assets/data/output/U_gm.bin", rt.A, aMatrixFileSize),
              LOG_PRINT("WriteFile U_gm.bin failed.\n");
              return ACL_ERROR_INVALID_PARAM);

    // Re-read original matrix for lower factorization
    CHECK_RET(ReadExactMatrixFile("./tests/cpotrf/assets/data/input/A_gm.bin", rt.A, aMatrixFileSize),
              return ACL_ERROR_INVALID_PARAM);

    infoVal = 0;
    ret = aclsolverCpotrf(rt.handle, 'L', N, rt.A, N, info);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverCpotrf (L) failed. ERROR: %d\n", ret); return ret);
    CHECK_RET(infoVal == 0, LOG_PRINT("aclsolverCpotrf (L) failed. info: %d\n", infoVal);
              return ACL_ERROR_INVALID_PARAM);

    std::cout << "[Output] A (L):" << std::endl;
    PrintPartOfMatrix<float>((uint8_t*)rt.A, N, 2 * N, 8, 8);

    CHECK_RET(WriteFile("./tests/cpotrf/assets/data/output/L_gm.bin", rt.A, aMatrixFileSize),
              LOG_PRINT("WriteFile L_gm.bin failed.\n");
              return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}
}  // namespace

int main(int argc, char** argv)
{
    bool perf = false;
    int deviceId = 0;
    int N = 128;
    if (!ParseArgs(argc, argv, perf, deviceId, N))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    CHECK_RET(deviceId >= 0, LOG_PRINT("cpotrf_test requires deviceId >= 0, got %d.\n", deviceId);
              return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(N > 0, LOG_PRINT("cpotrf_test requires N > 0, got %d.\n", N); return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(static_cast<size_t>(N) <= std::numeric_limits<size_t>::max() / static_cast<size_t>(N) /
                                            (static_cast<size_t>(2) * sizeof(float)),
              LOG_PRINT("Matrix byte size overflows size_t for N=%d.\n", N);
              return ACL_ERROR_INVALID_PARAM);

    const size_t aMatrixFileSize =
        static_cast<size_t>(N) * static_cast<size_t>(N) * static_cast<size_t>(2) * sizeof(float);
    CpotrfRuntime rt;
    rt.deviceId = deviceId;
    aclError initRet = rt.Init();
    CHECK_RET(initRet == ACL_SUCCESS, return initRet);
    initRet = rt.AllocAndLoad(aMatrixFileSize);
    CHECK_RET(initRet == ACL_SUCCESS, rt.Cleanup(); return initRet);

    if (perf)
    {
        return RunPerf(rt, N, aMatrixFileSize);
    }

    auto negRet = RunNegativeCases(rt.handle);
    CHECK_RET(negRet == ACL_SUCCESS, rt.Cleanup(); return negRet);

    auto ret = RunFactorizations(rt, N, aMatrixFileSize);
    CHECK_RET(ret == ACL_SUCCESS, rt.Cleanup(); return ret);

    auto cleanupRet = rt.Cleanup();
    CHECK_RET(cleanupRet == ACL_SUCCESS, return cleanupRet);

    return 0;
}
