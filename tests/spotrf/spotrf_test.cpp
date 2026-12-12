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
#include <cassert>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

#include "../utils/test_utils.h"
#include "acl/acl.h"
#include "cann_ops_solver.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"
using namespace std::chrono;
using namespace std;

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
}  // namespace

bool ParseOptions(int argc, char** argv, int& deviceId, int& M, int& N, char& uplo)
{
    deviceId = 0;
    M = 255;
    N = 255;
    if ((argc > 1 && !ParseIntArg(argv[1], deviceId)) || (argc > 2 && !ParseIntArg(argv[2], M)) ||
        (argc > 3 && !ParseIntArg(argv[3], N)))
    {
        std::cerr << "Error: Invalid integer argument." << std::endl;
        return false;
    }
    uplo = (argc > 4) ? argv[4][0] : 'L';
    // 输入合法性检查
    if (deviceId < 0 || deviceId > 8192 || M < 1 || M > 8192 || N < 1 || N > 8192 || M != N ||
        (uplo != 'L' && uplo != 'U'))
    {
        std::cerr << "Error: Invalid input. deviceId: 0-8192, M=N: 1-8192, uplo: 'L' or 'U'" << std::endl;
        return false;
    }
    return true;
}

void CleanupResources(aclrtStream stream, aclsolverHandle_t handle, int deviceId)
{
    (void)aclrtDestroyStream(stream);
    (void)aclsolverDestroy(handle);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
}

// 负向用例（issue #810/#811）：nullptr handle 与未绑定流的 handle 必须在 host 入口
// 被确定性拒绝，不再静默改跑默认流；入口守卫先于任何设备侧动作，传入占位 host
// 参数即可验证守卫本身，不产生设备侧行为。复用主流程的 acl 上下文，对齐 cpotrf
// 负向用例（CheckUndersizedInfoSpan）的无条件执行口径；公共骨架收敛至
// test_utils.h 的 CheckHandleStreamGuardsCommon（检视 #665）。
aclError CheckHandleStreamGuards(void)
{
    constexpr int64_t negN = 4;
    float aNeg[negN * negN] = {};
    int32_t infoNeg = 0;

    auto nullCall = [&] { return aclsolverSpotrf(nullptr, 'L', negN, negN, aNeg, negN, &infoNeg); };
    auto unboundCall = [&](aclsolverHandle_t handle)
    { return aclsolverSpotrf(handle, 'L', negN, negN, aNeg, negN, &infoNeg); };
    return CheckHandleStreamGuardsCommon(nullCall, unboundCall);
}

// 负向用例（issue #897）：C-ABI（950 实数 Cholesky 族）未绑定流的 handle 须被入口
// GuardStream 以 INVALID_VALUE 拒绝，不再静默改跑默认流。守卫位于参数校验之前，
// 占位实参即可直达；守卫语义仅在 Ascend950 上可观测（其余 SoC 该入口按 unsupported
// ABI 先返回 ARCH_MISMATCH，早于守卫），其余 SoC 跳过。
aclError CheckUnboundStreamGuardCapi(void)
{
    const char* socName = aclrtGetSocName();
    if (socName == nullptr || std::strncmp(socName, "Ascend950", 9) != 0)
    {
        LOG_PRINT("spotrf C-ABI unbound-stream guard case skipped on %s.\n", socName == nullptr ? "unknown" : socName);
        return ACL_SUCCESS;
    }
    const bool negPass = ExpectUnboundStreamReject(
        "aclsolverSpotrf", [&](aclsolverHandle_t bare)
        { return aclsolverSpotrf(bare, ACLSOLVER_FILL_MODE_LOWER, 4, nullptr, 4, nullptr, 0, nullptr); });
    return negPass ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

// 负向守卫用例执行（!750 nbnc 整改）：两类空流/句柄守卫断言统一在此执行，失败时
// 清理资源并透传首个错误码，成功返回 ACL_SUCCESS。
aclError RunGuardNegCases(aclrtStream stream, aclsolverHandle_t handle, int deviceId)
{
    auto negGuardRet = CheckHandleStreamGuards();
    CHECK_RET(negGuardRet == ACL_SUCCESS, CleanupResources(stream, handle, deviceId); return negGuardRet);
    auto negUnboundCapiRet = CheckUnboundStreamGuardCapi();
    CHECK_RET(negUnboundCapiRet == ACL_SUCCESS, CleanupResources(stream, handle, deviceId); return negUnboundCapiRet);
    return ACL_SUCCESS;
}

// 主流程输入装载（!750 nbnc 整改）：Host 缓冲分配、输入读取与完整规模校验收敛至此；
// 失败路径统一释放并清理，返回非零错误码交由 main 直接退出。
aclError LoadSpotrfInput(float** a, size_t* aMatrixFileSize, size_t expectedMatrixFileSize, aclrtStream stream,
                         aclsolverHandle_t handle, int deviceId)
{
    const aclError allocRet = aclrtMallocHost(reinterpret_cast<void**>(a), *aMatrixFileSize);
    if (allocRet != ACL_SUCCESS)
    {
        LOG_PRINT("Failed to allocate host memory for spotrf input (err=%d).\n", static_cast<int>(allocRet));
        CleanupResources(stream, handle, deviceId);
        return allocRet;
    }
    if (!ReadFile("./tests/spotrf/assets/data/input/A_gm.bin", *aMatrixFileSize, *a, *aMatrixFileSize) ||
        *aMatrixFileSize != expectedMatrixFileSize)
    {
        LOG_PRINT("Failed to read complete spotrf input.\n");
        (void)aclrtFreeHost(*a);
        *a = nullptr;
        CleanupResources(stream, handle, deviceId);
        return 1;
    }
    return ACL_SUCCESS;
}

int main(int argc, char** argv)
{
    int deviceId, M, N;
    char uplo;
    if (!ParseOptions(argc, argv, deviceId, M, N, uplo))
    {
        return 1;
    }

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    aclsolverHandle_t handle = nullptr;
    CHECK_ACL(aclsolverCreate(&handle));
    CHECK_ACL(aclsolverSetStream(handle, stream));

    const aclError negRet = RunGuardNegCases(stream, handle, deviceId);
    CHECK_RET(negRet == ACL_SUCCESS, return negRet);

    const size_t expectedMatrixFileSize = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    size_t aMatrixFileSize = expectedMatrixFileSize;

    float* A = nullptr;
    const aclError loadRet = LoadSpotrfInput(&A, &aMatrixFileSize, expectedMatrixFileSize, stream, handle, deviceId);
    CHECK_RET(loadRet == ACL_SUCCESS, return loadRet);

    std::cout << "[Input] A:" << std::endl;
    PrintPartOfMatrix<float>((uint8_t*)A, M, N, 8, 8);

    int32_t infoVal = 0;
    int32_t* info = &infoVal;

    auto ret = aclsolverSpotrf(handle, uplo, M, N, A, N, info);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverSpotrf failed. ERROR: %d\n", ret); (void)aclrtFreeHost(A);
              CleanupResources(stream, handle, deviceId); return ret);

    PrintPartOfMatrix<float>((uint8_t*)A, M, N, 8, 8);

    if (!WriteFile("./tests/spotrf/assets/data/output/A_gm.bin", A, aMatrixFileSize))
    {
        LOG_PRINT("Failed to write spotrf output.\n");
        (void)aclrtFreeHost(A);
        CleanupResources(stream, handle, deviceId);
        return 1;
    }

    CHECK_ACL(aclrtFreeHost(A));

    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclsolverDestroy(handle));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
