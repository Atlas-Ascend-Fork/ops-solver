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
#include <chrono>
#include <cmath>
#include <cstdint>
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

bool ParseOptions(int argc, char **argv, int &deviceId, int &M, int &N, char &uplo)
{
    deviceId = (argc > 1) ? std::atoi(argv[1]) : 0;
    M = (argc > 2) ? std::atoi(argv[2]) : 255;
    N = (argc > 3) ? std::atoi(argv[3]) : 255;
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

int main(int argc, char **argv)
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

    const size_t expectedMatrixFileSize = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    size_t aMatrixFileSize = expectedMatrixFileSize;

    float *A;
    CHECK_ACL(aclrtMallocHost((void **)(&A), aMatrixFileSize));
    if (!ReadFile("./test/spotrf/data/input/A_gm.bin", aMatrixFileSize, A, aMatrixFileSize) ||
        aMatrixFileSize != expectedMatrixFileSize)
    {
        LOG_PRINT("Failed to read complete spotrf input.\n");
        (void)aclrtFreeHost(A);
        CleanupResources(stream, handle, deviceId);
        return 1;
    }

    std::cout << "[Input] A:" << std::endl;
    PrintPartOfMatrix<float>((uint8_t *)A, M, N, 8, 8);

    int32_t infoVal = 0;
    int32_t *info = &infoVal;

    auto ret = aclsolverSpotrf(handle, uplo, M, N, A, N, info);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverSpotrf failed. ERROR: %d\n", ret); (void)aclrtFreeHost(A);
              CleanupResources(stream, handle, deviceId); return ret);

    PrintPartOfMatrix<float>((uint8_t *)A, M, N, 8, 8);

    if (!WriteFile("./test/spotrf/data/output/A_gm.bin", A, aMatrixFileSize))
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
