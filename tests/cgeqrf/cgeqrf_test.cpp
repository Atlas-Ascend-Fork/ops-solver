/*
 * PACO GEQRF — An I/O-Efficient Parallel QR Factorization for Heterogeneous Architectures
 *
 * Copyright (c) 2026 Shina Guo <fs20091003@163.com>, Yuan Tang <yuantang@fudan.edu.cn>
 * All rights reserved.
 *
 * This software is dual-licensed:
 *   1) Community license: use, modify, and redistribute freely under the
 *      GNU General Public License v3 or later (GPL-3.0-or-later);
 *   2) Commercial license: for closed-source or commercial use / redistribution,
 *      contact the copyright holder for a separate license.
 * You may choose either. Default terms are GPL-3.0-or-later.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This program is free software: you may redistribute it and/or modify it under
 * the terms of the GPL. It is distributed "as is", without warranty.
 * See COPYING-PACO (full GPL) and LICENSE-PACO (dual licensing notice) at the repo root.
 * Commercial licensing contact: yuantang@fudan.edu.cn
 *
 * -------------------------------------------------------------------------
 * 中文版 (Chinese):
 *
 * PACO GEQRF — An I/O-Efficient Parallel QR Factorization for Heterogeneous Architectures
 *
 * 本软件采用双重许可（dual licensing）：
 *   1) 社区许可：依据 GNU 通用公共许可证第 3 版或（你选择的）更新版本
 *      （GPL-3.0-or-later）自由使用、修改与再分发；
 *   2) 商业许可：闭源商用 / 再分发请与版权人联系获取单独授权。
 * 二者任选其一。默认条款以 GPL-3.0-or-later 为准。
 *
 * 本程序是自由软件，你可依 GPL 条款重新发布或修改；基于“原样”提供，无担保。
 * 详情见仓库根目录 COPYING-PACO（GPL 全文）与 LICENSE-PACO（双重许可说明）。
 * 商业授权联系：yuantang@fudan.edu.cn
 */

/*!
 * \file cgeqrf_test.cpp
 * \brief
 */

#include <algorithm>
#include <cerrno>
#include <climits>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "../utils/test_utils.h"
#include "acl/acl.h"
#include "cann_ops_solver.h"

typedef std::complex<float> complex64;

namespace
{
// 按列主序打印矩阵左上角 (printRows x printCols) 的复元素块，rows 为存储前导维。
void PrintPartOfComplexMatrix(const complex64* data, int rows, int cols, int printRows, int printCols)
{
    int numRows = std::min(rows, printRows);
    int numCols = std::min(cols, printCols);
    std::cout << std::fixed << std::setprecision(4);
    for (int i = 0; i < numRows; ++i)
    {
        for (int j = 0; j < numCols; ++j)
        {
            std::cout << data[i + j * rows] << " ";
        }
        std::cout << std::endl;
    }
}

// 打印复向量前 min(count, 8) 个元素。
void PrintPartialVector(const complex64* data, int count)
{
    int numElems = std::min(count, 8);
    std::cout << std::fixed << std::setprecision(4);
    for (int i = 0; i < numElems; ++i)
    {
        std::cout << data[i] << " ";
    }
    std::cout << std::endl;
}

struct CgeqrfAclContext
{
    int deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    aclsolverHandle_t handle = nullptr;
    complex64* aHost = nullptr;
    complex64* tauHost = nullptr;

    static void RecordFirstError(aclError& firstErr, aclError err)
    {
        if (firstErr == ACL_SUCCESS && err != ACL_SUCCESS)
        {
            firstErr = err;
        }
    }

    aclError Cleanup()
    {
        aclError firstErr = ACL_SUCCESS;
        if (aHost != nullptr)
        {
            RecordFirstError(firstErr, aclrtFreeHost(aHost));
            aHost = nullptr;
        }
        if (tauHost != nullptr)
        {
            RecordFirstError(firstErr, aclrtFreeHost(tauHost));
            tauHost = nullptr;
        }
        if (handle != nullptr)
        {
            RecordFirstError(firstErr, static_cast<aclError>(aclsolverDestroy(handle)));
            handle = nullptr;
        }
        if (stream != nullptr)
        {
            RecordFirstError(firstErr, aclrtDestroyStream(stream));
            stream = nullptr;
        }
        if (deviceSet)
        {
            RecordFirstError(firstErr, aclrtResetDevice(deviceId));
            deviceSet = false;
        }
        if (initialized)
        {
            RecordFirstError(firstErr, aclFinalize());
            initialized = false;
        }
        return firstErr;
    }

    aclError Init(int devId)
    {
        deviceId = devId;
        aclError err = aclInit(nullptr);
        if (err != ACL_SUCCESS)
        {
            return err;
        }
        initialized = true;
        err = aclrtSetDevice(deviceId);
        if (err == ACL_SUCCESS)
        {
            deviceSet = true;
            err = aclrtCreateStream(&stream);
        }
        if (err == ACL_SUCCESS)
        {
            err = static_cast<aclError>(aclsolverCreate(&handle));
        }
        if (err == ACL_SUCCESS)
        {
            err = static_cast<aclError>(aclsolverSetStream(handle, stream));
        }
        if (err != ACL_SUCCESS)
        {
            (void)Cleanup();
        }
        return err;
    }
};

int RunNegativeCases(int deviceId)
{
    // 负向用例（issue #609/#610）：超出 A2/A3 内核 int32 安全域的组合须在 host 入口
    // 被 ACL_ERROR_INVALID_PARAM 确定性拒绝；入口守卫先于任何分配与读写，
    // 传入占位指针即可验证，不产生设备侧行为。
    std::cout << "negative case: align128(m) * align128(n) > INT32_MAX" << std::endl;
    CgeqrfAclContext ctx;
    CHECK_ACL(ctx.Init(deviceId));

    complex64 dummy = {};
    int32_t negInfo = 0;
    auto ret1 = aclsolverCgeqrf(ctx.handle, static_cast<int64_t>(1) << 24, 128, &dummy, static_cast<int64_t>(1) << 24,
                                &dummy, &negInfo);
    std::cout << "m=2^24, n=128 -> ret=" << ret1 << std::endl;
    auto ret2 = aclsolverCgeqrf(ctx.handle, INT32_MAX, 1, &dummy, INT32_MAX, &dummy, &negInfo);
    std::cout << "m=INT32_MAX, n=1 -> ret=" << ret2 << std::endl;
    auto ret3 = aclsolverCgeqrf(ctx.handle, 128, INT32_MAX, &dummy, 128, &dummy, &negInfo);
    std::cout << "m=128, n=INT32_MAX -> ret=" << ret3 << std::endl;

    bool negPass =
        (ret1 == ACL_ERROR_INVALID_PARAM) && (ret2 == ACL_ERROR_INVALID_PARAM) && (ret3 == ACL_ERROR_INVALID_PARAM);
    std::cout << (negPass ? "[Success] negative cases rejected as expected." : "[Failed] negative cases not rejected.")
              << std::endl;

    // 负向用例（issue #897）：C-ABI（950 复数 QR 族）未绑定流的 handle 须被
    // ComplexQrRun 的空流守卫拒绝。守卫语义仅在 Ascend950 上可观测（其余 SoC 该
    // 入口按 unsupported ABI 先返回 ARCH_MISMATCH，早于守卫），其余 SoC 跳过。
    const char* socName = aclrtGetSocName();
    if (socName != nullptr && std::strncmp(socName, "Ascend950", 9) == 0)
    {
        const bool capiPass = ExpectUnboundStreamReject(
            "aclsolverCgeqrf", [&](aclsolverHandle_t bare)
            { return aclsolverCgeqrf(bare, 0, 0, nullptr, 0, nullptr, nullptr, 0, nullptr); });
        negPass = negPass && capiPass;
    }
    else
    {
        std::cout << "cgeqrf C-ABI unbound-stream guard case skipped on " << (socName == nullptr ? "unknown" : socName)
                  << std::endl;
    }

    CHECK_ACL(ctx.Cleanup());
    return negPass ? 0 : 1;
}

// 声明式冒烟套件（st/cases.json）的输入/输出文件按行主序落盘，而 aclsolverCgeqrf
// 的 Host 接口按列主序（A[row + column * rows]）消费，故读写两向各做一次转置。
// 读入时按 (M, N) 行主序转列主序，写出时按 (N, M) 列主序转回行主序。
void TransposeBetweenStorageOrders(const complex64* source, complex64* target, int rows, int cols)
{
    for (int row = 0; row < rows; ++row)
    {
        for (int col = 0; col < cols; ++col)
        {
            target[static_cast<size_t>(col) * rows + row] = source[static_cast<size_t>(row) * cols + col];
        }
    }
}

bool ComputeMatrixBytes(int rows, int cols, size_t& outBytes)
{
    if (rows <= 0 || cols <= 0)
    {
        return false;
    }
    const size_t maxElems = std::numeric_limits<size_t>::max() / sizeof(complex64);
    const size_t r = static_cast<size_t>(rows);
    const size_t c = static_cast<size_t>(cols);
    if (r > maxElems / c)
    {
        return false;
    }
    outBytes = r * c * sizeof(complex64);
    return true;
}

int RunPositiveCase(int deviceId, int M, int N, size_t aMatrixFileSize)
{
    int minMN = std::min(M, N);
    size_t tauFileSize = static_cast<size_t>(minMN) * sizeof(complex64);
    std::cout << "deviceId = " << deviceId << ", M = " << M << ", N = " << N << std::endl;

    CgeqrfAclContext ctx;
    CHECK_ACL(ctx.Init(deviceId));

    aclError mallocRet = aclrtMallocHost(reinterpret_cast<void**>(&ctx.aHost), aMatrixFileSize);
    CHECK_RET(mallocRet == ACL_SUCCESS, LOG_PRINT("aclrtMallocHost A failed. ERROR: %d\n", mallocRet);
              (void)ctx.Cleanup(); return mallocRet);
    // 声明式冒烟套件（st/cases.json）把输入按行主序写到 assets/data/input/，而本
    // 接口按列主序消费，因此先按文件顺序读回再转置到 ctx.aHost。
    size_t actualMatrixFileSize = 0;
    std::vector<complex64> rowMajor(aMatrixFileSize / sizeof(complex64));
    CHECK_RET(
        ReadFile("./tests/cgeqrf/assets/data/input/A_gm.bin", actualMatrixFileSize, rowMajor.data(), aMatrixFileSize) &&
            actualMatrixFileSize == aMatrixFileSize,
        LOG_PRINT("ReadFile A_gm.bin failed.\n");
        (void)ctx.Cleanup(); return ACL_ERROR_INVALID_PARAM);
    TransposeBetweenStorageOrders(rowMajor.data(), ctx.aHost, M, N);

    std::cout << "[Input] A:" << std::endl;
    PrintPartOfComplexMatrix(ctx.aHost, M, N, 8, 8);

    mallocRet = aclrtMallocHost(reinterpret_cast<void**>(&ctx.tauHost), tauFileSize);
    CHECK_RET(mallocRet == ACL_SUCCESS, LOG_PRINT("aclrtMallocHost tau failed. ERROR: %d\n", mallocRet);
              (void)ctx.Cleanup(); return mallocRet);

    int32_t infoVal = 0;
    auto ret = aclsolverCgeqrf(ctx.handle, M, N, ctx.aHost, M, ctx.tauHost, &infoVal);
    CHECK_RET(ret == ACL_SUCCESS && infoVal == 0,
              LOG_PRINT("aclsolverCgeqrf failed. ERROR: %d, info: %d\n", ret, infoVal);
              (void)ctx.Cleanup(); return (ret != ACL_SUCCESS) ? ret : ACL_ERROR_INVALID_PARAM);

    std::cout << "[Output] A (QR):" << std::endl;
    PrintPartOfComplexMatrix(ctx.aHost, M, N, 8, 8);
    std::cout << "[Output] tau:" << std::endl;
    PrintPartialVector(ctx.tauHost, minMN);

    // 输出同样以行主序落盘，供 tests/common/solver_smoke/compare.qr_residual 读回。
    std::vector<complex64> packed(rowMajor.size());
    TransposeBetweenStorageOrders(ctx.aHost, packed.data(), N, M);
    CHECK_RET(WriteFile("./tests/cgeqrf/assets/data/output/R_gm.bin", packed.data(), aMatrixFileSize),
              LOG_PRINT("WriteFile R_gm.bin failed.\n");
              (void)ctx.Cleanup(); return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(WriteFile("./tests/cgeqrf/assets/data/output/tau.bin", ctx.tauHost, tauFileSize),
              LOG_PRINT("WriteFile tau.bin failed.\n");
              (void)ctx.Cleanup(); return ACL_ERROR_INVALID_PARAM);

    aclError cleanupRet = ctx.Cleanup();
    CHECK_RET(cleanupRet == ACL_SUCCESS, return cleanupRet);
    return 0;
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc > 4)
    {
        LOG_PRINT("Too many arguments.\n");
        return ACL_ERROR_INVALID_PARAM;
    }
    int deviceId = 0;
    int M = 1024;
    if ((argc > 1 && !ParseIntArg(argv[1], deviceId)) || deviceId < 0)
    {
        LOG_PRINT("Invalid deviceId.\n");
        return ACL_ERROR_INVALID_PARAM;
    }
    bool negCase = (argc > 3 && std::string(argv[3]) == "neg");
    if (negCase)
    {
        return RunNegativeCases(deviceId);
    }

    int N = 256;
    if ((argc > 2 && !ParseIntArg(argv[2], M)) || (argc > 3 && !ParseIntArg(argv[3], N)))
    {
        LOG_PRINT("Invalid integer argument for M or N.\n");
        return ACL_ERROR_INVALID_PARAM;
    }
    size_t aMatrixFileSize = 0;
    if (!ComputeMatrixBytes(M, N, aMatrixFileSize))
    {
        LOG_PRINT("Invalid or overflowing M, N. M = %d, N = %d\n", M, N);
        return ACL_ERROR_INVALID_PARAM;
    }

    return RunPositiveCase(deviceId, M, N, aMatrixFileSize);
}
