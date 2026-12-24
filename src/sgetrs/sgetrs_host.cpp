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
 * \file sgetrs_host.cpp
 * \brief
 */

#include <securec.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <vector>

#include "../utils/aicore_num.h"
#include "../utils/assert.h"
#include "../utils/getrs_defs.h"
#include "../utils/pivot_check.h"
#include "acl/acl.h"
#include "cann_ops_solver.h"
#include "sgetrs_launchers.hpp"
#include "tiling/platform/platform_ascendc.h"

#define GM_ADDR uint8_t *

// sgetrs 全部 host/device 缓冲；未申请的指针为空，ReleaseSgetrsBuffers 可安全跳过
struct SgetrsBuffers
{
    uint8_t *aHost = nullptr;        // 用户输入矩阵 A（host 侧首地址）
    uint8_t *aDevice = nullptr;      // 上载后的 A
    uint8_t *aDeviceWork = nullptr;  // A 的 pad 工作区
    uint8_t *wHost = nullptr;        // 行交换序列 ipiv（host 侧首地址）
    uint8_t *wDevice = nullptr;      // 上载后的 ipiv
    uint8_t *pDevice = nullptr;      // laswp 输出的排列表
    uint8_t *bHost = nullptr;        // 用户输入/输出矩阵 B（host 侧首地址）
    uint8_t *bDevice = nullptr;      // 上载后的 B
    uint8_t *bDeviceWork = nullptr;  // B 的 pad 工作区
};

// 释放所有已申请的 HBM 内存（原 cleanup lambda 提取）
static void ReleaseSgetrsBuffers(SgetrsBuffers &buf)
{
    if (buf.aDevice) aclrtFree(buf.aDevice);
    if (buf.aDeviceWork) aclrtFree(buf.aDeviceWork);
    if (buf.wDevice) aclrtFree(buf.wDevice);
    if (buf.pDevice) aclrtFree(buf.pDevice);
    if (buf.bDevice) aclrtFree(buf.bDevice);
    if (buf.bDeviceWork) aclrtFree(buf.bDeviceWork);
}

// 仅在原流确认完成后释放。查询失败或任务仍在执行时，按 #442 保留缓冲。
static void ReleaseSgetrsBuffersIfComplete(SgetrsBuffers &buf, aclrtStream stream)
{
    aclrtStreamStatus state = ACL_STREAM_STATUS_NOT_READY;
    if (aclrtStreamQuery(stream, &state) == ACL_SUCCESS && state == ACL_STREAM_STATUS_COMPLETE)
    {
        ReleaseSgetrsBuffers(buf);
    }
}

// 行宽对齐到 cache line；2 的幂次对齐值达到阈值时额外 pad 一个 cache line，提高访存效率
static int CalcPadStride(int x)
{
    int stride = (x + CACHE_LINE_SIZE_FP32 - 1) / CACHE_LINE_SIZE_FP32 * CACHE_LINE_SIZE_FP32;
    if ((stride & -stride) >= ADDITIONAL_PAD_SIZE) stride += CACHE_LINE_SIZE_FP32;
    return stride;
}

// A 上载并申请其 pad 工作区
static aclError AllocAndUploadA(SgetrsBuffers &buf, size_t aSize, size_t aWorkSize)
{
    CHECK_ACLRT(aclrtMalloc((void **)&buf.aDevice, aSize, ACL_MEM_MALLOC_HUGE_FIRST), ReleaseSgetrsBuffers(buf));
    CHECK_ACLRT(aclrtMemcpy(buf.aDevice, aSize, buf.aHost, aSize, ACL_MEMCPY_HOST_TO_DEVICE),
                ReleaseSgetrsBuffers(buf));
    CHECK_ACLRT(aclrtMalloc((void **)&buf.aDeviceWork, aWorkSize, ACL_MEM_MALLOC_HUGE_FIRST),
                ReleaseSgetrsBuffers(buf));
    return ACL_SUCCESS;
}

// 行交换序列上载，并把排列表初始化为 -1
static aclError AllocAndUploadPivots(SgetrsBuffers &buf, size_t wSize)
{
    CHECK_ACLRT(aclrtMalloc((void **)&buf.wDevice, wSize, ACL_MEM_MALLOC_HUGE_FIRST), ReleaseSgetrsBuffers(buf));
    CHECK_ACLRT(aclrtMalloc((void **)&buf.pDevice, wSize, ACL_MEM_MALLOC_HUGE_FIRST), ReleaseSgetrsBuffers(buf));
    CHECK_ACLRT(aclrtMemcpy(buf.wDevice, wSize, buf.wHost, wSize, ACL_MEMCPY_HOST_TO_DEVICE),
                ReleaseSgetrsBuffers(buf));
    CHECK_ACLRT(aclrtMemset(buf.pDevice, wSize, -1, wSize), ReleaseSgetrsBuffers(buf));
    return ACL_SUCCESS;
}

// B 上载并申请其 pad 工作区
static aclError AllocAndUploadB(SgetrsBuffers &buf, size_t bSize, size_t bWorkSize)
{
    CHECK_ACLRT(aclrtMalloc((void **)&buf.bDevice, bSize, ACL_MEM_MALLOC_HUGE_FIRST), ReleaseSgetrsBuffers(buf));
    CHECK_ACLRT(aclrtMemcpy(buf.bDevice, bSize, buf.bHost, bSize, ACL_MEMCPY_HOST_TO_DEVICE),
                ReleaseSgetrsBuffers(buf));
    CHECK_ACLRT(aclrtMalloc((void **)&buf.bDeviceWork, bWorkSize, ACL_MEM_MALLOC_HUGE_FIRST),
                ReleaseSgetrsBuffers(buf));
    return ACL_SUCCESS;
}

// 下发 kernel，等待完成后把结果按 ldb 行宽搬回 host
static aclError LaunchSgetrs(SgetrsBuffers &buf, int n, int nrhs, uint64_t trans, int64_t lda, int64_t ldb, int blockM,
                             uint32_t blockNum, aclrtStream stream)
{
    // 下发前清线程陈旧错误（issue #1580）：Peek 只读不清理，遗留错误不得误判本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    sgetrs_kernel_do(n, nrhs, trans, lda, ldb, blockM, buf.aDevice, buf.aDeviceWork, buf.wDevice, buf.pDevice,
                     buf.bDevice, buf.bDeviceWork, blockNum, stream);
    // Kernel launches are asynchronous; do not report success when enqueueing failed (issue #361)。
    // 下发失败时也要等原流同步成功才能释放缓冲（issue #350）。
    const aclError enqueueStatus = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    if (enqueueStatus != ACL_SUCCESS)
    {
        if (aclrtSynchronizeStream(stream) == ACL_SUCCESS)
        {
            ReleaseSgetrsBuffers(buf);
        }
        return enqueueStatus;
    }
    CHECK_ACLRT(aclrtSynchronizeStream(stream), ReleaseSgetrsBuffersIfComplete(buf, stream));
    size_t bSize = static_cast<size_t>(n) * static_cast<size_t>(ldb) * sizeof(float);
    CHECK_ACLRT(aclrtMemcpy(buf.bHost, bSize, buf.bDevice, bSize, ACL_MEMCPY_DEVICE_TO_HOST),
                ReleaseSgetrsBuffers(buf));
    return ACL_SUCCESS;
}

// 参数校验（口径与 aclsolverCgetrs 的 CheckCgetrsArgs 对齐，检视 #665 后为控制入口
// 圈复杂度抽出）：维度/步长契约、trans 枚举与 ipiv 内容校验，全部通过返回 ACL_SUCCESS
static aclError CheckSgetrsArgs(const uint64_t trans, const int64_t n, const int64_t nrhs, const int64_t lda,
                                const int64_t ldb, float *A, float *B, int32_t *ipiv, int32_t *info)
{
    // n > 8192 会使 kernel pad.hpp 中 linesPerIter = TILE_LENGTH / alignedN 变为 0 并除零（issue #265），
    // nrhs > 8192 会使 pad/restore 按 nrhs 行宽搬运超出 TILE_LENGTH 的 UB buffer（issue #266 检视），
    // 与 aclsolverSgetrf 的文档口径（valid range [1, 8192]）保持一致。
    // kernel 以 uint16_t 字节计数承载 DataCopyExtParams 行间隙，(lda - n) * 4 / (ldb - nrhs) * 4
    // 不得超过 65535，即行间隙元素数 <= 16383（issue #266）。
    SOLVER_ECHECK(n > 0 && n <= 8192 && nrhs > 0 && nrhs <= 8192 && lda >= n && ldb >= nrhs && A != nullptr &&
                      B != nullptr && ipiv != nullptr && info != nullptr && lda - n <= 16383 && ldb - nrhs <= 16383,
                  "aclsolverSgetrs invalid param: n, nrhs out of [1, 8192], n, nrhs, lda, ldb <= 0, lda < n, "
                  "ldb < nrhs, lda - n > 16383, ldb - nrhs > 16383, or A, B, ipiv, info is nullptr.",
                  ACL_ERROR_INVALID_PARAM);

    SOLVER_ECHECK(trans <= 1, "aclsolverSgetrs invalid param: trans must be 0 or 1.", ACL_ERROR_INVALID_PARAM);
    // A、B、ipiv、info 按契约是 Host 缓冲（cann_ops_solver.h），入口会在 Host 侧读取与回写；
    // 指向 Device 内存的指针不在库内解引用，直接按参数错误拒绝
    SOLVER_ECHECK(!HasDeviceBuffer(A, B, ipiv, info),
                  "aclsolverSgetrs invalid param: A, B, ipiv and info must be Host buffers.", ACL_ERROR_INVALID_PARAM);

    SOLVER_ECHECK(reinterpret_cast<uintptr_t>(info) % alignof(int32_t) == 0,
                  "aclsolverSgetrs invalid param: info is not aligned for int32_t.", ACL_ERROR_INVALID_PARAM);
    // ipiv 内容校验对齐 getri 链路防御口径（issue #299），实现见 utils/pivot_check.h
    if (!ValidatePivots(ipiv, n, info, "aclsolverSgetrs"))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

aclError aclsolverSgetrs(aclsolverHandle_t handle, const uint64_t trans, const int64_t n, const int64_t nrhs, float *A,
                         const int64_t lda, int32_t *ipiv, float *B, const int64_t ldb, int32_t *info)
{
    SOLVER_ECHECK(handle != nullptr, "aclsolverSgetrs invalid param: handle is nullptr.", ACL_ERROR_INVALID_PARAM);
    aclrtStream stream = nullptr;
    // GetStream 失败被吞时 stream 落 nullptr，kernel 同步静默改用默认流，破坏调用方
    // 流语义（issue #311）；这里校验返回值并透传底层错误码，对齐 cheevj GetCheevjStream
    // 的 #255 修复口径；空流守卫对齐 cgeqrf 家族双段校验口径（issue #810/#811），
    // 绑定空流或未绑定流的 handle 一律拒绝，不再静默改跑默认流；且须先于 CheckSgetrsArgs
    // 执行，避免空句柄/坏流时吞掉流错误码或由 ValidatePivots 误改写 *info（issue #1548）。
    const aclError streamRet = aclsolverGetStream(handle, &stream);
    SOLVER_ECHECK(streamRet == ACL_SUCCESS, "aclsolverSgetrs failed to get stream from handle.", streamRet);
    SOLVER_ECHECK(stream != nullptr, "aclsolverSgetrs invalid param: handle has no bound stream.",
                  ACL_ERROR_INVALID_PARAM);

    const aclError check = CheckSgetrsArgs(trans, n, nrhs, lda, ldb, A, B, ipiv, info);
    if (check != ACL_SUCCESS)
    {
        return check;
    }

    // 核数防护对齐 cgeqrf/cpotrf 家族口径（issue #362）：平台实例获取失败与核数为 0
    // 都以 0 返回，统一在下方 SOLVER_ECHECK 拦截，避免 blockDim=0 直接下发 kernel。
    uint32_t numBlocks = GetAiCoreNumOrZero();
    SOLVER_ECHECK(numBlocks > 0, "No available AIcore found on current device.", ACL_ERROR_RT_FEATURE_NOT_SUPPORT);

    int N = static_cast<int>(n);
    int NRHS = static_cast<int>(nrhs);
    int blockM = BLOCK_M;

    // A/B 侧 pad 后行宽（A 侧不含额外 pad，B 侧按 stride 规则可能追加一个 cache line）
    int resizedN = (N + CACHE_LINE_SIZE_FP32 - 1) / CACHE_LINE_SIZE_FP32 * CACHE_LINE_SIZE_FP32;
    int strideN = CalcPadStride(N);
    int strideNRHS = CalcPadStride(NRHS);

    SgetrsBuffers buf;
    buf.aHost = reinterpret_cast<uint8_t *>(A);
    buf.wHost = reinterpret_cast<uint8_t *>(ipiv);
    buf.bHost = reinterpret_cast<uint8_t *>(B);
    // Helpers own failure cleanup, including retention when stream completion is unknown.
    // The caller releases buffers only after all helpers have succeeded.
    const size_t aBytes = static_cast<size_t>(N) * static_cast<size_t>(lda) * sizeof(float);
    const size_t aWorkBytes = static_cast<size_t>(resizedN) * static_cast<size_t>(strideN) * sizeof(float);
    const size_t bBytes = static_cast<size_t>(N) * static_cast<size_t>(ldb) * sizeof(float);
    const size_t bWorkBytes = static_cast<size_t>(resizedN) * static_cast<size_t>(strideNRHS) * sizeof(float);
    CHECK_ACLRT(AllocAndUploadA(buf, aBytes, aWorkBytes), ((void)0));
    CHECK_ACLRT(AllocAndUploadPivots(buf, static_cast<size_t>(N) * sizeof(int)), ((void)0));
    CHECK_ACLRT(AllocAndUploadB(buf, bBytes, bWorkBytes), ((void)0));
    CHECK_ACLRT(LaunchSgetrs(buf, N, NRHS, trans, lda, ldb, blockM, numBlocks, stream), ((void)0));

    ReleaseSgetrsBuffers(buf);

    *info = 0;

    return ACL_SUCCESS;
}
