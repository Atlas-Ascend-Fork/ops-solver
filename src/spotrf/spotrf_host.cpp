/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <securec.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

#include "../utils/aicore_num.h"
#include "../utils/assert.h"
#include "../utils/free_reset.h"
#include "../utils/pivot_check.h"
#include "../utils/potrf_gemm_work.h"
#include "acl/acl.h"
#include "cann_ops_solver.h"
#include "kernel_tiling/kernel_tiling.h"
#include "spotrf_launchers.hpp"

#define GM_ADDR uint8_t *

using namespace std::chrono;
using namespace std;

constexpr int BLOCKDIM_MAX = 20;

namespace
{
void GenerateGather(int blockM, int blockN, uint8_t *gatherBuf)
{
    auto buf = reinterpret_cast<uint32_t *>(gatherBuf);
    int idx = 0;
    for (int i = 0; i < blockM; ++i)      // 64
        for (int j = 0; j < blockN; ++j)  // 128
            buf[idx++] = (j * blockM + i) * 4;
}
}  // namespace
// 计算各对角块行 i 的 GEMM 配额 b[i] 与归一化工作量 workload[i]（原步骤 1/2 提取）
static void FillWorkQuota(int n, int blockNum, std::vector<int> &b, std::vector<int> &workload)
{
    const int len = n - 2;
    b.assign(len, 0);
    workload.assign(len, 0);
    int total = 0;
    int denominator = blockNum;
    // b[i] = ceil((n - i) / (2p))，这里 i 从 2 到 n-1
    for (int i = 1; i <= n - 2; ++i)
    {
        int numerator = n - i;
        // 向上取整
        int val = (numerator + denominator - 1) / denominator + 1;
        b[i - 1] = val;
        total += val;
    }
    if (total <= 0)
    {
        return;
    }
    for (int i = 1; i <= len; ++i)
    {
        const int64_t num = static_cast<int64_t>(b[i - 1]) * n * (n - 1) * (n - 2);
        const int64_t denom = 6LL * total;
        workload[i - 1] = static_cast<int>((num + denom - 1) / denom);
    }
}

// 写入一条 GEMM 分块的 a/b/c 偏移表；原三处逐行重复循环的合并体（CodeCheck 重复代码整改）
static void EmitGemmTile(uint32_t *aOffset, uint32_t *bOffset, uint32_t *cOffset, int &idx, int n, int blocksize, int y,
                         int x, int z, int count)
{
    const uint64_t bs = static_cast<uint64_t>(blocksize);
    const uint64_t rowStride = bs * static_cast<uint64_t>(n) * bs;
    for (int ptr = 1; ptr <= count; ++ptr)
    {
        const uint64_t colOff = static_cast<uint64_t>(z - ptr) * bs;
        const uint64_t aOff = static_cast<uint64_t>(y) * rowStride + static_cast<uint64_t>(x) * bs;
        aOffset[idx] = static_cast<uint32_t>(aOff);
        bOffset[idx] = static_cast<uint32_t>(aOff + colOff);
        cOffset[idx] =
            static_cast<uint32_t>(static_cast<uint64_t>(x) * rowStride + static_cast<uint64_t>(x) * bs + colOff);
        idx++;
    }
}

// 消费优先队列：按 workload 配额切分 GEMM 分块并写偏移表（原两个 while 提取）
static void DrainPendingTiles(int i, int &wl, std::priority_queue<L, std::vector<L>, std::greater<L>> &pq,
                              uint32_t *aOffset, uint32_t *bOffset, uint32_t *cOffset, int &idx, int n, int blocksize,
                              uint32_t *OffsetIdx)
{
    while (!pq.empty())
    {
        L top = pq.top();
        if (top.x != i + 1)
        {
            break;
        }
        // 若 x == i+1，workload[i] 减去 z 并删除该结构
        wl -= top.z;
        EmitGemmTile(aOffset, bOffset, cOffset, idx, n, blocksize, top.y, top.x, top.z, top.z);
        OffsetIdx[i - 1] += top.z;
        pq.pop();
    }
    while (wl > 0 && !pq.empty())
    {
        L top = pq.top();
        pq.pop();
        if (top.z < wl)
        {
            // z < workload[i]，workload[i] 减去 z，删除结构
            wl -= top.z;
            EmitGemmTile(aOffset, bOffset, cOffset, idx, n, blocksize, top.y, top.x, top.z, top.z);
            OffsetIdx[i - 1] += top.z;
        }
        else
        {
            // z >= workload[i]，z 减去 workload[i]，workload[i] 置为 0
            EmitGemmTile(aOffset, bOffset, cOffset, idx, n, blocksize, top.y, top.x, top.z, wl);
            top.z -= wl;
            OffsetIdx[i - 1] += wl;
            wl = 0;
            if (top.z > 0)
            {
                pq.push(top);  // 剩余工作量放回队列
            }
        }
    }
}

void GenerateGemmWork(int n, int blockNum, uint32_t *aOffset, uint32_t *bOffset, uint32_t *cOffset, uint32_t *OffsetIdx)
{
    if (n < 3)
    {
        // 无有效操作
        return;
    }
    int idx = 0;
    int blocksize = 128;

    // 1/2. 计算各对角块行的 GEMM 配额 b[i] 与归一化工作量 workload[i]
    std::vector<int> b;
    std::vector<int> workload;
    FillWorkQuota(n, blockNum, b, workload);

    // 3. 优先队列，存储 L 结构
    std::priority_queue<L, std::vector<L>, std::greater<L>> pq;

    // 4. 外层循环 i = 1 .. n-2
    for (int i = 1; i <= n - 2; ++i)
    {
        OffsetIdx[i - 1] = 0;
        // 4.1 第 i 列的次对角 tile 入队（公共实现见 utils/potrf_gemm_work.h）
        PushColumnTiles(pq, n, i);
        DrainPendingTiles(i, workload[i - 1], pq, aOffset, bOffset, cOffset, idx, n, blocksize, OffsetIdx);
    }
}

// spotrf 全部 host/device 缓冲；未申请的指针为空，ReleaseSpotrfBuffers 可安全跳过
struct SpotrfBuffers
{
    uint8_t *aHost = nullptr;        // 用户输入矩阵（host 侧首地址）
    uint8_t *aDevice = nullptr;      // 上载后的输入矩阵
    uint8_t *aDeviceWork = nullptr;  // kernel 工作区
    uint32_t *offsetHost1 = nullptr;
    uint32_t *offsetHost2 = nullptr;
    uint32_t *offsetHost3 = nullptr;
    uint32_t *offsetDevice1 = nullptr;
    uint32_t *offsetDevice2 = nullptr;
    uint32_t *offsetDevice3 = nullptr;
    uint32_t *offsetIdxHost = nullptr;
    uint32_t *offsetIdxDevice = nullptr;
    uint8_t *gatherbuf = nullptr;        // gather 索引表（host）
    uint8_t *gatherbufDevice = nullptr;  // gather 索引表（device）
    uint8_t *sync = nullptr;             // 硬件同步地址
};

// 释放所有已申请的 HBM / host 内存（原 cleanup lambda 提取；补充了原实现遗漏的 aDeviceWork 释放）。
// 释放后立即置空（issue #186 同款口径）：多处失败路径共用该清理，
// 幂等语义防止同一指针被二次 aclrtFree。
static void ReleaseSpotrfBuffers(SpotrfBuffers &buf)
{
    FreeAndReset(buf.aDevice, aclrtFree);
    FreeAndReset(buf.aDeviceWork, aclrtFree);
    FreeAndReset(buf.offsetDevice1, aclrtFree);
    FreeAndReset(buf.offsetDevice2, aclrtFree);
    FreeAndReset(buf.offsetDevice3, aclrtFree);
    FreeAndReset(buf.offsetHost1, aclrtFreeHost);
    FreeAndReset(buf.offsetHost2, aclrtFreeHost);
    FreeAndReset(buf.offsetHost3, aclrtFreeHost);
    FreeAndReset(buf.offsetIdxHost, aclrtFreeHost);
    FreeAndReset(buf.offsetIdxDevice, aclrtFree);
    FreeAndReset(buf.gatherbuf, aclrtFreeHost);
    FreeAndReset(buf.gatherbufDevice, aclrtFree);
}

// 异步拷贝失败路径的释放口径（对齐 LaunchSpotrf 的 issue #350 语义）：
// 先同步等在途 DMA 落定再释放；同步失败时缓冲可能仍被读写，故意滞留（有界泄漏优于 UAF）。
static void SyncAndReleaseBuffers(SpotrfBuffers &buf, aclrtStream stream)
{
    if (aclrtSynchronizeStream(stream) == ACL_SUCCESS)
    {
        ReleaseSpotrfBuffers(buf);
    }
}

// A 矩阵上载：host → device，另申请等尺寸 kernel 工作区
static aclError AllocAndUploadMatrix(SpotrfBuffers &buf, int n, int lda, size_t workSize)
{
    size_t aMatrixFileSize = static_cast<size_t>(lda) * static_cast<size_t>(n) * sizeof(float);
    CHECK_ACLRT(aclrtMalloc((void **)&buf.aDevice, workSize, ACL_MEM_MALLOC_HUGE_FIRST), ReleaseSpotrfBuffers(buf));
    CHECK_ACLRT(aclrtMemcpy(buf.aDevice, aMatrixFileSize, buf.aHost, aMatrixFileSize, ACL_MEMCPY_HOST_TO_DEVICE),
                ReleaseSpotrfBuffers(buf));
    CHECK_ACLRT(aclrtMalloc((void **)&buf.aDeviceWork, workSize, ACL_MEM_MALLOC_HUGE_FIRST), ReleaseSpotrfBuffers(buf));
    return ACL_SUCCESS;
}

// gather 索引表：host 侧生成后整块搬到 device
static aclError AllocAndUploadGather(SpotrfBuffers &buf, aclrtStream stream)
{
    // gather 表实际规模为 64x128 = 8192 项（kernel 侧按 128 * 64 读取），按实际规模分配与上传
    CHECK_ACLRT(aclrtMallocHost((void **)(&buf.gatherbuf), 64 * 128 * sizeof(uint32_t)), ReleaseSpotrfBuffers(buf));
    CHECK_ACLRT(aclrtMalloc((void **)(&buf.gatherbufDevice), 64 * 128 * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST),
                ReleaseSpotrfBuffers(buf));
    GenerateGather(64, 128, buf.gatherbuf);
    CHECK_ACLRT(aclrtMemcpyAsync(buf.gatherbufDevice, 64 * 128 * sizeof(uint32_t), buf.gatherbuf,
                                 64 * 128 * sizeof(uint32_t), ACL_MEMCPY_HOST_TO_DEVICE, stream),
                SyncAndReleaseBuffers(buf, stream));
    return ACL_SUCCESS;
}

// GEMM 发单表：host 侧生成三组偏移与索引表后搬到 device
static aclError AllocAndUploadGemmWork(SpotrfBuffers &buf, int k, size_t offsetSize, int blockNum, aclrtStream stream)
{
    CHECK_ACLRT(aclrtMallocHost((void **)(&buf.offsetHost1), offsetSize), SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(aclrtMallocHost((void **)(&buf.offsetHost2), offsetSize), SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(aclrtMallocHost((void **)(&buf.offsetHost3), offsetSize), SyncAndReleaseBuffers(buf, stream));
    const size_t offsetIdxBytes = static_cast<size_t>(k) * sizeof(int);
    CHECK_ACLRT(aclrtMallocHost((void **)(&buf.offsetIdxHost), offsetIdxBytes), SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(aclrtMalloc((void **)&buf.offsetDevice1, offsetSize, ACL_MEM_MALLOC_HUGE_FIRST),
                SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(aclrtMalloc((void **)&buf.offsetDevice2, offsetSize, ACL_MEM_MALLOC_HUGE_FIRST),
                SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(aclrtMalloc((void **)&buf.offsetDevice3, offsetSize, ACL_MEM_MALLOC_HUGE_FIRST),
                SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(aclrtMalloc((void **)&buf.offsetIdxDevice, offsetIdxBytes, ACL_MEM_MALLOC_HUGE_FIRST),
                SyncAndReleaseBuffers(buf, stream));
    bool memsetOk = memset_s(buf.offsetHost1, offsetSize, 0, offsetSize) == EOK &&
                    memset_s(buf.offsetHost2, offsetSize, 0, offsetSize) == EOK &&
                    memset_s(buf.offsetHost3, offsetSize, 0, offsetSize) == EOK &&
                    memset_s(buf.offsetIdxHost, offsetIdxBytes, 0, offsetIdxBytes) == EOK;
    if (!memsetOk)
    {
        std::cerr << "[ERROR] spotrf memset host offset buffers failed." << std::endl;
        SyncAndReleaseBuffers(buf, stream);
        return ACL_ERROR_INTERNAL_ERROR;
    }
    GenerateGemmWork(k, blockNum, buf.offsetHost1, buf.offsetHost2, buf.offsetHost3, buf.offsetIdxHost);
    CHECK_ACLRT(
        aclrtMemcpyAsync(buf.offsetDevice1, offsetSize, buf.offsetHost1, offsetSize, ACL_MEMCPY_HOST_TO_DEVICE, stream),
        SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(
        aclrtMemcpyAsync(buf.offsetDevice2, offsetSize, buf.offsetHost2, offsetSize, ACL_MEMCPY_HOST_TO_DEVICE, stream),
        SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(
        aclrtMemcpyAsync(buf.offsetDevice3, offsetSize, buf.offsetHost3, offsetSize, ACL_MEMCPY_HOST_TO_DEVICE, stream),
        SyncAndReleaseBuffers(buf, stream));
    CHECK_ACLRT(aclrtMemcpyAsync(buf.offsetIdxDevice, offsetIdxBytes, buf.offsetIdxHost, offsetIdxBytes,
                                 ACL_MEMCPY_HOST_TO_DEVICE, stream),
                SyncAndReleaseBuffers(buf, stream));
    return ACL_SUCCESS;
}

// 依序分配并上传全部 host/device 缓冲。GenerateGemmWork 的 vector/priority_queue
// 分配可抛 std::bad_alloc（issue #927）：在此捕获并转错误码，保证 C ABI 入口
// aclsolverSpotrf 无异常穿透，对齐 cheevj issue #122 口径；失败路径统一
// ReleaseSpotrfBuffers（幂等）。
static aclError AllocSpotrfBuffers(SpotrfBuffers &buf, int n, int lda, size_t aMatrixWorkSize, size_t offsetSize, int k,
                                   uint32_t numBlocks, aclrtStream stream)
{
    try
    {
        CHECK_ACLRT(AllocAndUploadMatrix(buf, n, lda, aMatrixWorkSize), ((void)0));
        CHECK_ACLRT(AllocAndUploadGather(buf, stream), ((void)0));
        CHECK_ACLRT(AllocAndUploadGemmWork(buf, k, offsetSize, static_cast<int>(numBlocks), stream), ((void)0));
    }
    catch (const std::bad_alloc &)
    {
        std::cerr << "spotrf host allocation failed for n=" << n << std::endl;
        SyncAndReleaseBuffers(buf, stream);
        return ACL_ERROR_INTERNAL_ERROR;
    }
    catch (const std::exception &e)
    {
        std::cerr << "spotrf unexpected host failure: " << e.what() << std::endl;
        SyncAndReleaseBuffers(buf, stream);
        return ACL_ERROR_INTERNAL_ERROR;
    }
    return ACL_SUCCESS;
}

// 下发 kernel，等待完成后把结果搬回 host。
// 失败路径的释放语义（issue #350，对齐 cholesky_host 的 issue #325 口径）：
//   - kernel 下发失败：先等已入队任务落定，落定后释放；
//   - 流同步失败：kernel 可能仍在读写这些缓冲，立即释放构成 use-after-free，
//     故意滞留（有界泄漏优于 UAF），不做释放；
//   - 同步成功后的回拷失败：内核已落定，立即释放安全。
static aclError LaunchSpotrf(SpotrfBuffers &buf, int m, int n, int blockM, int blockN, int lda, bool isTranse,
                             int blockNum, aclrtStream stream)
{
    CHECK_ACLRT(aclrtGetHardwareSyncAddr((void **)&buf.sync), SyncAndReleaseBuffers(buf, stream));
    // 下发前清线程陈旧错误（issue #1580）：Peek 只读不清理，遗留错误不得误判本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    spotrf_kernel_do(buf.sync, m, n, blockM, blockN, lda, isTranse, buf.aDevice, buf.aDeviceWork, buf.gatherbufDevice,
                     buf.offsetDevice1, buf.offsetDevice2, buf.offsetDevice3, buf.offsetIdxDevice, blockNum, stream);
    // Kernel launches are asynchronous; do not report success when enqueueing failed.
    const aclError enqueueStatus = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    if (enqueueStatus != ACL_SUCCESS)
    {
        // 同步等待在途任务落定后再释放；同步本身也失败时按下方口径滞留。
        if (aclrtSynchronizeStream(stream) == ACL_SUCCESS)
        {
            ReleaseSpotrfBuffers(buf);
        }
        return enqueueStatus;
    }
    CHECK_ACLRT(aclrtSynchronizeStream(stream), ((void)0));
    size_t aMatrixFileSize = static_cast<size_t>(lda) * static_cast<size_t>(n) * sizeof(float);
    CHECK_ACLRT(aclrtMemcpy(buf.aHost, aMatrixFileSize, buf.aDevice, aMatrixFileSize, ACL_MEMCPY_DEVICE_TO_HOST),
                ReleaseSpotrfBuffers(buf));
    return ACL_SUCCESS;
}

aclError aclsolverSpotrf(aclsolverHandle_t handle, const char uplo, const int64_t m, const int64_t n, float *A,
                         const int64_t lda, int32_t *info)
{
    SOLVER_ECHECK(handle != nullptr, "aclsolverSpotrf invalid param: handle is nullptr.", ACL_ERROR_INVALID_PARAM);
    aclrtStream stream = nullptr;
    // GetStream 失败时向上报错而非静默改用默认流，与 950 Device 路径及
    // getrs/cheevj 家族的修复口径一致（issue #326）；空流守卫对齐 cgeqrf 家族双段校验
    // 口径（issue #810/#811），先于参数与 Device 指针查询校验，避免坏流/空流场景
    // 误吞流错误码并提前触发 aclrtPointerGetAttributes（issue #1549）。
    const aclsolverStatus_t streamRet = aclsolverGetStream(handle, &stream);
    SOLVER_ECHECK(streamRet == ACLSOLVER_STATUS_SUCCESS, "aclsolverSpotrf: failed to get stream from handle.",
                  streamRet);
    SOLVER_ECHECK(stream != nullptr, "aclsolverSpotrf invalid param: handle has no bound stream.",
                  ACL_ERROR_INVALID_PARAM);
    // Cholesky 分解要求 A 为 n 阶方阵，m 必须等于 n（issue #267）；n 上界与 aclsolverSgetrf
    // 的文档口径（valid range [1, 8192]）保持一致。
    // kernel 内以 uint16_t 承载 DataCopyExtParams 行间隙字节数。uplo == 'U' 时成员列数逐轮
    // 递减，行间隙上界出现在成员列收敛到 1 时，即 (lda - 1) * 4 字节 <= 65535，故约束
    // lda 本身 <= 16384，而非 lda - n（issue #266 检视），超出时 srcGap 会回绕。
    SOLVER_ECHECK(m == n && n > 0 && n <= 8192 && A != nullptr && lda >= n && lda <= 16384 && info != nullptr &&
                      (uplo == 'U' || uplo == 'L'),
                  "aclsolverSpotrf invalid param: m != n, uplo != 'U'/'L', n out of [1, 8192], lda < n, "
                  "lda > 16384, or A, info is nullptr.",
                  ACL_ERROR_INVALID_PARAM);
    // A、info 按契约均为 Host 缓冲，误传 Device 指针时在入口按参数错误拒绝（口径同 cgeqrf / getrs / cheevj）。
    SOLVER_ECHECK(!HasDeviceBuffer(A, info, nullptr, nullptr),
                  "aclsolverSpotrf invalid param: A and info must be host pointers.", ACL_ERROR_INVALID_PARAM);
    bool isTranse = false;
    if (uplo == 'L')
    {
        isTranse = true;
    }
    uint32_t numBlocks = GetAiCoreNumOrZero();
    SOLVER_ECHECK(numBlocks > 0, "No available AIcore found on current device.", ACL_ERROR_RT_FEATURE_NOT_SUPPORT);

    int N = static_cast<int>(n);
    int blockN = 32;
    int blockM = 32;
    int blocksize = 128;
    int k = (N + blocksize - 1) / blocksize;
    const size_t offsetSize =
        k < 3 ? static_cast<size_t>(k) * sizeof(int)
              : static_cast<size_t>(k) * static_cast<size_t>(k - 1) * static_cast<size_t>(k - 2) / 6U * sizeof(int);
    const size_t padN = static_cast<size_t>((N + blocksize - 1) / blocksize) * static_cast<size_t>(blocksize);
    const size_t padLda = static_cast<size_t>((lda + blocksize - 1) / blocksize) * static_cast<size_t>(blocksize);
    size_t aMatrixWorkSize = padN * padLda * sizeof(float);

    SpotrfBuffers buf;
    buf.aHost = reinterpret_cast<uint8_t *>(A);
    // 分配阶段异常防护与异步拷贝失败的同步/滞留口径见 AllocSpotrfBuffers（issue #927）。
    CHECK_ACLRT(AllocSpotrfBuffers(buf, N, static_cast<int>(lda), aMatrixWorkSize, offsetSize, k, numBlocks, stream),
                ((void)0));
    // LaunchSpotrf 自管失败路径的释放（含同步失败故意滞留的口径），
    // 此处不再兜底释放，避免同步失败分支的滞留语义被调用方推翻（issue #350）。
    CHECK_ACLRT(LaunchSpotrf(buf, static_cast<int>(m), N, blockM, blockN, static_cast<int>(lda), isTranse,
                             static_cast<int>(numBlocks), stream),
                ((void)0));

    ReleaseSpotrfBuffers(buf);
    return ACL_SUCCESS;
}
