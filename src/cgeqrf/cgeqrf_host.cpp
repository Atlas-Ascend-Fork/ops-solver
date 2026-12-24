/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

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
 * \file cgeqrf_host.cpp
 * \brief
 */

#include <securec.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <vector>

#include "../utils/aicore_num.h"
#include "../utils/assert.h"
#include "../utils/gm_addr.h"
#include "../utils/pivot_check.h"
#include "acl/acl.h"
#include "cann_ops_solver.h"
#include "cgeqrf_launchers.hpp"

typedef std::complex<float> complex64;

void GenerateGatherTiling(uint8_t* gatherBuf, uint8_t* eyeBuf)
{
    auto buf = reinterpret_cast<uint32_t*>(gatherBuf);
    int offset = 64, stride = 2 * offset, columns = 32;
    // gatherN
    for (int j = 0; j < columns; ++j) buf[j] = (j * stride) * sizeof(float);
    for (int j = 0; j < columns; ++j) buf[j + columns] = (j * stride + offset) * sizeof(float);
    buf += 128;

    int idx = 0;
    static constexpr int TILE_LENGTH = 4096;
    for (int i = 0; i < TILE_LENGTH; ++i)
    {
        buf[idx++] = (i) * sizeof(float);
        buf[idx++] = (i + TILE_LENGTH) * sizeof(float);
    }

    {
        auto buf = reinterpret_cast<float*>(eyeBuf);
        for (int i = 0; i < 64; ++i)
        {
            for (int j = 0; j < 64; ++j)
            {
                if (i == j)
                    buf[i * 64 + j] = -1;
                else
                    buf[i * 64 + j] = 0;
            }
        }
    }
}

aclError aclsolverCgeqrf(aclsolverHandle_t handle, const int64_t m, const int64_t n, std::complex<float>* A,
                         const int64_t lda, std::complex<float>* tau, int32_t* info)
{
    SOLVER_ECHECK(handle != nullptr, "aclsolverCgeqrf invalid param: handle is nullptr.", ACL_ERROR_INVALID_PARAM);
    aclrtStream stream = nullptr;
    // GetStream 失败被吞时 stream 落 nullptr，随后被误报为 invalid param 而非透传底层错误码；
    // 这里校验返回值并透传，对齐 getrs/spotrf 家族的修复口径（issue #311/#326，本修复见 #345），
    // 且先于参数与 Device 指针查询校验，避免坏流/空流误吞流错误码并提前触发
    // aclrtPointerGetAttributes（issue #1552）。
    const aclError streamRet = aclsolverGetStream(handle, &stream);
    SOLVER_ECHECK(streamRet == ACL_SUCCESS, "aclsolverCgeqrf failed to get stream from handle.", streamRet);
    SOLVER_ECHECK(stream != nullptr, "aclsolverCgeqrf invalid param: handle has no bound stream.",
                  ACL_ERROR_INVALID_PARAM);
    SOLVER_ECHECK(m > 0 && n > 0 && lda >= m && A != nullptr && tau != nullptr && info != nullptr,
                  "aclsolverCgeqrf invalid param: m, n <= 0, or lda < m, or A, tau, info is nullptr.",
                  ACL_ERROR_INVALID_PARAM);
    // A/tau/info 按契约均为 Host 缓冲，入口在 Host 侧读写（ValidatePivots 读 ipiv、成功路径写 info）；
    // 误传 Device 指针时由 aclrtPointerGetAttributes 识别并按参数错误拒绝（口径同 getrs 家族 #1019）。
    SOLVER_ECHECK(!HasDeviceBuffer(A, tau, info, nullptr),
                  "aclsolverCgeqrf invalid param: A, tau, and info must be host pointers.", ACL_ERROR_INVALID_PARAM);
    SOLVER_ECHECK(m <= INT32_MAX && n <= INT32_MAX, "aclsolverCgeqrf invalid param: m or n exceeds int32 range.",
                  ACL_ERROR_INVALID_PARAM);
    SOLVER_ECHECK(lda <= INT64_MAX / static_cast<int64_t>(sizeof(complex64)) / n,
                  "aclsolverCgeqrf invalid param: n * lda * sizeof(complex64) overflows.", ACL_ERROR_INVALID_PARAM);
    uint32_t numBlocks = GetAiCoreNumOrZero();
    SOLVER_ECHECK(numBlocks > 0, "No available AIcore found on current device.", ACL_ERROR_RT_FEATURE_NOT_SUPPORT);
    int64_t M, N, minMN, padM, padN;
    M = m;
    N = n;
    minMN = M < N ? M : N;
    int blockDim = numBlocks;
    padM = ((M + 127) / 128) * 128;
    padN = ((N + 127) / 128) * 128;

    // A2/A3 内核全程按 int32 运算寻址：判空乘积 N*align(M,64) 与虚实平面/工作区偏移
    // padM*padN 系列均为 int32 乘法，乘积回绕会把非空 shape 误判为空 shape 静默空跑、
    // 或把平面偏移回绕为负值造成越界读写（issue #609）；host 侧各缓冲尺寸亦以
    // padM*padN 为上界因子，该守卫同时杜绝尺寸回绕后"分配成功"（issue #610）。
    // padM/padN 已按 128 对齐，max(padM,padN)*128+4160 系列工作区子偏移随之仍落在
    // int32 正域；口径与 arch35 同族实现的显式溢出拒绝一致。
    const int64_t padPlane = padM * padN;
    SOLVER_ECHECK(padPlane <= INT32_MAX,
                  "aclsolverCgeqrf invalid param: align128(m) * align128(n) exceeds int32 range, "
                  "not supported by the A2/A3 kernel.",
                  ACL_ERROR_INVALID_PARAM);

    constexpr int MAX_PANEL_SIZE = 128;
    size_t aColBytes = static_cast<size_t>(M) * sizeof(complex64);
    size_t aLdaBytes = static_cast<size_t>(lda) * sizeof(complex64);
    size_t aSize = aColBytes * static_cast<size_t>(N);
    size_t aPadSize = static_cast<size_t>(padM) * static_cast<size_t>(padN) * sizeof(float) * 2;
    size_t tauSize = static_cast<size_t>(minMN) * sizeof(complex64);
    // 内核写 tau 时按补齐后的 minMN（64 对齐）寻址，设备侧需按 max(minMN, min(padM, padN)) 分配并清零，
    // 避免越界写；host 侧仍只回拷 minMN 个
    size_t tauDeviceSize = static_cast<size_t>(std::max(minMN, std::min(padM, padN))) * sizeof(complex64);
    size_t tSize = static_cast<size_t>(padM) * static_cast<size_t>(padN) * sizeof(float) * 3;
    size_t wSize = (static_cast<size_t>(std::max(padM, padN)) * 128U + 4096U + 64U) * sizeof(float) * 2;
    size_t ySize = static_cast<size_t>(padM) * static_cast<size_t>(padN) * sizeof(float) * 3;
    size_t workSize = tSize + wSize + ySize;
    size_t gatherSize = 128 * sizeof(uint32_t) + 8192 * sizeof(uint32_t);
    size_t eyeSize = 64 * 64 * sizeof(float);

    uint8_t* aHost = reinterpret_cast<uint8_t*>(A);
    uint8_t* aDevice = nullptr;
    uint8_t* aPadDevice = nullptr;
    uint8_t* tauHost = reinterpret_cast<uint8_t*>(tau);
    uint8_t* tauDevice = nullptr;
    uint8_t* workDevice = nullptr;
    uint8_t* eyeHost = nullptr;
    uint8_t* eyeDevice = nullptr;
    uint8_t* gatherHost = nullptr;
    uint8_t* gatherDevice = nullptr;
    uint8_t* sync = nullptr;

    auto cleanup = [&]()
    {
        if (aDevice) aclrtFree(aDevice);
        if (aPadDevice) aclrtFree(aPadDevice);
        if (tauDevice) aclrtFree(tauDevice);
        if (workDevice) aclrtFree(workDevice);
        if (eyeHost) aclrtFreeHost(eyeHost);
        if (eyeDevice) aclrtFree(eyeDevice);
        if (gatherHost) aclrtFreeHost(gatherHost);
        if (gatherDevice) aclrtFree(gatherDevice);
    };
    // stream 上已入队异步 H2D/memset 任务后，失败路径须先同步等待在途任务落定再释放，
    // 同步失败时滞留防 use-after-free（对齐 issue #443 口径）。
    auto syncAndCleanup = [&]()
    {
        if (aclrtSynchronizeStream(stream) == ACL_SUCCESS)
        {
            cleanup();
        }
    };

    CHECK_ACLRT(aclrtMalloc(reinterpret_cast<void**>(&aDevice), aSize, ACL_MEM_MALLOC_HUGE_FIRST), cleanup());
    CHECK_ACLRT(aclrtMemcpy2dAsync(aDevice, aColBytes, aHost, aLdaBytes, aColBytes, static_cast<size_t>(N),
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream),
                syncAndCleanup());

    CHECK_ACLRT(aclrtMalloc(reinterpret_cast<void**>(&aPadDevice), aPadSize, ACL_MEM_MALLOC_HUGE_FIRST),
                syncAndCleanup());
    // Pad() 只写有效行列，padding 区必须预先清零，否则未初始化内存中的 NaN/Inf
    // 会经中间量污染面板，与 sgeqrf 同族防护口径一致
    CHECK_ACLRT(aclrtMemsetAsync(aPadDevice, aPadSize, 0, aPadSize, stream), syncAndCleanup());
    CHECK_ACLRT(aclrtMalloc(reinterpret_cast<void**>(&tauDevice), tauDeviceSize, ACL_MEM_MALLOC_HUGE_FIRST),
                syncAndCleanup());
    CHECK_ACLRT(aclrtMemsetAsync(tauDevice, tauDeviceSize, 0, tauDeviceSize, stream), syncAndCleanup());
    CHECK_ACLRT(aclrtMalloc(reinterpret_cast<void**>(&workDevice), workSize, ACL_MEM_MALLOC_HUGE_FIRST),
                syncAndCleanup());

    CHECK_ACLRT(aclrtMallocHost(reinterpret_cast<void**>(&eyeHost), eyeSize), syncAndCleanup());
    CHECK_ACLRT(aclrtMalloc(reinterpret_cast<void**>(&eyeDevice), eyeSize, ACL_MEM_MALLOC_HUGE_FIRST),
                syncAndCleanup());
    CHECK_ACLRT(aclrtMallocHost(reinterpret_cast<void**>(&gatherHost), gatherSize), syncAndCleanup());
    CHECK_ACLRT(aclrtMalloc(reinterpret_cast<void**>(&gatherDevice), gatherSize, ACL_MEM_MALLOC_HUGE_FIRST),
                syncAndCleanup());

    GenerateGatherTiling(gatherHost, eyeHost);

    CHECK_ACLRT(aclrtMemcpyAsync(gatherDevice, gatherSize, gatherHost, gatherSize, ACL_MEMCPY_HOST_TO_DEVICE, stream),
                syncAndCleanup());
    CHECK_ACLRT(aclrtMemcpyAsync(eyeDevice, eyeSize, eyeHost, eyeSize, ACL_MEMCPY_HOST_TO_DEVICE, stream),
                syncAndCleanup());

    CHECK_ACLRT(aclrtGetHardwareSyncAddr((void**)&sync), syncAndCleanup());

    // 下发前清线程陈旧错误（issue #1580）：Peek 只读不清理，遗留错误不得误判本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    cgeqrf_kernel_do(sync, M, N, M, padM, aDevice, aPadDevice, tauDevice, workDevice, gatherDevice, eyeDevice, blockDim,
                     stream);
    const aclError enqueueStatus = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    if (enqueueStatus != ACL_SUCCESS)
    {
        if (aclrtSynchronizeStream(stream) == ACL_SUCCESS)
        {
            cleanup();
        }
        return enqueueStatus;
    }
    // 同步失败时 kernel 未确认落定，滞留防 use-after-free（issue #443，对齐 #350 的
    // cpotrf/spotrf 口径：有界泄漏优于 UAF）；成功路径末尾的 cleanup() 不变。
    CHECK_ACLRT(aclrtSynchronizeStream(stream), ((void)0));

    CHECK_ACLRT(aclrtMemcpy2dAsync(aHost, aLdaBytes, aDevice, aColBytes, aColBytes, static_cast<size_t>(N),
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream),
                syncAndCleanup());
    // 上方 aclrtMemcpy2dAsync 在 stream 上异步在飞，tauHost 回拷失败时须先同步确认落定再释放，防 UAF（对齐 issue
    // #443）。
    CHECK_ACLRT(
        aclrtMemcpy(tauHost, tauSize, tauDevice, tauSize, ACL_MEMCPY_DEVICE_TO_HOST),
        if (aclrtSynchronizeStream(stream) == ACL_SUCCESS) { cleanup(); });

    // 第二次同步失败时 D2H 拷贝可能在飞，滞留防 UAF（issue #443）。
    CHECK_ACLRT(aclrtSynchronizeStream(stream), ((void)0));
    cleanup();
    return ACL_SUCCESS;
}
