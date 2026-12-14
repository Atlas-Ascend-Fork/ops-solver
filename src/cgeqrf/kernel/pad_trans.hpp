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
 * \file pad_trans.hpp
 * \brief
 */
#pragma once

#include <lib/matrix/matmul/matmul.h>

#include <cstdint>

#include "kernel_operator.h"

using namespace AscendC;
using namespace matmul;

template <typename T>
class MergeRealImagWithTrans
{
    static const int TILE_LENGTH = 8192;
    GlobalTensor<T> aOrgGlobal;
    GlobalTensor<T> aGlobalReal, aGlobalImag;
    GlobalTensor<uint32_t> aGather;
    int orgM, orgN, M, strideN, tileN;
    int strideBatchSrc, strideBatchDst;
    int elementsPerBlock;
    int baseN, aligned_n_cache, nFullBlocks, nTailBlocks;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    TQue<QuePosition::VECIN, 1> gatherQueue;
    LocalTensor<T> realLocal, imagLocal;
    LocalTensor<uint32_t> gatherLocal;

   public:
    __aicore__ inline MergeRealImagWithTrans() {}
    __aicore__ inline void Init(TBufPool<TPosition::VECCALC, 16>* pipe, GlobalTensor<uint32_t> aGather)
    {
        pipe->InitBuffer(inQueue, 2, TILE_LENGTH * sizeof(T));
        pipe->InitBuffer(outQueue, 2, TILE_LENGTH * sizeof(T));
        pipe->InitBuffer(gatherQueue, 1, TILE_LENGTH * sizeof(uint32_t));
        elementsPerBlock = 32 / sizeof(T);
        this->aGather = aGather;
    }
    __aicore__ inline void SetMatrix(GlobalTensor<T> aOrgGlobal, GlobalTensor<T> aGlobalReal,
                                     GlobalTensor<T> aGlobalImag, int orgM, int orgN, int strideN,
                                     int strideBatchSrc = 0, int strideBatchDst = 0)
    {
        this->aOrgGlobal = aOrgGlobal;
        this->aGlobalReal = aGlobalReal;
        this->aGlobalImag = aGlobalImag;
        this->orgM = orgM;
        this->orgN = orgN;
        this->M = (orgM + 15) / 16 * 16;
        this->strideN = strideN;
        this->tileN = min(strideN, TILE_LENGTH / 2 / M / 8 * 8);
        this->strideBatchSrc = strideBatchSrc;
        this->strideBatchDst = strideBatchDst;
    }
    __aicore__ inline void ProcessTiles(int startIdx, int tileNum, int batch)
    {
        for (int i = 0; i < batch; ++i) Process(startIdx * tileN, tileNum, i);
    }
    __aicore__ inline void ProcessLastTiles(int startIdx, int tileNum, int totalNum, int batch)
    {
        for (int i = 0; i < batch; ++i)
        {
            Process(startIdx * tileN, tileNum - 1, i);
            PipeBarrier<PIPE_MTE3>();
            ProcessTail((totalNum - 1) * tileN, orgN - (totalNum - 1) * tileN, i);
        }
    }
    __aicore__ inline void MergeRealImagWork(int p, int id, int batch)
    {
        // 调用方传入的 p 是参与合并的核数（blockDim << 1 >= 2），退化入参直接返回，避免除零
        if (p == 0)
        {
            return;
        }
        LoadGather();
        int totalNum = (orgN + tileN - 1) / tileN;
        int k = totalNum / p, r = totalNum % p;
        int startIdx = k * id + min(id, r);
        int tileNum = (k + (id < r));
        if (tileNum && startIdx + tileNum == totalNum)
        {
            ProcessLastTiles(startIdx, tileNum, totalNum, batch);
        }
        else
        {
            ProcessTiles(startIdx, tileNum, batch);
        }
        gatherQueue.FreeTensor(gatherLocal);
    }
    __aicore__ inline void Process(int startN, int tileNum, int batch_idx)
    {
        for (int i = 0; i < tileNum; ++i)
        {
            CopyIn(batch_idx * strideBatchSrc + startN, tileN);
            Compute(2 * tileN * M);
            CopyOut(batch_idx * strideBatchDst + startN * orgM * 2, tileN);
            startN += tileN;
        }
    }
    __aicore__ inline void ProcessTail(int startN, int length, int batch_idx)
    {
        CopyIn(batch_idx * strideBatchSrc + startN,
               (length + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock);
        Compute(2 * tileN * M);
        CopyOut(batch_idx * strideBatchDst + startN * orgM * 2, length);
    }
    __aicore__ inline void LoadGather()
    {
        gatherLocal = gatherQueue.AllocTensor<uint32_t>();
        DataCopy(gatherLocal, aGather, 2 * tileN * M);
        gatherQueue.EnQue(gatherLocal);
        gatherLocal = gatherQueue.DeQue<uint32_t>();
    }
    __aicore__ inline void CopyIn(int offset, int length)
    {
        LocalTensor<T> srcLocal = inQueue.AllocTensor<T>();
        int copyDB = (length + elementsPerBlock - 1) / elementsPerBlock;
        DataCopyParams copyInParams{static_cast<uint16_t>(orgM), static_cast<uint16_t>(copyDB),
                                    static_cast<uint16_t>(strideN / elementsPerBlock - copyDB),
                                    static_cast<uint16_t>(tileN / elementsPerBlock - copyDB)};
        DataCopy(srcLocal, aGlobalReal[offset], copyInParams);
        DataCopy(srcLocal[TILE_LENGTH / 2], aGlobalImag[offset], copyInParams);

        inQueue.EnQue(srcLocal);
    }
    __aicore__ inline void Compute(int length)
    {
        LocalTensor<T> inLocal = inQueue.DeQue<T>();
        LocalTensor<T> mergedLocal = outQueue.AllocTensor<T>();
        Gather(mergedLocal, inLocal, gatherLocal, 0, length);
        inQueue.FreeTensor(inLocal);
        outQueue.EnQue(mergedLocal);
    }
    __aicore__ inline void CopyOut(int offset, int length)
    {
        LocalTensor<T> dstLocal = outQueue.DeQue<T>();

        DataCopyExtParams copyOutParams{static_cast<uint16_t>(length), static_cast<uint16_t>(orgM * 2 * sizeof(T)),
                                        static_cast<uint16_t>((M * 2 - orgM * 2) / elementsPerBlock), 0, 0};
        DataCopyPad(aOrgGlobal[offset], dstLocal, copyOutParams);
        outQueue.FreeTensor(dstLocal);
    }
};
