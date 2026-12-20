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
 * \file trsm_column_ops.hpp
 * \brief cgetrs trsm 两份实现（trsm_custom 与 trsm_upper_custom）共用的面板载入、单行消元、面板写回、
 * 对角行缩放逻辑与列拆分计算（单一来源），消除跨文件重复代码块（!155 CodeCheck 整改）。
 * 注意：本头文件不得依赖包含方的 using 声明，所有 AscendC 符号显式限定命名空间。
 */

#ifndef CGETRS_TRSM_COLUMN_OPS_H
#define CGETRS_TRSM_COLUMN_OPS_H

#include <limits>

#include "../../utils/getrs_defs.h"
#include "kernel_operator.h"

// 对角行缩放：unit == 1 时单位对角直接取负；否则按复数标量 (sReal, sImag) 求 1/s 并以
// (tempScalarReal, tempScalarImag) 缩放实虚行，结果回写 matA 对角行。
// 缩放体本身与 trans 无关，但调用位置与 trans 有关：trans != 0 时在列消元（ApplyColumnUpdates）之前调用，
// trans == 0 时必须在列消元之后调用，否则会破坏 MulAddDst 只加不减所依赖的取负存储约定。
template <typename T>
__aicore__ inline void ComputeNegatedReciprocal(T sReal, T sImag, T &outReal, T &outImag)
{
    const T zero = static_cast<T>(0);
    const T nanVal = std::numeric_limits<T>::quiet_NaN();
    // 优先透传 NaN，避免在归一化路径掩盖上游异常状态
    if (!(sReal == sReal) || !(sImag == sImag))
    {
        outReal = nanVal;
        outImag = nanVal;
        return;
    }
    const T absReal = sReal < zero ? -sReal : sReal;
    const T absImag = sImag < zero ? -sImag : sImag;
    const T maxComp = absReal >= absImag ? absReal : absImag;
    // 无穷分母时：(Inf, Inf) 得 NaN，仅单侧无穷得 0
    if (!(maxComp - maxComp == zero))
    {
        const bool bothInf = !(absReal - absReal == zero) && !(absImag - absImag == zero);
        outReal = bothInf ? nanVal : zero;
        outImag = bothInf ? nanVal : zero;
        return;
    }
    // 零主元与 0/0 同口径显式返回 NaN，既保留奇异语义又避免除零告警
    if (!(maxComp > zero))
    {
        outReal = nanVal;
        outImag = nanVal;
        return;
    }
    const T scaledReal = sReal / maxComp;
    const T scaledImag = sImag / maxComp;
    const T scaledNorm2 = scaledReal * scaledReal + scaledImag * scaledImag;
    if (!(scaledNorm2 > zero))
    {
        outReal = nanVal;
        outImag = nanVal;
        return;
    }
    outReal = (-scaledReal / scaledNorm2) / maxComp;
    outImag = (scaledImag / scaledNorm2) / maxComp;
}

template <typename T>
__aicore__ inline void TrsmScaleDiagRow(int rowIdx, int blockN, int blockM, int unit,
                                        AscendC::LocalTensor<T> &triangularLocalReal,
                                        AscendC::LocalTensor<T> &triangularLocalImag,
                                        AscendC::LocalTensor<T> &matALocalReal, AscendC::LocalTensor<T> &matALocalImag,
                                        AscendC::LocalTensor<T> &matALocalImagNeg)
{
    if (unit == 1)
    {
        Muls(matALocalReal[blockN * rowIdx], matALocalReal[blockN * rowIdx], -1.f, blockN);
        Muls(matALocalImag[blockN * rowIdx], matALocalImag[blockN * rowIdx], -1.f, blockN);
    }
    else
    {
        T sReal = triangularLocalReal.GetValue(rowIdx * blockM + rowIdx);
        T sImag = triangularLocalImag.GetValue(rowIdx * blockM + rowIdx);
        const T zero = static_cast<T>(0);
        if (sReal == sReal && sImag == sImag)
        {
            const T absReal = sReal < zero ? -sReal : sReal;
            const T absImag = sImag < zero ? -sImag : sImag;
            const T maxComp = absReal >= absImag ? absReal : absImag;
            if (maxComp > zero && maxComp < static_cast<T>(0x1p-125f))
            {
                const T prescale = static_cast<T>(0x1p24f);
                sReal *= prescale;
                sImag *= prescale;
                AscendC::Muls(matALocalReal[blockN * rowIdx], matALocalReal[blockN * rowIdx], prescale, blockN);
                AscendC::Muls(matALocalImag[blockN * rowIdx], matALocalImag[blockN * rowIdx], prescale, blockN);
            }
            else if (maxComp - maxComp == zero && maxComp >= static_cast<T>(0x1p125f))
            {
                const T downscale = static_cast<T>(0x1p-24f);
                sReal *= downscale;
                sImag *= downscale;
                AscendC::Muls(matALocalReal[blockN * rowIdx], matALocalReal[blockN * rowIdx], downscale, blockN);
                AscendC::Muls(matALocalImag[blockN * rowIdx], matALocalImag[blockN * rowIdx], downscale, blockN);
            }
        }
        T tempScalarReal = static_cast<T>(0);
        T tempScalarImag = static_cast<T>(0);
        ComputeNegatedReciprocal(sReal, sImag, tempScalarReal, tempScalarImag);

        Muls(matALocalImagNeg[blockN * rowIdx], matALocalReal[blockN * rowIdx], tempScalarImag, blockN);
        Axpy(matALocalImagNeg[blockN * rowIdx], matALocalImag[blockN * rowIdx], tempScalarReal, blockN);
        Muls(matALocalReal[blockN * rowIdx], matALocalReal[blockN * rowIdx], tempScalarReal, blockN);
        Axpy(matALocalReal[blockN * rowIdx], matALocalImag[blockN * rowIdx], -tempScalarImag, blockN);

        Muls(matALocalImag[blockN * rowIdx], matALocalImagNeg[blockN * rowIdx], 1.f, blockN);
    }
}

// 按核数将 N 维 cache line 数均分，得出当前核的 trsm 起始列偏移与块宽；
// 核数异常时按零宽处理并直接返回，由调用方既有链路安全退化（G.EXP.22）
__aicore__ inline void SplitTrsmColumns(int n, int blockNum, int coreIdx, int &trsmOffsetN, int &realBlockN)
{
    if (blockNum <= 0)
    {
        trsmOffsetN = 0;
        realBlockN = 0;
        return;
    }
    int totalNum = n / CACHE_LINE_SIZE_FP32;
    int averageNum = totalNum / blockNum;
    int remainderNum = totalNum % blockNum;
    int lo = coreIdx < remainderNum ? coreIdx : remainderNum;
    int startIdx = averageNum * coreIdx + lo;
    int calcNum = averageNum + (coreIdx < remainderNum);
    trsmOffsetN = startIdx * CACHE_LINE_SIZE_FP32;
    realBlockN = calcNum * CACHE_LINE_SIZE_FP32;
}

// trsm 面板处理的公共基类：成员状态、Init、CopyIn、单行消元、写回与对角行缩放为两份实现完全一致的部位。
// 单行消元中取邻行的方式（下三角取 rowIdx 之前、上三角取 rowIdx 之后）因实现而异，设备侧不支持虚函数，
// 故以 CRTP 方式回调派生类的 ApplyColumnUpdates。
template <typename T, typename Derived>
class TrsmPanelBase
{
   protected:
    AscendC::GlobalTensor<T> aGlobalReal, aGlobalImag, lGlobalReal, lGlobalImag, xGlobalReal, xGlobalImag,
        xGlobalImagNeg;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> triangularQueue;
    AscendC::TQue<AscendC::QuePosition::VECIN, 3> matAQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> calcBuf;
    uint64_t elementsPerBlock;
    int m;
    int resizedM;
    int n;
    int blockM;
    int blockN;
    int trans;
    int unit;

   public:
    __aicore__ inline TrsmPanelBase() {}
    __aicore__ inline void Init(AscendC::TBufPool<AscendC::TPosition::VECCALC, 16> *pipe,
                                AscendC::GlobalTensor<T> &aGlobalReal, AscendC::GlobalTensor<T> &aGlobalImag,
                                AscendC::GlobalTensor<T> &lGlobalReal, AscendC::GlobalTensor<T> &lGlobalImag,
                                AscendC::GlobalTensor<T> &xGlobalReal, AscendC::GlobalTensor<T> &xGlobalImag,
                                AscendC::GlobalTensor<T> &xGlobalImagNeg, int M, int resizedM, int N, int blockM,
                                int blockN, int trans, int unit)
    {
        this->m = M;
        this->resizedM = resizedM;
        this->n = N;
        this->blockM = blockM;
        this->blockN = blockN;

        this->trans = trans;
        this->unit = unit;

        this->aGlobalReal = aGlobalReal;
        this->aGlobalImag = aGlobalImag;
        this->lGlobalReal = lGlobalReal;
        this->lGlobalImag = lGlobalImag;
        this->xGlobalReal = xGlobalReal;
        this->xGlobalImag = xGlobalImag;
        this->xGlobalImagNeg = xGlobalImagNeg;

        elementsPerBlock = 32 / sizeof(T);

        pipe->InitBuffer(triangularQueue, 2, static_cast<size_t>(blockM) * static_cast<size_t>(blockM) * sizeof(T));
        pipe->InitBuffer(matAQueue, 3, static_cast<size_t>(blockM) * static_cast<size_t>(blockN) * sizeof(T));

        pipe->InitBuffer(calcBuf, 3U * static_cast<size_t>(blockM) * static_cast<size_t>(elementsPerBlock) * sizeof(T));
    }

    // 从 GM 载入面板的三角矩阵与 A 分块并做队列入队（matALocalImagNeg 由调用方分配作工作区）
    __aicore__ inline void CopyInPanel(uint64_t matABlockOffset, uint64_t matLBlockOffset)
    {
        AscendC::LocalTensor<T> triangularLocalReal = triangularQueue.AllocTensor<T>();
        AscendC::LocalTensor<T> triangularLocalImag = triangularQueue.AllocTensor<T>();
        AscendC::LocalTensor<T> matALocalReal = matAQueue.AllocTensor<T>();
        AscendC::LocalTensor<T> matALocalImag = matAQueue.AllocTensor<T>();

        // copy L
        AscendC::DataCopyParams copyParamsMatL{static_cast<uint16_t>(blockM),
                                               static_cast<uint16_t>(blockM / elementsPerBlock),
                                               static_cast<uint16_t>((resizedM - blockM) / elementsPerBlock), 0};
        DataCopy(triangularLocalReal, lGlobalReal[matLBlockOffset], copyParamsMatL);
        DataCopy(triangularLocalImag, lGlobalImag[matLBlockOffset], copyParamsMatL);

        // copy A
        AscendC::DataCopyParams copyParamsMatA{static_cast<uint16_t>(blockM),
                                               static_cast<uint16_t>(blockN / elementsPerBlock),
                                               static_cast<uint16_t>((n - blockN) / elementsPerBlock), 0};
        DataCopy(matALocalReal, aGlobalReal[matABlockOffset], copyParamsMatA);
        DataCopy(matALocalImag, aGlobalImag[matABlockOffset], copyParamsMatA);

        triangularQueue.EnQue(triangularLocalReal);
        triangularQueue.EnQue(triangularLocalImag);
        matAQueue.EnQue(matALocalReal);
        matAQueue.EnQue(matALocalImag);
    }

    // 单行消元：缩放与列消元的先后由 trans 决定（见 TrsmScaleDiagRow 的说明）
    __aicore__ inline void SolveRow(int rowIdx, AscendC::LocalTensor<T> &triangularLocalReal,
                                    AscendC::LocalTensor<T> &triangularLocalImag,
                                    AscendC::LocalTensor<T> &matALocalReal, AscendC::LocalTensor<T> &matALocalImag,
                                    AscendC::LocalTensor<T> &matALocalImagNeg)
    {
        AscendC::LocalTensor<T> tmpLocalReal = calcBuf.template Get<T>();
        auto tmpLocalImag = tmpLocalReal[blockM * elementsPerBlock];
        auto tmpLocalImagNeg = tmpLocalImag[blockM * elementsPerBlock];

        Brcb(tmpLocalReal, triangularLocalReal[rowIdx * blockM], blockM / 8, {1, 8});
        Brcb(tmpLocalImag, triangularLocalImag[rowIdx * blockM], blockM / 8, {1, 8});
        Muls(tmpLocalImagNeg, tmpLocalImag, T(-1), blockM * elementsPerBlock);
        if (trans != 0)
        {
            ScaleDiagRow(rowIdx, triangularLocalReal, triangularLocalImag, matALocalReal, matALocalImag,
                         matALocalImagNeg);
        }
        static_cast<Derived *>(this)->ApplyColumnUpdates(rowIdx, triangularLocalReal, triangularLocalImag,
                                                         matALocalReal, matALocalImag, matALocalImagNeg,
                                                         tmpLocalReal, tmpLocalImag, tmpLocalImagNeg);
        if (trans == 0)
        {
            ScaleDiagRow(rowIdx, triangularLocalReal, triangularLocalImag, matALocalReal, matALocalImag,
                         matALocalImagNeg);
        }
    }

    __aicore__ inline void CopyOutPanel(uint64_t matABlockOffset, AscendC::LocalTensor<T> &triangularLocalReal,
                                        AscendC::LocalTensor<T> &triangularLocalImag,
                                        AscendC::LocalTensor<T> &matALocalReal, AscendC::LocalTensor<T> &matALocalImag,
                                        AscendC::LocalTensor<T> &matALocalImagNeg)
    {
        Muls(matALocalImagNeg, matALocalImag, -1.f, blockM * blockN);

        triangularQueue.FreeTensor(triangularLocalReal);
        triangularQueue.FreeTensor(triangularLocalImag);

        int32_t eventIDVToMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

        DataCopyParams copyParamsMatOut{static_cast<uint16_t>(blockM), static_cast<uint16_t>(blockN / elementsPerBlock),
                                        0, static_cast<uint16_t>((n - blockN) / elementsPerBlock)};
        DataCopy(xGlobalReal[matABlockOffset], matALocalReal, copyParamsMatOut);
        DataCopy(xGlobalImag[matABlockOffset], matALocalImag, copyParamsMatOut);
        DataCopy(xGlobalImagNeg[matABlockOffset], matALocalImagNeg, copyParamsMatOut);
        matAQueue.FreeTensor(matALocalReal);
        matAQueue.FreeTensor(matALocalImag);
        matAQueue.FreeTensor(matALocalImagNeg);
    }

    // 对角行缩放（原 if (trans) / if (trans == 0) 两个互补分支的公共体）
    __aicore__ inline void ScaleDiagRow(int rowIdx, AscendC::LocalTensor<T> &triangularLocalReal,
                                        AscendC::LocalTensor<T> &triangularLocalImag,
                                        AscendC::LocalTensor<T> &matALocalReal, AscendC::LocalTensor<T> &matALocalImag,
                                        AscendC::LocalTensor<T> &matALocalImagNeg)
    {
        TrsmScaleDiagRow(rowIdx, blockN, blockM, unit, triangularLocalReal, triangularLocalImag, matALocalReal,
                         matALocalImag, matALocalImagNeg);
    }
};

#endif  // CGETRS_TRSM_COLUMN_OPS_H
