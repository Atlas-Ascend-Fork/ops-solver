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
 * \file complex_reciprocal.hpp
 * \brief Scaled complex reciprocal helper shared by c64 getf2 and trsm_upper_custom kernels.
 */

#ifndef C64_COMPLEX_RECIPROCAL_HPP_
#define C64_COMPLEX_RECIPROCAL_HPP_

#include <limits>

#include "kernel_operator.h"

template <typename T>
__aicore__ inline T SelectC64PreScale(T maxComp)
{
    if (maxComp < static_cast<T>(0x1p-125f))
    {
        return static_cast<T>(0x1p24f);
    }
    if (maxComp >= static_cast<T>(0x1p125f))
    {
        return static_cast<T>(0x1p-24f);
    }
    return static_cast<T>(1);
}

template <typename T>
__aicore__ inline void ComputeC64PivotNormScale(T maxAbs, T& preScale, T& invScale)
{
    preScale = SelectC64PreScale(maxAbs);
    const T scaledMax = maxAbs * preScale;
    invScale = (scaledMax > static_cast<T>(0)) ? (static_cast<T>(1) / scaledMax) : static_cast<T>(0);
}

template <typename T>
__aicore__ inline void ComputeC64ScaledReciprocal(T realScalar, T imagScalar, T& realInv, T& imagInv, T& rowScale,
                                                  bool zeroAsZero, bool negateImag)
{
    const T zero = static_cast<T>(0);
    const T one = static_cast<T>(1);
    const T nanVal = std::numeric_limits<T>::quiet_NaN();
    const T zeroOut = zeroAsZero ? zero : nanVal;
    rowScale = one;
    if (!(realScalar == realScalar) || !(imagScalar == imagScalar))
    {
        realInv = nanVal;
        imagInv = nanVal;
        return;
    }
    const T absReal = realScalar < zero ? -realScalar : realScalar;
    const T absImag = imagScalar < zero ? -imagScalar : imagScalar;
    T maxComp = absReal >= absImag ? absReal : absImag;
    if (!(maxComp - maxComp == zero))
    {
        const bool bothInf = !(absReal - absReal == zero) && !(absImag - absImag == zero);
        realInv = bothInf ? nanVal : zero;
        imagInv = bothInf ? nanVal : zero;
        return;
    }
    if (!(maxComp > zero))
    {
        realInv = zeroOut;
        imagInv = zeroOut;
        return;
    }
    rowScale = SelectC64PreScale(maxComp);
    realScalar *= rowScale;
    imagScalar *= rowScale;
    maxComp *= rowScale;
    const T scaledReal = realScalar / maxComp;
    const T scaledImag = imagScalar / maxComp;
    const T scaledNorm2 = scaledReal * scaledReal + scaledImag * scaledImag;
    if (!(scaledNorm2 > zero))
    {
        realInv = zeroOut;
        imagInv = zeroOut;
        rowScale = one;
        return;
    }
    realInv = (scaledReal / scaledNorm2) / maxComp;
    imagInv = ((negateImag ? -scaledImag : scaledImag) / scaledNorm2) / maxComp;
}

#endif  // C64_COMPLEX_RECIPROCAL_HPP_
