/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SGETRS_KERNEL_TRSM_DIAG_SCALE_HPP
#define SGETRS_KERNEL_TRSM_DIAG_SCALE_HPP

#include "kernel_operator.h"

template <typename T>
__aicore__ inline void ScaleTrsmDiagRow(AscendC::LocalTensor<T> row, T diag, int blockN, int unit)
{
    if (unit != 0)
    {
        AscendC::Muls(row, row, static_cast<T>(-1.0f), blockN);
        return;
    }
    if (diag == static_cast<T>(0.0f))
    {
        AscendC::Muls(row, row, static_cast<T>(-__builtin_inff()), blockN);
        return;
    }
    const T absDiag = diag >= static_cast<T>(0.0f) ? diag : -diag;
    constexpr float SUBNORMAL_GUARD = 0x1p-125f;
    if (absDiag < static_cast<T>(SUBNORMAL_GUARD))
    {
        constexpr float PRESCALE = 0x1p24f;
        const T scaledDiag = diag * static_cast<T>(PRESCALE);
        const T invScaled =
            scaledDiag != static_cast<T>(0.0f) ? (static_cast<T>(-1.0f) / scaledDiag) : static_cast<T>(0.0f);
        AscendC::Muls(row, row, static_cast<T>(PRESCALE), blockN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(row, row, invScaled, blockN);
        return;
    }
    AscendC::Muls(row, row, static_cast<T>(-1.0f) / diag, blockN);
}

#endif  // SGETRS_KERNEL_TRSM_DIAG_SCALE_HPP
