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
 * \file cheevj_jacobi_predicates.hpp
 * \brief 收敛判定谓词：cheevj_jacobi_common.inc SECTION 1 被 jacobi.hpp（本地路径）与
 *        cheevj_stage_block_jacobi16.hpp（stage-block 路径）两个编译展开点共用，
 *        谓词需在该头独立提供以保证两个 TU 均可见（issue #1531）。
 */

#ifndef CHEEVJ_C64_JACOBI_PREDICATES_HPP
#define CHEEVJ_C64_JACOBI_PREDICATES_HPP

namespace Cheevj
{

// Jacobi 收敛谓词：tolerance 必须有限（tolerance-tolerance==0 排除 NaN/Inf），
// 防幅值超限把 EstimateNorm 推到 +Inf 后 Inf<=Inf 误判收敛（issue #1531）；
// maxOffDiagonal 为 NaN/Inf 时比较为假，同样不判收敛。
__aicore__ inline bool CheevjConverged(float maxOffDiagonal, float tolerance)
{
    return maxOffDiagonal <= tolerance && tolerance - tolerance == 0.0f;
}

}  // namespace Cheevj

#endif  // CHEEVJ_C64_JACOBI_PREDICATES_HPP
