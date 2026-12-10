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
 * \file pivot_check.h
 * \brief getrs 族 host 侧的公共防御校验：ipiv 内容校验（issue #299，对齐 getri 链路
 *        PreparePivots 的口径：sgetrf 输出为 1-based 行号，取值须在 [1, n]，非法时
 *        info 标记 -4 并返回参数错误），以及 Host 缓冲的归属校验。
 */

#ifndef ACLSOLVER_UTILS_PIVOT_CHECK_H
#define ACLSOLVER_UTILS_PIVOT_CHECK_H

#include <cstdint>

#include "acl/acl.h"
#include "assert.h"

// A、B、ipiv、info 按契约（cann_ops_solver.h）都是 Host 缓冲，入口会在 Host 侧读取与回写它们；
// 任一指针指向 Device 内存时不在库内解引用，由调用方按参数错误拒绝。口径同实数 LU 族对 Lwork 的
// 校验（real_lu::Device）：运行时查询不到的地址（未注册的普通 Host 内存）不视为 Device 内存。
inline bool HasDeviceBuffer(const void *a, const void *b, const void *ipiv, const void *info)
{
    aclrtPtrAttributes attributes{};
    const void *pointers[4] = {a, b, ipiv, info};
    for (const void *pointer : pointers)
    {
        if (pointer != nullptr && aclrtPointerGetAttributes(pointer, &attributes) == ACL_SUCCESS &&
            attributes.location.type == ACL_MEM_LOCATION_TYPE_DEVICE)
        {
            return true;
        }
    }
    return false;
}

// 校验 ipiv 每个元素位于 [1, n]（1-based 行交换序）；非法时写 *info = -4、打印日志
// 并返回 false，由调用方返回参数错误。opName 用于日志中的接口名标识。
inline bool ValidatePivots(const int32_t *ipiv, int64_t n, int32_t *info, const char *opName)
{
    for (int64_t i = 0; i < n; ++i)
    {
        if (ipiv[i] < 1 || ipiv[i] > n)
        {
            if (info != nullptr)
            {
                *info = -4;
            }
            LOG_PRINT("%s invalid ipiv[%lld] = %d, expected in [1, %lld].\n", opName, static_cast<long long>(i),
                      ipiv[i], static_cast<long long>(n));
            return false;
        }
    }
    return true;
}

#endif  // ACLSOLVER_UTILS_PIVOT_CHECK_H
