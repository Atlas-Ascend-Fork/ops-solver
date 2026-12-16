/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file laswp_prelude.hpp
 * \brief sgetrs/cgetrs 行交换 kernel 的公共前导（头文件依赖、跨核同步信号量与访存常量），
 *        消除两份 laswp.hpp 拷贝之间的重复定义（issue #149 CodeCheck 重复代码）。
 */

#ifndef ACLSOLVER_UTILS_KERNEL_LASWP_PRELUDE_H
#define ACLSOLVER_UTILS_KERNEL_LASWP_PRELUDE_H

#include <lib/matrix/matmul/matmul.h>

#include <cstdint>

// 访存与核间同步常量统一取自 getrs_defs.h 单一来源（issue #327 禁止本地重复
// 定义，避免改一处漏其余；本头原样复制的六个常量即该次治理的遗漏点）。
#include "../getrs_defs.h"
#include "kernel_operator.h"

using namespace AscendC;
using namespace matmul;

#endif  // ACLSOLVER_UTILS_KERNEL_LASWP_PRELUDE_H
