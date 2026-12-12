/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Copyright (c) 2026 Xztxzt
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

struct aclMemLocation
{
    int type;
    unsigned long long id;
};
struct aclrtPtrAttributes
{
    aclMemLocation location;
};
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 0;
// 被标记为 Device 内存的地址；其余地址按「运行时查不到」返回错误，与真实运行时对普通 Host 内存的行为一致
inline void* devicePointer = nullptr;
inline int aclrtPointerGetAttributes(const void* pointer, aclrtPtrAttributes* attributes)
{
    if (pointer != devicePointer) return 1;
    attributes->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    return 0;
}
