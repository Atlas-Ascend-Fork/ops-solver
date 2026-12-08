/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../complex_qr.h"
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
namespace {
platform_ascendc::PlatformAscendC* GetComplexQrPlatform()
{
    const char* soc = aclrtGetSocName();
    return soc != nullptr ? platform_ascendc::PlatformAscendCManager::GetInstance(soc) : nullptr;
}
} // namespace

uint32_t ComplexQrVectorCores()
{
    auto* platform = GetComplexQrPlatform();
    uint32_t count = platform ? platform->GetCoreNumAiv() : 0;
    return count ? count : 1;
}

uint32_t ComplexQrCubeCores()
{
    auto* platform = GetComplexQrPlatform();
    uint32_t count = platform ? platform->GetCoreNumAic() : 0;
    return count ? count : 1;
}
