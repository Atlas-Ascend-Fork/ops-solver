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
 * \file acl_runtime_guard.h
 * \brief 设备测试入口共用的 ACL/solver 资源 RAII 守卫。
 */

#ifndef ACL_RUNTIME_GUARD_H
#define ACL_RUNTIME_GUARD_H

#include <cstdint>

#include "acl/acl.h"
#include "cann_ops_solver.h"

// 设备测试入口共用守卫：构造后按创建顺序置 initialized/deviceSet 并填入
// handle/stream；析构按 handle → stream → device → finalize 逆序释放。
// 提前返回（cheevj n==0 负向用例）与异常抛出（complex_qr manifest 解析）
// 都会触发同一析构路径，避免两份逐行副本各自漂移。
struct AclRuntimeGuard
{
    int32_t device = 0;
    bool initialized = false;
    bool deviceSet = false;
    aclsolverHandle_t handle = nullptr;
    aclrtStream stream = nullptr;

    explicit AclRuntimeGuard(int32_t deviceId = 0) : device(deviceId) {}

    ~AclRuntimeGuard()
    {
        if (handle != nullptr)
        {
            (void)aclsolverDestroy(handle);
        }
        if (stream != nullptr)
        {
            (void)aclrtDestroyStream(stream);
        }
        if (deviceSet)
        {
            (void)aclrtResetDevice(device);
        }
        if (initialized)
        {
            (void)aclFinalize();
        }
    }

    AclRuntimeGuard(const AclRuntimeGuard &) = delete;
    AclRuntimeGuard &operator=(const AclRuntimeGuard &) = delete;
    AclRuntimeGuard(AclRuntimeGuard &&) = delete;
    AclRuntimeGuard &operator=(AclRuntimeGuard &&) = delete;
};

#endif  // ACL_RUNTIME_GUARD_H
