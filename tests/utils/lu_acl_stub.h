/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
using aclError = int;
using aclrtStream = void*;
struct aclrtPtrAttributes
{
    struct
    {
        int type;
        int id;
    } location;
};
constexpr int ACL_SUCCESS = 0, ACL_RT_THREAD_LEVEL = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEM_LOCATION_TYPE_DEVICE = 0;
static aclrtPtrAttributes g_attr = {{ACL_MEM_LOCATION_TYPE_DEVICE, 0}};
static int aclrtPointerGetAttributes(const void*, aclrtPtrAttributes* attr)
{
    *attr = g_attr;
    return ACL_SUCCESS;
}
static int aclrtGetDevice(int* id)
{
    *id = 0;
    return ACL_SUCCESS;
}
static int aclrtMemGetAddressRange(void* p, void** b, size_t* n)
{
    *b = p;
    *n = 1 << 20;
    return ACL_SUCCESS;
}
static const char* aclrtGetSocName() { return "Ascend950PR"; }
// 故障注入开关（issue #1681 用例置非零值模拟核入队失败；缺省 0 不改变既有用例行为）。
static int g_launch_error = 0;
static int aclrtGetLastError(int) { return ACL_SUCCESS; }
static int aclrtPeekAtLastError(int) { return g_launch_error ? g_launch_error : ACL_SUCCESS; }
static int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
static int aclrtMemcpyAsync(void* dst, size_t capacity, const void* src, size_t count, int, aclrtStream)
{
    if (count == 0)
    {
        return ACL_SUCCESS;
    }
    if (count > capacity || dst == nullptr || src == nullptr)
    {
        return 1;
    }
    std::copy_n(static_cast<const unsigned char*>(src), count, static_cast<unsigned char*>(dst));
    return ACL_SUCCESS;
}
static int aclrtMallocHost(void** pointer, size_t size)
{
    *pointer = std::malloc(size);
    return *pointer == nullptr;
}
static int aclrtFreeHost(void* pointer)
{
    std::free(pointer);
    return ACL_SUCCESS;
}
namespace platform_ascendc
{
struct PlatformAscendCManager
{
    static PlatformAscendCManager* GetInstance()
    {
        static PlatformAscendCManager instance;
        return &instance;
    }
    unsigned GetCoreNumAiv() { return 48; }
};
}  // namespace platform_ascendc
