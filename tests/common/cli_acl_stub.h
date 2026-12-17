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
#include <cstddef>
#include <cstdint>
#include <map>
#include <new>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 1, ACL_ERROR_BAD_ALLOC = 2;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
struct aclFloat16
{
    unsigned short val;
};
inline float aclFloat16ToFloat(aclFloat16 value) { return static_cast<float>(value.val); }
inline const char* aclGetRecentErrMsg() { return nullptr; }
inline const char* aclrtGetSocName() { return "Ascend950PR"; }
inline int aclInit(const char*) { return ACL_SUCCESS; }
inline int aclFinalize() { return ACL_SUCCESS; }
inline int aclrtSetDevice(int) { return ACL_SUCCESS; }
inline int aclrtResetDevice(int) { return ACL_SUCCESS; }
inline int aclrtCreateStream(aclrtStream* stream)
{
    static int token = 0;
    *stream = &token;
    return ACL_SUCCESS;
}
inline int aclrtDestroyStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtMallocHost(void** pointer, size_t size)
{
    // The CLI fixtures use small matrices. Bound each simulated Host allocation to 1 MiB.
    constexpr size_t MAX_CLI_BUFFER_BYTES = 1024 * 1024;
    if (pointer == nullptr || size == 0 || size > MAX_CLI_BUFFER_BYTES)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    *pointer = new (std::nothrow) char[size]();
    return *pointer == nullptr ? ACL_ERROR_BAD_ALLOC : ACL_SUCCESS;
}
inline int aclrtFreeHost(void* pointer)
{
    delete[] static_cast<char*>(pointer);
    return ACL_SUCCESS;
}

// Track the requested device allocation so Cpotrf can check the devInfo buffer size.
inline std::map<void*, size_t> g_devSizes;
inline int aclrtMalloc(void** pointer, size_t size, int)
{
    const int status = aclrtMallocHost(pointer, size == 0 ? 1 : size);
    if (status == ACL_SUCCESS)
    {
        g_devSizes[*pointer] = size;
    }
    return status;
}
inline int aclrtFree(void* pointer)
{
    g_devSizes.erase(pointer);
    return aclrtFreeHost(pointer);
}
