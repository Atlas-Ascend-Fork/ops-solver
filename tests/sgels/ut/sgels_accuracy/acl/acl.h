/**
 * Copyright (c) 2026 Xztxzt
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// CPU transport fixture only. No device or simulator execution.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <map>
using aclError = int;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0,
              ACL_MEMCPY_DEVICE_TO_HOST = 1;
// Device 内存桩：记录尚未释放的分配；g_failMallocAtCall 为非负时，第 g_mallocCalls 达到该值的那次分配失败
inline std::map<void*, size_t> g_liveAllocations;
inline int g_mallocCalls = 0;
inline int g_failMallocAtCall = -1;
inline int aclrtMalloc(void** p, size_t n, int)
{
    if (g_mallocCalls++ == g_failMallocAtCall)
    {
        *p = nullptr;
        return 1;
    }
    *p = std::malloc(n ? n : 1);
    if (*p == nullptr)
    {
        return 1;
    }
    g_liveAllocations[*p] = n;
    return 0;
}
inline int aclrtFree(void* p)
{
    g_liveAllocations.erase(p);
    std::free(p);
    return 0;
}
inline int aclrtMemcpy(void* d, size_t capacity, const void* s, size_t n, int)
{
    if (!d || !s || n > capacity) return 1;
    std::copy_n(static_cast<const unsigned char*>(s), n, static_cast<unsigned char*>(d));
    return 0;
}
inline int aclrtMemset(void* d, size_t capacity, int v, size_t n)
{
    if (!d || n > capacity) return 1;
    std::fill_n(static_cast<unsigned char*>(d), n, static_cast<unsigned char>(v));
    return 0;
}
inline int aclrtSynchronizeStream(aclrtStream) { return 0; }
int aclInit(const char*);
int aclFinalize();
int aclrtSetDevice(int);
int aclrtResetDevice(int);
int aclrtCreateStream(aclrtStream*);
int aclrtDestroyStream(aclrtStream);
// Error codes follow the public acl_base_rt.h so the fixture can tell parameter failures from allocation failures
constexpr int ACL_ERROR_INVALID_PARAM = 100000;
constexpr int ACL_ERROR_BAD_ALLOC = 200000;
// sgels_test.cpp pulls in test_utils.h (Host memory helpers and FP16 print helpers)
struct aclFloat16
{
    unsigned short val;
};
inline float aclFloat16ToFloat(aclFloat16 value)
{
    const unsigned int sign = static_cast<unsigned int>(value.val >> 15) << 31;
    const unsigned int exponent = (value.val >> 10) & 0x1F;
    unsigned int mantissa = value.val & 0x3FF;
    unsigned int bits = 0;
    if (exponent == 0)
    {
        if (mantissa == 0)
        {
            // keep the sign bit so that -0.0 stays negative
            bits = sign;
        }
        else
        {
            // subnormal: normalise the implicit leading bit
            int shift = 0;
            while ((mantissa & 0x400) == 0)
            {
                mantissa <<= 1;
                ++shift;
            }
            // subnormal value is mantissa * 2^-24; after normalising, the biased exponent is -14 - shift + 127
            bits = sign | ((127 - 14 - shift) << 23) | ((mantissa & 0x3FF) << 13);
        }
    }
    else if (exponent == 31)
    {
        bits = sign | 0x7F800000 | (mantissa << 13);
    }
    else
    {
        bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    std::copy_n(reinterpret_cast<const unsigned char*>(&bits), sizeof(result),
                reinterpret_cast<unsigned char*>(&result));
    return result;
}
inline int aclrtMallocHost(void** p, size_t n)
{
    *p = std::malloc(n ? n : 1);
    return *p ? 0 : ACL_ERROR_BAD_ALLOC;
}
inline int aclrtFreeHost(void* p)
{
    std::free(p);
    return 0;
}
inline const char* aclGetRecentErrMsg() { return nullptr; }
