# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""In-memory ACL transport for CPU-only solver test programs."""

ACL_STUB = r"""#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <map>
using aclError = int;
using aclrtStream = void*;
using aclrtMemMallocPolicy = int;
constexpr int ACL_SUCCESS = 0, ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_ERROR_INVALID_PARAM = 100000;
struct aclFloat16 { unsigned short val; };
inline float aclFloat16ToFloat(aclFloat16) { return 0.0f; }
// Device 内存桩：记录每块尚未释放的分配，供用例检查失败路径是否泄漏
inline std::map<void*, size_t> g_liveAllocations;
inline int aclrtMalloc(void** p, size_t n, int)
{
    *p = std::malloc(n ? n : 1);
    if (*p == nullptr) return 1;
    g_liveAllocations[*p] = n;
    return 0;
}
inline int aclrtFree(void* p)
{
    g_liveAllocations.erase(p);
    std::free(p);
    return 0;
}
// 故障开关：g_failMemcpyDir 等于该方向的拷贝一律失败（-1 表示不注入）
inline int g_failMemcpyDir = -1;
inline int aclrtMemcpy(void* d, size_t capacity, const void* s, size_t n, int dir)
{
    if (dir == g_failMemcpyDir) return 1;
    if (!d || !s || n > capacity) return 1;
    std::copy_n(static_cast<const unsigned char*>(s), n,
                static_cast<unsigned char*>(d));
    return 0;
}
inline int aclrtMemset(void* d, size_t capacity, int v, size_t n) {
    if (!d || n > capacity) return 1;
    std::fill_n(static_cast<unsigned char*>(d), n, static_cast<unsigned char>(v));
    return 0;
}
// 故障开关：g_failSync 非零时流同步失败
inline int g_failSync = 0;
inline int aclrtSynchronizeStream(aclrtStream) { return g_failSync; }
inline int aclrtMallocHost(void** p, size_t n)
{
    return aclrtMalloc(p, n, ACL_MEM_MALLOC_HUGE_FIRST);
}
inline int aclrtFreeHost(void* p)
{
    g_liveAllocations.erase(p);
    std::free(p);
    return 0;
}
inline const char* aclGetRecentErrMsg() { return nullptr; }
inline int aclInit(const char*) { return 0; }
inline int aclFinalize() { return 0; }
inline int aclrtSetDevice(int) { return 0; }
inline int aclrtResetDevice(int) { return 0; }
inline int aclrtCreateStream(aclrtStream* stream)
{
    static int token = 0;
    *stream = &token;
    return 0;
}
inline int aclrtDestroyStream(aclrtStream) { return 0; }
int aclrtMemsetAsync(void*, size_t, int, size_t, aclrtStream);
int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream);
"""
