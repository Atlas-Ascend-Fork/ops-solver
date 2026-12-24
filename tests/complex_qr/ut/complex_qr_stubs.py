# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""复数 QR Host 单测共用的精简 ACL / 平台桩头文件（单一来源）。

`test_host_complex_qr_query_nullptr.py` 与 `test_host_complex_qr_runtime.py` 各自把
同一份桩写入临时目录（stubs/acl/acl.h、stubs/tiling/platform/platform_ascendc.h）
后编译真实 Host TU；桩内容收敛到本模块，避免跨文件逐字副本漂移。
"""

ACL_STUB = r"""#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
using aclError = int;
using aclrtStream = void *;
using aclrtContext = void *;
using aclrtEvent = void *;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1, ACL_MEMCPY_DEVICE_TO_DEVICE = 2;
constexpr int ACL_RT_THREAD_LEVEL = 0, ACL_MEM_LOCATION_TYPE_DEVICE = 0, ACL_MEM_LOCATION_TYPE_HOST = 1;
struct aclrtPtrAttributes { struct { int type; int id; } location; };
inline std::map<void *, size_t> deviceRange;  // aclrtMalloc 得到的 "Device" 内存；其余指针一律按 Host 内存对待
inline int aclrtMalloc(void **p, size_t n, int) { *p = std::malloc(n); deviceRange[*p] = n; return ACL_SUCCESS; }
inline int aclrtMemcpy(void *d, size_t, const void *s, size_t n, int) { std::memcpy(d, s, n); return ACL_SUCCESS; }
inline int aclrtMemcpyAsync(void *d, size_t, const void *s, size_t n, int, aclrtStream) { std::memcpy(d, s, n); return ACL_SUCCESS; }
inline int aclrtSynchronizeStream(aclrtStream) { return ACL_SUCCESS; }
inline int aclrtGetLastError(int) { return ACL_SUCCESS; }
inline int aclrtPeekAtLastError(int) { return ACL_SUCCESS; }
inline int aclrtGetDevice(int *d) { *d = 0; return ACL_SUCCESS; }
inline int aclrtPointerGetAttributes(const void *p, aclrtPtrAttributes *a)
{
    a->location.type = ACL_MEM_LOCATION_TYPE_HOST;
    if (deviceRange.count(const_cast<void *>(p))) a->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    a->location.id = 0;
    return ACL_SUCCESS;
}
inline int aclrtMemGetAddressRange(void *p, void **base, size_t *n) { *base = p; *n = deviceRange[p]; return ACL_SUCCESS; }
inline const char *aclrtGetSocName() { return "Ascend950PR"; }
inline int aclrtMallocHost(void **p, size_t n) { *p = std::malloc(n); return ACL_SUCCESS; }
inline int aclrtFreeHost(void *p) { std::free(p); return ACL_SUCCESS; }
"""
PLATFORM_STUB = r"""#pragma once
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager *GetInstance() { static PlatformAscendCManager instance; return &instance; }
    unsigned GetCoreNumAic() { return 24; }
    unsigned GetCoreNumAiv() { return 48; }
};
}"""
