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
#include <cstddef>
#include <cstdint>

#include "acl_rt.h"

using aclrtContext = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 2;

struct aclrtPtrAttributes
{
    struct
    {
        int type;
        int id;
    } location;
};

namespace Mock
{
inline int token;
inline aclrtStream stream = &token;
inline bool failGetStream = false;
inline const void* failRangeFor = nullptr;
inline const void* failAttributesFor = nullptr;
inline const void* deviceAddress = nullptr;
inline int syncError = 0;
inline int launchError = 0;
inline int launches = 0;
inline bool hasContext = true;
inline int contextError = 0;
inline int deviceError = 0;
inline const char* soc = "Ascend950PR";
inline const void* failCopyTo = nullptr;
inline float matrix[24]{};
inline float* matrixAddress = matrix;
inline float* matrixBase = matrix;
inline float tau[4]{};
inline float work[4]{};
inline int currentDevice = 0;
inline int syncs = 0;
inline int info = 99;
}  // namespace Mock

inline int aclrtGetCurrentContext(aclrtContext* ctx)
{
    *ctx = Mock::hasContext ? &Mock::token : nullptr;
    return Mock::contextError;
}

inline const char* aclrtGetSocName() { return Mock::soc; }

inline int aclrtGetDevice(int* id)
{
    *id = Mock::currentDevice;
    return Mock::deviceError;
}

inline size_t DeviceCapacity(const void* ptr)
{
    if (ptr == Mock::matrixAddress)
    {
        return sizeof(Mock::matrix);
    }
    if (ptr == Mock::tau)
    {
        return sizeof(Mock::tau);
    }
    if (ptr == Mock::work)
    {
        return sizeof(Mock::work);
    }
    return ptr == &Mock::info ? sizeof(Mock::info) : 0;
}

inline int aclrtMemGetAddressRange(void* ptr, void** base, size_t* capacity)
{
    if (ptr == Mock::failRangeFor)
    {
        return 1;
    }
    *base = ptr == Mock::matrixAddress ? Mock::matrixBase : ptr;
    *capacity = DeviceCapacity(ptr);
    return *capacity == 0 ? 1 : ACL_SUCCESS;
}

inline int aclrtPointerGetAttributes(const void* ptr, aclrtPtrAttributes* attr)
{
    if (ptr == Mock::failAttributesFor)
    {
        return 1;
    }
    attr->location.type = ptr == Mock::deviceAddress || DeviceCapacity(ptr) != 0 ? ACL_MEM_LOCATION_TYPE_DEVICE : 0;
    return ACL_SUCCESS;
}

inline int aclrtMemcpy(void* dest, size_t capacity, const void* source, size_t size, int)
{
    if (size == 0)
    {
        return ACL_SUCCESS;
    }
    if (size > capacity || dest == nullptr || source == nullptr || dest == Mock::failCopyTo)
    {
        return 1;
    }
    std::copy_n(static_cast<const unsigned char*>(source), size, static_cast<unsigned char*>(dest));
    return ACL_SUCCESS;
}

inline int aclrtGetLastError(int) { return ACL_SUCCESS; }

inline int aclrtPeekAtLastError(int) { return Mock::launchError; }

inline int aclrtSynchronizeStream(aclrtStream stream)
{
    ++Mock::syncs;
    return stream == Mock::stream ? Mock::syncError : 1;
}
