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
#include <array>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "acl_rt.h"

using aclrtContext = void*;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_RT_THREAD_LEVEL = 0;
constexpr int ACL_MEM_LOCATION_TYPE_DEVICE = 1;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 2;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 3;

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
inline const char* soc = "Ascend950PR";
inline const void* failCopyTo = nullptr;
inline const void* failCopyFrom = nullptr;
inline double matrix[24]{};
inline double rhs[24]{};
inline int64_t pivots[3]{1, 2, 3};
inline int info = 99;

// Keep the original small buffers for the span checks. Multi-column FP64
// tests register their exact device extents and count only transfers of B.
inline std::vector<double> batchFactors;
inline std::vector<double> batchRhs;
inline std::vector<int64_t> batchPivots;
inline const auto callerThread = std::this_thread::get_id();
inline size_t rhsReads = 0;
inline size_t rhsWrites = 0;

struct LaneRecord
{
    std::thread::id owner;
    int hits = 0;
};

struct ObservedRhs
{
    LaneRecord* b;
    void SolveValidated() const
    {
        b->owner = std::this_thread::get_id();
        ++b->hits;
    }
};

// Require one visit per active column and stable lane ownership across batches.
template <template <class> class Team>
inline bool CheckTeam(unsigned int reduced, int64_t tail)
{
    std::array<LaneRecord, 32> records{};
    Team<ObservedRhs> team(ObservedRhs{records.data()}, 1);
    team.Run(32, 4);
    const auto first = records;
    for (unsigned int lane = 0; lane < 4; ++lane)
    {
        if (first[lane].hits != 1 || (first[lane].owner == callerThread) != (lane == 0))
        {
            return false;
        }
    }
    for (int step = 0; step < 12; ++step)
    {
        const int64_t count = step % 2 == 0 ? tail : 32;
        const unsigned int lanes = step % 2 == 0 ? reduced : 4;
        records.fill({});
        team.Run(count, lanes);
        for (int64_t j = 0; j < 32; ++j)
        {
            if (records[j].hits != (j < count ? 1 : 0) || (j < count && records[j].owner != first[j % lanes].owner))
            {
                return false;
            }
        }
    }
    return true;
}

enum class PackFault
{
    NONE,
    ALLOC,
    LAUNCH,
    SYNC,
    SYNC_ONCE,
    COPY,
    SECOND_COPY,
    FREE
};

struct PackTrace
{
    PackFault fault = PackFault::NONE;
    std::vector<uint32_t> buffer;
    int allocations = 0;
    int releases = 0;
    int launches = 0;
    int copies = 0;
    int64_t nextColumn = 0;
    int64_t directReads = 0;
    size_t bytes = 0;
    bool checked = false;
    int syncs = 0;
    bool synced = false;

    // Emulate the device kernel byte for byte, without interpreting the FP64 components.
    bool PackColumns(bool upper, bool complexData, int64_t n, int64_t lda, int64_t first, int64_t count)
    {
        const size_t stride = (complexData ? 2U : 1U) * sizeof(double);
        if (n <= 0 || lda < n || stride * lda * n != batchFactors.size() * sizeof(double) || first != nextColumn ||
            count <= 0 || count > n - first)
        {
            return false;
        }
        bytes = 0;
        checked = false;
        synced = false;
        ++launches;
        const size_t capacity = buffer.size() * sizeof(uint32_t);
        const auto* src = reinterpret_cast<const unsigned char*>(batchFactors.data());
        auto* dest = reinterpret_cast<unsigned char*>(buffer.data());
        for (int64_t j = first; j < first + count; ++j)
        {
            const int64_t row = upper ? 0 : j;
            const size_t size = stride * (upper ? j + 1 : n - j);
            if (size > capacity - bytes)
            {
                return false;
            }
            std::copy_n(src + stride * (j * lda + row), size, dest + bytes);
            bytes += size;
        }
        nextColumn += count;
        return true;
    }
};
inline PackTrace pack;

inline bool InBuffer(const void* ptr, const std::vector<double>& buffer)
{
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    const auto begin = reinterpret_cast<uintptr_t>(buffer.data());
    return address >= begin && address - begin < buffer.size() * sizeof(double);
}
}  // namespace Mock

inline int aclrtMalloc(void** ptr, size_t bytes, int policy)
{
    auto& trace = Mock::pack;
    ++trace.allocations;
    constexpr size_t limit = 16 * 1024 * 1024;
    if (ptr == nullptr || bytes == 0 || bytes > limit || policy != ACL_MEM_MALLOC_HUGE_FIRST || !trace.buffer.empty() ||
        trace.fault == Mock::PackFault::ALLOC)
    {
        return 1;
    }
    trace.buffer.resize(bytes / sizeof(uint32_t));
    *ptr = trace.buffer.data();
    return ACL_SUCCESS;
}

inline int aclrtFree(void* ptr)
{
    auto& trace = Mock::pack;
    ++trace.releases;
    if (trace.buffer.empty() || ptr != trace.buffer.data())
    {
        return 1;
    }
    trace.buffer.clear();
    return trace.fault == Mock::PackFault::FREE ? 1 : ACL_SUCCESS;
}

inline int aclrtGetCurrentContext(aclrtContext* ctx)
{
    *ctx = Mock::hasContext ? &Mock::token : nullptr;
    return ACL_SUCCESS;
}

inline const char* aclrtGetSocName() { return Mock::soc; }

inline int aclrtGetDevice(int* id)
{
    *id = 0;
    return ACL_SUCCESS;
}

inline size_t DeviceCapacity(const void* ptr)
{
    if (ptr == Mock::batchFactors.data())
    {
        return Mock::batchFactors.size() * sizeof(double);
    }
    if (ptr == Mock::batchRhs.data())
    {
        return Mock::batchRhs.size() * sizeof(double);
    }
    if (ptr == Mock::batchPivots.data())
    {
        return Mock::batchPivots.size() * sizeof(int64_t);
    }
    if (ptr == Mock::rhs)
    {
        return sizeof(Mock::rhs);
    }
    if (ptr == Mock::matrix)
    {
        return sizeof(Mock::matrix);
    }
    if (ptr == Mock::pivots)
    {
        return sizeof(Mock::pivots);
    }
    return ptr == &Mock::info ? sizeof(Mock::info) : 0;
}

inline int aclrtMemGetAddressRange(void* ptr, void** base, size_t* capacity)
{
    if (ptr == Mock::failRangeFor)
    {
        return 1;
    }
    *base = ptr;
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

inline int aclrtMemcpy(void* dest, size_t capacity, const void* source, size_t size, int kind)
{
    if (size == 0)
    {
        return ACL_SUCCESS;
    }
    if (size > capacity || dest == nullptr || source == nullptr || dest == Mock::failCopyTo ||
        source == Mock::failCopyFrom || std::this_thread::get_id() != Mock::callerThread)
    {
        return 1;
    }
    auto& trace = Mock::pack;
    if (source == trace.buffer.data())
    {
        ++trace.copies;
        if (!trace.synced || kind != ACL_MEMCPY_DEVICE_TO_HOST || size != trace.bytes ||
            trace.fault == Mock::PackFault::COPY || (trace.fault == Mock::PackFault::SECOND_COPY && trace.copies == 2))
        {
            return 1;
        }
    }
    trace.directReads += Mock::InBuffer(source, Mock::batchFactors);
    Mock::rhsReads += Mock::InBuffer(source, Mock::batchRhs);
    Mock::rhsWrites += Mock::InBuffer(dest, Mock::batchRhs);
    std::copy_n(static_cast<const unsigned char*>(source), size, static_cast<unsigned char*>(dest));
    return ACL_SUCCESS;
}

inline int aclrtGetLastError(int) { return ACL_SUCCESS; }

inline int aclrtPeekAtLastError(int)
{
    Mock::pack.checked = true;
    return Mock::pack.fault == Mock::PackFault::LAUNCH ? 1 : Mock::launchError;
}

inline int aclrtSynchronizeStream(aclrtStream stream)
{
    if (Mock::pack.launches != 0)
    {
        auto& trace = Mock::pack;
        ++trace.syncs;
        trace.synced = trace.checked && trace.fault != Mock::PackFault::SYNC &&
                       (trace.fault != Mock::PackFault::SYNC_ONCE || trace.syncs > 1);
        if (!Mock::pack.synced)
        {
            return 1;
        }
    }
    return stream == Mock::stream ? Mock::syncError : 1;
}
