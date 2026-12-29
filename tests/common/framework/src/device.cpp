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
 * \file device.cpp
 * \brief 设备环境封装的实现。
 */

#include "solver_test/device.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <utility>

namespace
{
// ACL 在一个进程中只能初始化一次，重复调用 aclInit 会返回"重复初始化"错误。
// 因此初始化放在进程级的对象里，由各个 Session 共享。
class Runtime
{
   public:
    Runtime() { solver_test::device::Require(aclInit(nullptr), "aclInit"); }
};

const Runtime& GetRuntime()
{
    static const Runtime runtime;
    return runtime;
}
}  // namespace

namespace solver_test::device
{
void Require(int code, const char* what)
{
    if (code != ACL_SUCCESS)
    {
        throw Error(what, code);
    }
}

int DeviceIdFromEnvironment(const char* fallbackEnv)
{
    const char* name = "NPU_DEVICE_ID";
    const char* value = std::getenv(name);
    if ((value == nullptr || *value == '\0') && fallbackEnv != nullptr)
    {
        name = fallbackEnv;
        value = std::getenv(name);
    }
    if (value == nullptr || *value == '\0')
    {
        return 0;
    }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(value, &end, 10);
    // 拒绝超出 long 或 int 范围的值：strtol 溢出时返回 LONG_MAX 或 LONG_MIN 并设置 errno。
    if (end == value || *end != '\0' || parsed < 0 || errno == ERANGE ||
        parsed > static_cast<long>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument(std::string(name) +
                                    " must be a non-negative integer within the range of int, got '" + value + "'");
    }
    return static_cast<int>(parsed);
}

Session::Session(int deviceId) : deviceId_(deviceId)
{
    (void)GetRuntime();
    Require(aclrtSetDevice(deviceId_), "aclrtSetDevice");
    // 构造函数中途抛出异常时本对象的析构函数不会执行，已经创建的流和句柄要在抛出之前释放。
    try
    {
        Require(aclrtCreateStream(&stream_), "aclrtCreateStream");
        int status = aclsolverCreate(&handle_);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            throw Error("aclsolverCreate", status);
        }
        status = aclsolverSetStream(handle_, stream_);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            throw Error("aclsolverSetStream", status);
        }
    }
    catch (...)
    {
        Release();
        throw;
    }
}

void Session::Release() noexcept
{
    if (handle_ != nullptr)
    {
        (void)aclsolverDestroy(handle_);
        handle_ = nullptr;
    }
    if (stream_ != nullptr)
    {
        (void)aclrtDestroyStream(stream_);
        stream_ = nullptr;
    }
}

Session::~Session() { Release(); }

void Session::Synchronize() const { Require(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream"); }

Buffer::Buffer(std::size_t bytes) : bytes_(bytes)
{
    // Huge pages come from a separate, much larger pool than normal pages, so tests of large matrices are not
    // limited to the normal-page pool of the device.
    if (bytes_ != 0)
    {
        Require(aclrtMalloc(&pointer_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }
}

Buffer::~Buffer()
{
    if (pointer_ != nullptr)
    {
        (void)aclrtFree(pointer_);
    }
}

void Buffer::Upload(const void* host, std::size_t bytes)
{
    if (bytes > bytes_)
    {
        throw std::invalid_argument("Buffer::Upload: the copy is larger than the buffer");
    }
    Require(aclrtMemcpy(pointer_, bytes_, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy host to device");
}

void Buffer::Download(void* host, std::size_t bytes) const
{
    if (bytes > bytes_)
    {
        throw std::invalid_argument("Buffer::Download: the copy is larger than the buffer");
    }
    Require(aclrtMemcpy(host, bytes, pointer_, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy device to host");
}
}  // namespace solver_test::device
