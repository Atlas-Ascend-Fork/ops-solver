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
 * \file device.h
 * \brief 设备环境封装：ACL 初始化、流、句柄和设备内存缓冲区。
 *
 * 所有 ACL 调用在失败时抛出 device::Error，测试代码不需要逐个检查返回码。
 */

#ifndef TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_DEVICE_H
#define TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_DEVICE_H

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_solver.h"

namespace solver_test::device
{
class Error : public std::runtime_error
{
   public:
    Error(const std::string& what, int code)
        : std::runtime_error(what + " failed with error code " + std::to_string(code))
    {
    }
};

// ACL 调用失败时抛出 device::Error。
void Require(int code, const char* what);

// 优先使用 NPU_DEVICE_ID，未设置时可指定备用环境变量名，均未设置时为 0。
// 取值不是非负整数，或者超出 int 的范围时抛出 std::invalid_argument。
int DeviceIdFromEnvironment(const char* fallbackEnv = nullptr);

// 设备环境：选择设备、创建流和求解器句柄。析构时按相反的顺序释放。
// ACL 的初始化在整个进程中只进行一次，由全部 Session 共享，因此可以有多个 Session。
class Session
{
   public:
    explicit Session(int deviceId = 0);
    ~Session();

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    aclsolverHandle_t Handle() const { return handle_; }

    aclrtStream Stream() const { return stream_; }

    // 等待流上的全部操作完成。
    void Synchronize() const;

   private:
    // 释放已经创建的句柄和流，与构造的顺序相反。构造函数中途失败时也会调用。
    void Release() noexcept;

    int deviceId_;
    aclrtStream stream_ = nullptr;
    aclsolverHandle_t handle_ = nullptr;
};

// 设备内存缓冲区。大小为 0 时不分配内存，Get() 返回 nullptr。
class Buffer
{
   public:
    explicit Buffer(std::size_t bytes);
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void* Get() const { return pointer_; }

    template <typename T>
    T* As() const
    {
        return static_cast<T*>(pointer_);
    }

    std::size_t Bytes() const { return bytes_; }

    // 从主机内存复制 bytes 字节到缓冲区。bytes 超过缓冲区大小时抛出 std::invalid_argument。
    void Upload(const void* host, std::size_t bytes);

    // 把缓冲区的前 bytes 字节复制到主机内存。bytes 超过缓冲区大小时抛出 std::invalid_argument。
    void Download(void* host, std::size_t bytes) const;

   private:
    void* pointer_ = nullptr;
    std::size_t bytes_ = 0;
};

template <typename T>
void UploadVector(Buffer& buffer, const std::vector<T>& host)
{
    if (!host.empty())
    {
        buffer.Upload(host.data(), host.size() * sizeof(T));
    }
}

template <typename T>
std::vector<T> DownloadVector(const Buffer& buffer, std::size_t count)
{
    std::vector<T> host(count);
    if (count != 0)
    {
        buffer.Download(host.data(), count * sizeof(T));
    }
    return host;
}
}  // namespace solver_test::device

#endif  // TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_DEVICE_H
