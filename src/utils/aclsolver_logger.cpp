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
 * \file aclsolver_logger.cpp
 * \brief aclsolver logging API implementations.
 */

#include "aclsolver_logger.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdio>

#include "cann_ops_solver.h"

namespace
{
using AclsolverLogger::Reject;
using AclsolverLogger::Trace;

// Writes prefix followed by the decimal value into a zero-initialized stack buffer without allocating.
void FormatDetail(char* buffer, std::size_t size, const char* prefix, int value)
{
    if (size == 0)
    {
        return;
    }
    buffer[0] = '\0';
    const bool negative = value < 0;
    unsigned int magnitude = negative ? static_cast<unsigned int>(-(value + 1)) + 1U : static_cast<unsigned int>(value);
    char digits[12] = {};
    std::size_t digitCount = 0;
    do
    {
        digits[digitCount++] = static_cast<char>('0' + magnitude % 10U);
        magnitude /= 10U;
    } while (magnitude != 0U);
    std::size_t prefixLength = 0;
    while (prefix[prefixLength] != '\0')
    {
        ++prefixLength;
    }
    const std::size_t signCount = negative ? 1U : 0U;
    if (prefixLength + signCount + digitCount + 1 > size)
    {
        return;
    }
    std::size_t used = 0;
    for (std::size_t index = 0; index < prefixLength; ++index)
    {
        buffer[used++] = prefix[index];
    }
    if (negative)
    {
        buffer[used++] = '-';
    }
    while (digitCount > 0)
    {
        buffer[used++] = digits[--digitCount];
    }
    buffer[used] = '\0';
}

// Creates or truncates a regular file for writing. Symbolic links are not followed, a FIFO does not block
// the call, and anything that is not a regular file is rejected.
FILE* OpenRegularFile(const char* path)
{
    const int descriptor = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC,
                                S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH | S_IWOTH);
    if (descriptor < 0)
    {
        return nullptr;
    }
    struct stat status
    {
    };
    if (fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode))
    {
        close(descriptor);
        return nullptr;
    }
    const int flags = fcntl(descriptor, F_GETFL);
    if (flags < 0 || fcntl(descriptor, F_SETFL, flags & ~O_NONBLOCK) != 0)
    {
        close(descriptor);
        return nullptr;
    }
    FILE* file = fdopen(descriptor, "w");
    if (file == nullptr)
    {
        close(descriptor);
    }
    return file;
}
}  // namespace

extern "C"
{
    aclsolverStatus_t aclsolverDnLoggerSetCallback(aclsolverLoggerCallback_t callback)
    {
        Trace("aclsolverDnLoggerSetCallback", (callback != nullptr) ? "callback=set" : "callback=null");
        std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
        AclsolverLogger::State().callback = callback;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnLoggerSetFile(FILE* file)
    {
        if (file == nullptr)
        {
            Reject("aclsolverDnLoggerSetFile", "file is null");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        Trace("aclsolverDnLoggerSetFile", "file=set");
        FILE* previous = nullptr;
        {
            std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
            AclsolverLogger::Config& config = AclsolverLogger::State();
            // The caller owns config.sink; only the file opened through aclsolverDnLoggerOpenFile or
            // the environment is closed here.
            previous = config.ownedFile;
            config.ownedFile = nullptr;
            AclsolverLogger::NoteSinkChanged(config);
            config.sink = file;
        }
        // Messages still being written go to the previous sink: wait for them before the caller
        // may close it.
        AclsolverLogger::WaitForPreviousWriters();
        if (previous != nullptr)
        {
            std::fclose(previous);
        }
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnLoggerOpenFile(const char* logFile)
    {
        if (logFile == nullptr)
        {
            Reject("aclsolverDnLoggerOpenFile", "logFile is null");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        if (*logFile == '\0')
        {
            Reject("aclsolverDnLoggerOpenFile", "logFile is empty");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        FILE* file = nullptr;
        FILE* previous = nullptr;
        {
            std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
            AclsolverLogger::Config& config = AclsolverLogger::State();
            if (config.forceDisabled)
            {
                // Logging is disabled for the run: the file is neither created nor truncated.
                return ACLSOLVER_STATUS_SUCCESS;
            }
            file = OpenRegularFile(logFile);
            if (file != nullptr)
            {
                previous = config.ownedFile;
                AclsolverLogger::NoteSinkChanged(config);
                config.sink = nullptr;
                config.ownedFile = file;
            }
        }
        if (file == nullptr)
        {
            Reject("aclsolverDnLoggerOpenFile", "logFile cannot be opened");
            return ACLSOLVER_STATUS_INTERNAL_ERROR;
        }
        AclsolverLogger::WaitForPreviousWriters();
        if (previous != nullptr)
        {
            std::fclose(previous);
        }
        // Logging takes the same mutex, so it must happen after the lock is released.
        Trace("aclsolverDnLoggerOpenFile", "opened");
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnLoggerSetLevel(int level)
    {
        if (level < ACLSOLVER_LOG_LEVEL_OFF || level > AclsolverLogger::LOG_LEVEL_MAX)
        {
            Reject("aclsolverDnLoggerSetLevel", "level is outside [0, 5]");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        char detail[32] = {};
        FormatDetail(detail, sizeof(detail), "level=", level);
        Trace("aclsolverDnLoggerSetLevel", detail);
        std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
        AclsolverLogger::State().level = level;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnLoggerSetMask(int mask)
    {
        char detail[32] = {};
        FormatDetail(detail, sizeof(detail), "mask=", mask);
        Trace("aclsolverDnLoggerSetMask", detail);
        std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
        AclsolverLogger::State().mask = mask;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverDnLoggerForceDisable(void)
    {
        Trace("aclsolverDnLoggerForceDisable", "disabled");
        FILE* previous = nullptr;
        {
            std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
            AclsolverLogger::Config& config = AclsolverLogger::State();
            config.forceDisabled = true;
            previous = config.ownedFile;
            config.ownedFile = nullptr;
            config.sink = nullptr;
            config.callback = nullptr;
            config.staleOwnedBefore = config.nextWriterId;
            config.staleOwnedWriters = config.activeOwnedWriters;
            config.staleSinkBefore = config.nextWriterId;
            config.staleSinkWriters = config.activeSinkWriters;
            AclsolverLogger::NoteSinkChanged(config);
        }
        // Messages still being written to a library-owned or caller-supplied file finish before this
        // call returns; messages written to the default standard output are not waited for.
        AclsolverLogger::WaitForDetachedWriters();
        if (previous != nullptr)
        {
            std::fclose(previous);
        }
        return ACLSOLVER_STATUS_SUCCESS;
    }
}  // extern "C"
