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

#include <string>

#include "cann_ops_solver.h"

namespace
{
using AclsolverLogger::Reject;
using AclsolverLogger::Trace;
}  // namespace

extern "C"
{
    aclsolverStatus_t aclsolverLoggerSetCallback(aclsolverLoggerCallback_t callback)
    {
        Trace("aclsolverLoggerSetCallback", (callback != nullptr) ? "callback=set" : "callback=null");
        std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
        AclsolverLogger::State().callback = callback;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverLoggerSetFile(FILE* file)
    {
        if (file == nullptr)
        {
            Reject("aclsolverLoggerSetFile", "file is null");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        Trace("aclsolverLoggerSetFile", "file=set");
        FILE* previous = nullptr;
        {
            std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
            AclsolverLogger::Config& config = AclsolverLogger::State();
            // The caller owns config.sink; only the file opened through aclsolverLoggerOpenFile or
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

    aclsolverStatus_t aclsolverLoggerOpenFile(const char* logFile)
    {
        if (logFile == nullptr)
        {
            Reject("aclsolverLoggerOpenFile", "logFile is null");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        FILE* file = std::fopen(logFile, "w");
        if (file == nullptr)
        {
            Reject("aclsolverLoggerOpenFile", "logFile cannot be opened");
            return ACLSOLVER_STATUS_INTERNAL_ERROR;
        }
        FILE* previous = nullptr;
        {
            std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
            AclsolverLogger::Config& config = AclsolverLogger::State();
            previous = config.ownedFile;
            AclsolverLogger::NoteSinkChanged(config);
            config.sink = nullptr;
            config.ownedFile = file;
        }
        AclsolverLogger::WaitForPreviousWriters();
        if (previous != nullptr)
        {
            std::fclose(previous);
        }
        // Logging takes the same mutex, so it must happen after the lock is released.
        Trace("aclsolverLoggerOpenFile", "opened");
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverLoggerSetLevel(int level)
    {
        if (level < ACLSOLVER_LOG_LEVEL_OFF || level > AclsolverLogger::LOG_LEVEL_MAX)
        {
            Reject("aclsolverLoggerSetLevel", "level is outside [0, 5]");
            return ACLSOLVER_STATUS_INVALID_VALUE;
        }
        const std::string detail = "level=" + std::to_string(level);
        Trace("aclsolverLoggerSetLevel", detail.c_str());
        std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
        AclsolverLogger::State().level = level;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverLoggerSetMask(int mask)
    {
        const std::string detail = "mask=" + std::to_string(mask);
        Trace("aclsolverLoggerSetMask", detail.c_str());
        std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
        AclsolverLogger::State().mask = mask;
        return ACLSOLVER_STATUS_SUCCESS;
    }

    aclsolverStatus_t aclsolverLoggerForceDisable(void)
    {
        Trace("aclsolverLoggerForceDisable", "disabled");
        std::lock_guard<std::mutex> guard(AclsolverLogger::Mutex());
        AclsolverLogger::State().forceDisabled = true;
        return ACLSOLVER_STATUS_SUCCESS;
    }
}  // extern "C"
