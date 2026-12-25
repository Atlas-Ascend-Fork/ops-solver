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
 * \file aclsolver_logger.h
 * \brief Process-wide logging state shared by the logger API and the error reporting path.
 *
 * The state is header-only because existing host tests compile the error reporting translation unit
 * on its own, so it must be able to log without linking aclsolver_logger.cpp. The public
 * aclsolverLogger* entry points live in aclsolver_logger.cpp.
 */

#ifndef ACLSOLVER_UTILS_LOGGER_H
#define ACLSOLVER_UTILS_LOGGER_H

#include <fcntl.h>
#include <sys/auxv.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <string>

#include "cann_ops_solver_common.h"

#if defined(__GLIBC__) && !defined(_GNU_SOURCE)
#error "secure_getenv requires _GNU_SOURCE"
#endif

namespace AclsolverLogger
{
constexpr int LOG_LEVEL_MAX = ACLSOLVER_LOG_LEVEL_API_TRACE;
constexpr int LOG_MASK_MAX = ACLSOLVER_LOG_MASK_ERROR | ACLSOLVER_LOG_MASK_TRACE | ACLSOLVER_LOG_MASK_HINTS |
                             ACLSOLVER_LOG_MASK_INFO | ACLSOLVER_LOG_MASK_API_TRACE;
constexpr int LOG_PATH_MAX = 512;

struct Config
{
    aclsolverLoggerCallback_t callback = nullptr;
    FILE* sink = nullptr;
    FILE* ownedFile = nullptr;
    // Messages still being written to a sink that has since been replaced; see NoteSinkChanged.
    int staleWriters = 0;
    int activeWriters = 0;
    std::size_t nextWriterId = 0;
    std::size_t staleBefore = 0;
    int level = ACLSOLVER_LOG_LEVEL_OFF;
    int mask = ACLSOLVER_LOG_MASK_OFF;
    bool forceDisabled = false;
};

inline std::mutex& Mutex()
{
    static std::mutex mutex;
    return mutex;
}

// Signalled when the last message written to a replaced sink has finished.
inline std::condition_variable& Idle()
{
    static std::condition_variable idle;
    return idle;
}

// The environment is untrusted input and stays unread in privileged processes: an attacker-controlled
// variable must not make a setuid program create or write a file of the attacker's choice.
inline const char* EnvironmentValue(const char* name)
{
#if defined(__GLIBC__) || defined(__BIONIC__)
    return secure_getenv(name);
#else
    return (getauxval(AT_SECURE) != 0) ? nullptr : std::getenv(name);
#endif
}

// Returns a value in [0, 31], or -1 when text is absent or is not a plain decimal integer.
inline int ParseInteger(const char* text)
{
    if (text == nullptr || *text == '\0')
    {
        return -1;
    }
    char* end = nullptr;
    long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 || value > LOG_MASK_MAX)
    {
        return -1;
    }
    return static_cast<int>(value);
}

// Replaces the first "%i" in path with the process id and stores the result in expanded. Returns
// false when the result does not fit; the caller then keeps standard output instead of a truncated name.
inline bool ExpandProcessId(const char* path, std::string& expanded)
{
    expanded = path;
    const size_t marker = expanded.find("%i");
    if (marker == std::string::npos)
    {
        return true;
    }
    const std::string name =
        expanded.substr(0, marker) + std::to_string(static_cast<long>(getpid())) + expanded.substr(marker + 2);
    if (name.size() >= LOG_PATH_MAX)
    {
        return false;
    }
    expanded = name;
    return true;
}

// Opens the log file named by the environment. Symbolic links are not followed and an existing file is
// appended to rather than truncated, and only when it belongs to the current user, so that a hostile
// variable cannot overwrite or write into a file of someone else's choosing.
inline FILE* OpenEnvironmentLog(const char* path)
{
#if defined(O_CLOEXEC) && defined(O_NOFOLLOW)
    int descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (descriptor < 0 && errno == EEXIST)
    {
        descriptor = open(path, O_WRONLY | O_APPEND | O_NOFOLLOW | O_CLOEXEC);
        struct stat status
        {
        };
        if (descriptor >= 0 && (fstat(descriptor, &status) != 0 || status.st_uid != geteuid()))
        {
            close(descriptor);
            return nullptr;
        }
    }
    if (descriptor < 0)
    {
        return nullptr;
    }
    FILE* file = fdopen(descriptor, "a");
    if (file == nullptr)
    {
        close(descriptor);
    }
    return file;
#else
    return std::fopen(path, "w");
#endif
}

// Initial settings read from ACLSOLVERDN_LOG_LEVEL, ACLSOLVERDN_LOG_MASK and ACLSOLVERDN_LOG_FILE. An
// invalid level or mask leaves logging off; a file that cannot be opened leaves stdout as the sink.
inline Config InitialConfig()
{
    Config config;
    int value = ParseInteger(EnvironmentValue("ACLSOLVERDN_LOG_LEVEL"));
    if (value >= 0 && value <= LOG_LEVEL_MAX)
    {
        config.level = value;
    }
    value = ParseInteger(EnvironmentValue("ACLSOLVERDN_LOG_MASK"));
    if (value >= 0)
    {
        config.mask = value;
    }
    // The output file is only created when the environment can actually enable logging.
    const char* file = EnvironmentValue("ACLSOLVERDN_LOG_FILE");
    if (config.level > ACLSOLVER_LOG_LEVEL_OFF && config.mask != ACLSOLVER_LOG_MASK_OFF && file != nullptr &&
        *file != '\0')
    {
        std::string path;
        if (ExpandProcessId(file, path))
        {
            config.ownedFile = OpenEnvironmentLog(path.c_str());
        }
    }
    return config;
}

inline Config& State()
{
    static Config config = InitialConfig();
    return config;
}

inline bool IsEnabled(const Config& config, int level)
{
    return !config.forceDisabled && level >= ACLSOLVER_LOG_LEVEL_ERROR && level <= ACLSOLVER_LOG_LEVEL_API_TRACE &&
           level <= config.level && (config.mask & (1 << (level - 1))) != 0;
}

inline const char* LevelName(int level)
{
    static const char* const names[] = {"Off", "Error", "Trace", "Hints", "Info", "ApiTrace"};
    return (level >= ACLSOLVER_LOG_LEVEL_OFF && level <= ACLSOLVER_LOG_LEVEL_API_TRACE) ? names[level] : "Unknown";
}

inline const char* NameOf(const char* functionName) { return (functionName != nullptr) ? functionName : "aclsolver"; }

inline const char* TextOf(const char* message) { return (message != nullptr) ? message : ""; }

// The caller owns config.sink; only the file opened through aclsolverDnLoggerOpenFile or the
// environment is closed by aclsolver.
inline FILE* SinkOf(const Config& config)
{
    if (config.ownedFile != nullptr)
    {
        return config.ownedFile;
    }
    return (config.sink != nullptr) ? config.sink : stdout;
}

// One message written to the current sink. The file is written with Mutex() released: fprintf
// takes the lock of the output stream, and a caller that already holds that lock and then calls
// into this library would otherwise wait for Mutex() while a writer waits for the stream lock.
class FileWrite
{
   public:
    // Must run with Mutex() held, so that the sink cannot be replaced in the meantime.
    void Begin(Config& config)
    {
        sink = SinkOf(config);
        id = config.nextWriterId++;
        ++config.activeWriters;
    }

    // Runs with Mutex() released. One fprintf is atomic among stdio users.
    void Write(int level, const char* functionName, const char* message)
    {
        fprintf(sink, "[ACLSOLVER][%s][%s] %s\n", LevelName(level), NameOf(functionName), TextOf(message));
        fflush(sink);
    }

    ~FileWrite()
    {
        if (sink != nullptr)
        {
            std::lock_guard<std::mutex> guard(Mutex());
            auto& config = State();
            --config.activeWriters;
            if (id < config.staleBefore && --config.staleWriters == 0)
            {
                Idle().notify_all();
            }
        }
    }

    FileWrite() = default;

    FileWrite(const FileWrite&) = delete;
    FileWrite& operator=(const FileWrite&) = delete;

   private:
    FILE* sink = nullptr;
    std::size_t id = 0;
};

// Must run with Mutex() held whenever the sink changes: the messages being written at that
// moment are the last ones written to the previous sink.
inline void NoteSinkChanged(Config& config)
{
    config.staleBefore = config.nextWriterId;
    config.staleWriters = config.activeWriters;
}

// Runs with Mutex() released. Returns once no message is being written to a previous sink, so
// that the caller may close the file or stream it passed earlier after the switching call returns.
inline void WaitForPreviousWriters()
{
    std::unique_lock<std::mutex> lock(Mutex());
    auto& config = State();
    while (config.staleWriters != 0)
    {
        Idle().wait(lock);
    }
}

// Messages logged from inside the callback go to the file instead of re-entering the callback.
struct CallbackScope
{
    bool& flag;
    ~CallbackScope() { flag = false; }
};

inline int& SuppressionCount()
{
    thread_local int count = 0;
    return count;
}

// While this scope is live on a thread, messages are written to the file instead of being delivered
// to the user callback. Code that holds references into a handle must not run user code in between,
// because the callback could call back into the library and invalidate them.
class CallbackSuppression
{
   public:
    CallbackSuppression() { ++SuppressionCount(); }

    ~CallbackSuppression() { --SuppressionCount(); }

    CallbackSuppression(const CallbackSuppression&) = delete;
    CallbackSuppression& operator=(const CallbackSuppression&) = delete;
};

inline bool IsCallbackSuppressed() { return SuppressionCount() != 0; }

inline void Log(int level, const char* functionName, const char* message)
{
    thread_local bool inCallback = false;
    aclsolverLoggerCallback_t callback = nullptr;
    FileWrite write;
    {
        std::lock_guard<std::mutex> guard(Mutex());
        const Config& config = State();
        if (!IsEnabled(config, level))
        {
            return;
        }
        if (config.callback != nullptr && !inCallback && !IsCallbackSuppressed())
        {
            // The callback runs after the lock is released so that it may call the logger API.
            callback = config.callback;
        }
        else
        {
            // The file is written after the lock is released; see FileWrite.
            write.Begin(State());
        }
    }
    if (callback == nullptr)
    {
        write.Write(level, functionName, message);
        return;
    }
    inCallback = true;
    CallbackScope scope{inCallback};
    try
    {
        callback(level, NameOf(functionName), TextOf(message));
    }
    catch (...)
    {
        // The callback is user code reached from C entry points; keep the message instead of
        // letting the exception escape.
        FileWrite fallback;
        {
            std::lock_guard<std::mutex> guard(Mutex());
            fallback.Begin(State());
        }
        fallback.Write(level, functionName, message);
    }
}

// Entry points of the control-plane APIs: a call is reported at API Trace level and a rejected call
// at Error level, both carrying the API name as the function name.
inline void Trace(const char* api, const char* detail) { Log(ACLSOLVER_LOG_LEVEL_API_TRACE, api, detail); }

inline void Reject(const char* api, const char* reason) { Log(ACLSOLVER_LOG_LEVEL_ERROR, api, reason); }
}  // namespace AclsolverLogger

#endif  // ACLSOLVER_UTILS_LOGGER_H
