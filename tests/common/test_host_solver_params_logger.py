# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for the aclsolver parameter object, logging API and the error reporting hook."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = ROOT / "include"
UTILS = ROOT / "src" / "utils"
STATUS_INVALID_VALUE = "3"
STATUS_INTERNAL_ERROR = "6"

DRIVER = r"""
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "aclsolver_logger.h"
#include "aclsolver_params.h"
#include "assert.h"
#include "cann_ops_solver.h"

namespace Cholesky {
@@REPORT_ERROR@@
}

// 句柄的清理函数只用到句柄中的暂存块列表，这里提供它的最小定义和两个运行时桩
struct _aclsolver_handle
{
    struct Scratch
    {
        void* ptr;
        std::size_t bytes;
        aclrtStream stream;
    };
    std::vector<Scratch> choleskyScratch;
};
static int aclrtSynchronizeStream(aclrtStream)
{
    return 0;
}
static int aclrtFree(void*)
{
    return 1;
}
static int aclrtSynchronizeDevice()
{
    return 0;
}

@@RELEASE_CHOLESKY@@

struct Entry
{
    int level;
    char name[64];
    char text[128];
};

static Entry g_entries[32];
static int g_count = 0;

static void Capture(int level, const char* name, const char* text)
{
    if (g_count < 32)
    {
        Entry& entry = g_entries[g_count++];
        entry.level = level;
        std::snprintf(entry.name, sizeof(entry.name), "%s", name);
        std::snprintf(entry.text, sizeof(entry.text), "%s", text);
    }
}

static int g_reentrantCalls = 0;

// 日志回调内部再次记录日志：嵌套消息必须写入文件，而不是再次进入回调。
static void Reentrant(int, const char*, const char*)
{
    ++g_reentrantCalls;
    if (g_reentrantCalls == 1)
    {
        AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "nested", "nested-from-callback");
    }
}

static int g_throwingCalls = 0;

// 日志回调抛出异常：异常不得扩散到库外，原消息改为写入文件。
static void Throwing(int, const char*, const char*)
{
    ++g_throwingCalls;
    throw 1;
}

static int g_reenterCalls = 0;
static const char* g_logPath = "";

// 用户在日志回调里再次调用本库接口：任何接口都不得在持有内部锁时记录日志，否则这里会死锁。
static void Reentering(int, const char*, const char*)
{
    ++g_reenterCalls;
    aclsolverParams_t fresh = nullptr;
    aclsolverDnCreateParams(&fresh);
    aclsolverDnSetAdvOptions(fresh, ACLSOLVER_FUNC_POTRF, ACLSOLVER_ALG_0);
    aclsolverDnDestroyParams(fresh);
    aclsolverDnLoggerSetMask(31);
    aclsolverDnLoggerSetFile(stdout);
    aclsolverDnLoggerOpenFile(g_logPath);
}

static int ParamsScenario()
{
    int token = 0;
    aclsolverParams_t params = &token;
    int createOk = aclsolverDnCreateParams(&params);
    int isFresh = (params != &token);
    int createNull = aclsolverDnCreateParams(nullptr);
    aclsolverParams_t device = nullptr;
    devicePointer = &device;
    int createDevice = aclsolverDnCreateParams(&device);
    devicePointer = nullptr;
    int advNull = aclsolverDnSetAdvOptions(nullptr, ACLSOLVER_FUNC_GETRF, ACLSOLVER_ALG_0);
    int advBadFunction = aclsolverDnSetAdvOptions(params, static_cast<aclsolverFunction_t>(99), ACLSOLVER_ALG_0);
    int advBadAlgo = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GETRF, static_cast<aclsolverAlgMode_t>(7));
    int advAlgo1 = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GETRF, ACLSOLVER_ALG_1);
    int advAlgo1Potrf = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_POTRF, ACLSOLVER_ALG_1);
    int advAlgo2Syevd = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_SYEVD, ACLSOLVER_ALG_2);
    int advAlgo2Getrf = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GETRF, ACLSOLVER_ALG_2);
    int advOk = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GEEV, ACLSOLVER_ALG_0);
    // 将来的通用接口通过这个入口读取配置：保存的值能读回，空指针和非法对象得到默认算法
    int readGetrf = AclsolverParams::SelectedAlgorithm(params, ACLSOLVER_FUNC_GETRF);
    int readSyevd = AclsolverParams::SelectedAlgorithm(params, ACLSOLVER_FUNC_SYEVD);
    int readDefault = AclsolverParams::SelectedAlgorithm(nullptr, ACLSOLVER_FUNC_GETRF);
    int readForeign = AclsolverParams::SelectedAlgorithm(&token, ACLSOLVER_FUNC_GETRF);
    int advForeign = aclsolverDnSetAdvOptions(&token, ACLSOLVER_FUNC_GETRF, ACLSOLVER_ALG_0);
    int tokenIntact = (token == 0);
    int destroyNull = aclsolverDnDestroyParams(nullptr);
    int destroyForeign = aclsolverDnDestroyParams(&token);
    int destroyOk = aclsolverDnDestroyParams(params);
    int destroyTwice = aclsolverDnDestroyParams(params);
    int advAfterDestroy = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GETRF, ACLSOLVER_ALG_0);
    std::printf("RESULT params %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n", createOk,
                isFresh, createNull, createDevice, advNull, advBadFunction, advBadAlgo, advAlgo1, advAlgo1Potrf,
                advAlgo2Syevd, advAlgo2Getrf, advOk, readGetrf, readSyevd, readDefault, readForeign, advForeign,
                tokenIntact, destroyNull, destroyForeign, destroyOk, destroyTwice, advAfterDestroy);
    return 0;
}

static int LoggerScenario(const char* logPath, const char* badPath)
{
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "fn", "default-off");
    int levelOk = aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_INFO);
    int levelHigh = aclsolverDnLoggerSetLevel(6);
    int levelLow = aclsolverDnLoggerSetLevel(-1);
    int maskOk = aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR | ACLSOLVER_LOG_MASK_INFO);
    int maskAny = aclsolverDnLoggerSetMask(32);
    int maskRestore = aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR | ACLSOLVER_LOG_MASK_INFO);
    int setCallbackNull = aclsolverDnLoggerSetCallback(nullptr);
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "fn", "error-on");
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_HINTS, "fn", "hints-masked");
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_API_TRACE, "fn", "trace-above-level");
    std::printf("RESULT levelmask %d %d %d %d %d %d %d\n", levelOk, levelHigh, levelLow, maskOk, maskAny,
                maskRestore, setCallbackNull);

    int setFileNull = aclsolverDnLoggerSetFile(nullptr);
    int openNull = aclsolverDnLoggerOpenFile(nullptr);
    int openBad = aclsolverDnLoggerOpenFile(badPath);
    int openOk = aclsolverDnLoggerOpenFile(logPath);
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_INFO, "fn", "info-to-file");
    std::printf("RESULT file %d %d %d %d\n", setFileNull, openNull, openBad, openOk);

    int setCallback = aclsolverDnLoggerSetCallback(Capture);
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "api", "error-to-callback");
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_INFO, "api", "info-to-callback");
    int captureCount = g_count;
    int setReentrant = aclsolverDnLoggerSetCallback(Reentrant);
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "api", "outer");
    int setThrowing = aclsolverDnLoggerSetCallback(Throwing);
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "api", "from-throwing-callback");
    int force = aclsolverDnLoggerForceDisable();
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "api", "after-force");
    std::printf("RESULT callback %d %d %d %d %d %d %d %s %s %d\n", setCallback, setReentrant, setThrowing, force,
                captureCount, g_reentrantCalls, g_throwingCalls, captureCount > 0 ? g_entries[captureCount - 1].name : "",
                captureCount > 0 ? g_entries[captureCount - 1].text : "",
                captureCount > 0 ? g_entries[captureCount - 1].level : -1);
    return 0;
}

// 统计当前进程打开的文件描述符数量，用于确认 ForceDisable 关闭了库持有的日志文件。
static int CountOpenFds()
{
    int count = 0;
    for (int fd = 0; fd < 256; ++fd)
    {
        if (fcntl(fd, F_GETFD) != -1)
        {
            ++count;
        }
    }
    return count;
}

static volatile std::sig_atomic_t g_fifoBlocked = 0;

static void OnAlarm(int) { g_fifoBlocked = 1; }

struct GuardResults
{
    int openEmpty = 0;
    int openLink = 0;
    int linkTargetIntact = 0;
    int fifoNotBlocked = 0;
    int openFifo = 0;
    int openDevNull = 0;
    int rejectNoLeak = 0;
    int openOk = 0;
    int closeOnExec = 0;
    int force = 0;
    int fdClosed = 0;
    int stateCleared = 0;
    int nonBlockingCleared = 0;
    int openAfterForce = 0;
    int createdAfterForce = 0;
    int emptyAfterForce = 0;
    int openExistingAfterForce = 0;
};

static int CheckRejectedPaths(const std::string& base, int fdsStart, GuardResults& result)
{
    // 空字符串路径：拒绝，不触碰文件系统
    result.openEmpty = aclsolverDnLoggerOpenFile("");
    // 符号链接：拒绝，链接目标不被截断
    const std::string target = base + ".target";
    const std::string link = base + ".link";
    FILE* file = std::fopen(target.c_str(), "w");
    if (file == nullptr)
    {
        return 2;
    }
    std::fputs("keep-me", file);
    std::fclose(file);
    if (symlink(target.c_str(), link.c_str()) != 0)
    {
        return 2;
    }
    result.openLink = aclsolverDnLoggerOpenFile(link.c_str());
    char content[32] = {0};
    file = std::fopen(target.c_str(), "r");
    if (file == nullptr)
    {
        return 2;
    }
    std::size_t length = std::fread(content, 1, sizeof(content) - 1, file);
    std::fclose(file);
    result.linkTargetIntact = (std::strcmp(content, "keep-me") == 0 && length == 7) ? 1 : 0;
    // FIFO：拒绝且不阻塞
    const std::string fifo = base + ".fifo";
    unlink(fifo.c_str());
    if (mkfifo(fifo.c_str(), 0600) != 0)
    {
        return 2;
    }
    struct sigaction action;
    std::memset(&action, 0, sizeof(action));
    action.sa_handler = OnAlarm;
    if (sigaction(SIGALRM, &action, nullptr) != 0 || alarm(2) != 0)
    {
        return 2;
    }
    result.openFifo = aclsolverDnLoggerOpenFile(fifo.c_str());
    alarm(0);
    result.fifoNotBlocked = g_fifoBlocked ? 0 : 1;
    // 字符设备可以打开但不是普通文件，由 fstat 拒绝
    result.openDevNull = aclsolverDnLoggerOpenFile("/dev/null");
    result.rejectNoLeak = (CountOpenFds() == fdsStart) ? 1 : 0;
    return 0;
}

static int CheckOwnedFile(const char* logPath, const std::string& base, int fdsStart, GuardResults& result)
{
    const std::string existing = base + ".existing";
    FILE* keep = std::fopen(existing.c_str(), "w");
    if (keep == nullptr)
    {
        return 2;
    }
    std::fputs("keep-me", keep);
    std::fclose(keep);
    aclsolverDnLoggerSetCallback(Capture);
    result.openOk = aclsolverDnLoggerOpenFile(logPath);
    if (AclsolverLogger::State().ownedFile != nullptr)
    {
        int flags = fcntl(fileno(AclsolverLogger::State().ownedFile), F_GETFD);
        result.closeOnExec = ((flags != -1) && ((flags & FD_CLOEXEC) != 0)) ? 1 : 0;
        int statusFlags = fcntl(fileno(AclsolverLogger::State().ownedFile), F_GETFL);
        result.nonBlockingCleared = ((statusFlags != -1) && ((statusFlags & O_NONBLOCK) == 0)) ? 1 : 0;
    }
    int fdsAfterOpen = CountOpenFds();
    result.force = aclsolverDnLoggerForceDisable();
    int fdsAfterForce = CountOpenFds();
    result.fdClosed = (fdsAfterOpen == fdsStart + 1 && fdsAfterForce == fdsStart) ? 1 : 0;
    result.stateCleared = (AclsolverLogger::State().ownedFile == nullptr &&
                           AclsolverLogger::State().sink == nullptr &&
                           AclsolverLogger::State().callback == nullptr)
                              ? 1
                              : 0;
    // 强制禁用后再调用 OpenFile：非空路径返回成功，不创建新文件也不清空已有文件，空路径仍被拒绝
    const std::string afterForce = base + ".after";
    unlink(afterForce.c_str());
    result.openAfterForce = aclsolverDnLoggerOpenFile(afterForce.c_str());
    struct stat status;
    result.createdAfterForce = (stat(afterForce.c_str(), &status) == 0) ? 1 : 0;
    result.emptyAfterForce = aclsolverDnLoggerOpenFile("");
    result.openExistingAfterForce = aclsolverDnLoggerOpenFile(existing.c_str());
    return 0;
}

static int GuardScenario(const char* logPath)
{
    const std::string base(logPath);
    int fdsStart = CountOpenFds();
    GuardResults result;
    if (CheckRejectedPaths(base, fdsStart, result) != 0 || CheckOwnedFile(logPath, base, fdsStart, result) != 0)
    {
        return 2;
    }
    std::printf("RESULT guard %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n", result.openEmpty,
                result.openLink, result.linkTargetIntact, result.fifoNotBlocked, result.openFifo, result.openDevNull,
                result.rejectNoLeak, result.openOk, result.closeOnExec, result.nonBlockingCleared, result.force,
                result.fdClosed, result.stateCleared, result.openAfterForce, result.createdAfterForce,
                result.emptyAfterForce, result.openExistingAfterForce);
    return 0;
}

static int SinkScenario(const char* logPath)
{
    const std::string path = std::string(logPath) + ".caller";
    FILE* file = std::fopen(path.c_str(), "w");
    if (file == nullptr)
    {
        return 2;
    }
    aclsolverDnLoggerSetCallback(Capture);
    int fdsBefore = CountOpenFds();
    int setFile = aclsolverDnLoggerSetFile(file);
    int force = aclsolverDnLoggerForceDisable();
    int fdsAfter = CountOpenFds();
    int callerStillOpen = (fdsAfter == fdsBefore) ? 1 : 0;
    int stateCleared = (AclsolverLogger::State().sink == nullptr &&
                        AclsolverLogger::State().callback == nullptr)
                           ? 1
                           : 0;
    int closeOk = (std::fclose(file) == 0) ? 1 : 0;
    std::printf("RESULT sink %d %d %d %d %d\n", setFile, force, callerStillOpen, stateCleared, closeOk);
    return 0;
}

static int HookScenario()
{
    int status = Cholesky::ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "hook-off");
    int offCalls = g_count;
    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR);
    aclsolverDnLoggerSetCallback(Capture);
    Cholesky::ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "hook-on");
    Cholesky::ReportError(ACLSOLVER_STATUS_SUCCESS, "not-an-error");
    std::printf("RESULT hook %d %d %d %s %s %d\n", status, offCalls, g_count, g_entries[0].name, g_entries[0].text,
                g_entries[0].level);
    return 0;
}

static int TraceScenario()
{
    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_API_TRACE);
    aclsolverDnLoggerSetMask(31);
    aclsolverDnLoggerSetCallback(Capture);
    aclsolverParams_t params = nullptr;
    aclsolverDnCreateParams(&params);
    aclsolverDnSetAdvOptions(params, static_cast<aclsolverFunction_t>(99), ACLSOLVER_ALG_0);
    aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GEEV, ACLSOLVER_ALG_0);
    aclsolverDnDestroyParams(params);
    aclsolverDnDestroyParams(params);
    aclsolverDnLoggerSetMask(31);
    aclsolverDnLoggerForceDisable();
    aclsolverDnLoggerSetLevel(1);
    std::printf("RESULT trace %d\n", g_count);
    for (int i = 0; i < g_count; ++i)
    {
        std::printf("ENTRY %d %s\n", g_entries[i].level, g_entries[i].name);
    }
    return 0;
}

static int ReenterScenario(const char* logPath)
{
    g_logPath = logPath;
    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_API_TRACE);
    aclsolverDnLoggerSetMask(31);
    aclsolverDnLoggerSetCallback(Reentering);
    aclsolverParams_t params = nullptr;
    aclsolverDnCreateParams(&params);
    aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GETRF, ACLSOLVER_ALG_0);
    aclsolverDnDestroyParams(params);
    aclsolverDnLoggerSetCallback(nullptr);
    std::printf("RESULT reenter %d\n", g_reenterCalls);
    return 0;
}

static int SuppressScenario(const char* logPath)
{
    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR);
    aclsolverDnLoggerSetCallback(Capture);
    aclsolverDnLoggerOpenFile(logPath);
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "api", "before-scope");
    {
        AclsolverLogger::CallbackSuppression suppress;
        AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "api", "inside-scope");
    }
    AclsolverLogger::Log(ACLSOLVER_LOG_LEVEL_ERROR, "api", "after-scope");
    std::printf("RESULT suppress %d\n", g_count);
    return 0;
}

// 真实的句柄清理函数在循环中报错时不得触发用户回调：回调若对同一句柄重入，会使循环持有的引用失效
static int CleanupScenario(const char* logPath)
{
    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR);
    aclsolverDnLoggerSetCallback(Capture);
    aclsolverDnLoggerOpenFile(logPath);
    int token = 0;
    _aclsolver_handle handle{};
    handle.choleskyScratch = {{&token, 16, nullptr}, {&token, 32, nullptr}};
    int status = ReleaseCholeskyWorkspaces(handle);
    std::printf("RESULT cleanup %d %d %d\n", status, g_count, static_cast<int>(handle.choleskyScratch.size()));
    return 0;
}

// 调用方持有标准输出的流锁时调用本库：写日志的线程会等待这把流锁，库不得在这期间一直占着日志互斥锁。
static int StreamLockScenario()
{
    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_API_TRACE);
    aclsolverDnLoggerSetMask(31);
    std::atomic<bool> started{false};
    int written = 0;
    std::thread writer([&] {
        started = true;
        written = aclsolverDnLoggerSetMask(31);  // 产生一条写往标准输出的日志
    });
    while (!started)
    {
    }
    flockfile(stdout);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // 让写日志的线程先去等待流锁
    int status = aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_API_TRACE);
    funlockfile(stdout);
    writer.join();
    std::printf("RESULT streamlock %d %d\n", status, written);
    return 0;
}

// 调用方持有标准输出的流锁时调用 ForceDisable：没有库自管文件需要关闭，不得等待写往标准输出的线程。
static int ForceStreamLockScenario()
{
    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_API_TRACE);
    aclsolverDnLoggerSetMask(31);
    std::atomic<bool> started{false};
    int written = 0;
    std::thread writer([&] {
        started = true;
        written = aclsolverDnLoggerSetMask(31);
    });
    while (!started)
    {
    }
    flockfile(stdout);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    int force = aclsolverDnLoggerForceDisable();
    funlockfile(stdout);
    writer.join();
    std::printf("RESULT streamlockforce %d %d\n", force, written);
    return 0;
}

static int ParseScenario()
{
    const char* values[] = {"3", "16", "0", " 3", "\t5", "+3", "-0", "32", "", "5 ", "999999999999999999999999"};
    std::printf("RESULT parse");
    for (const char* value : values)
    {
        std::printf(" %d", AclsolverLogger::ParseInteger(value));
    }
    std::printf("\n");
    return 0;
}

static int EnvScenario()
{
    // 日志设置完全来自环境变量：这里只触发一条 API 跟踪消息和一条掩码之外的错误消息。
    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_API_TRACE);
    Cholesky::ReportError(ACLSOLVER_STATUS_INVALID_VALUE, "env-error-outside-mask");
    return 0;
}

static int EnvForceScenario()
{
    int fdsBefore = CountOpenFds();
    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_API_TRACE);
    int fdsOpened = CountOpenFds();
    aclsolverDnLoggerForceDisable();
    int fdsAfter = CountOpenFds();
    std::printf("RESULT envfd %d %d\n", fdsOpened == fdsBefore + 1 ? 1 : 0, fdsAfter == fdsBefore ? 1 : 0);
    return 0;
}

static int RunBasicScenario(const char* scenario, const char* logPath, const char* badPath)
{
    if (std::strcmp(scenario, "logger") == 0)
    {
        return LoggerScenario(logPath, badPath);
    }
    if (std::strcmp(scenario, "guard") == 0)
    {
        return GuardScenario(logPath);
    }
    if (std::strcmp(scenario, "sink") == 0)
    {
        return SinkScenario(logPath);
    }
    if (std::strcmp(scenario, "hook") == 0)
    {
        return HookScenario();
    }
    if (std::strcmp(scenario, "trace") == 0)
    {
        return TraceScenario();
    }
    if (std::strcmp(scenario, "reenter") == 0)
    {
        return ReenterScenario(logPath);
    }
    if (std::strcmp(scenario, "suppress") == 0)
    {
        return SuppressScenario(logPath);
    }
    return -1;
}

static int RunLifecycleScenario(const char* scenario, const char* logPath)
{
    if (std::strcmp(scenario, "params") == 0)
    {
        return ParamsScenario();
    }
    if (std::strcmp(scenario, "cleanup") == 0)
    {
        return CleanupScenario(logPath);
    }
    if (std::strcmp(scenario, "streamlock") == 0)
    {
        return StreamLockScenario();
    }
    if (std::strcmp(scenario, "streamlockforce") == 0)
    {
        return ForceStreamLockScenario();
    }
    if (std::strcmp(scenario, "parse") == 0)
    {
        return ParseScenario();
    }
    if (std::strcmp(scenario, "env") == 0)
    {
        return EnvScenario();
    }
    if (std::strcmp(scenario, "envforce") == 0)
    {
        return EnvForceScenario();
    }
    return -1;
}

int main(int argc, char** argv)
{
    const char* scenario = argc > 1 ? argv[1] : "";
    const char* logPath = argc > 2 ? argv[2] : "aclsolver_host_test.log";
    const char* badPath = argc > 3 ? argv[3] : "/nonexistent-dir/aclsolver.log";
    int status = RunBasicScenario(scenario, logPath, badPath);
    if (status < 0)
    {
        status = RunLifecycleScenario(scenario, logPath);
    }
    return status >= 0 ? status : 2;
}
"""


def report_error_source():
    """Return the production Cholesky::ReportError text taken verbatim from the scratch source."""
    text = (UTILS / "aclsolver_scratch.cpp").read_text(encoding="utf-8")
    marker = (
        "aclsolverStatus_t ReportError(aclsolverStatus_t status, const char* message)"
    )
    start = text.index(marker)
    end = text.index("\n}\n", start) + len("\n}\n")
    return text[start:end]


def release_cholesky_source():
    """Return the production ReleaseCholeskyWorkspaces text taken verbatim from the auxiliary source."""
    text = (UTILS / "aclsolver_auxiliary.cpp").read_text(encoding="utf-8")
    marker = "inline aclsolverStatus_t ReleaseCholeskyWorkspaces("
    start = text.index(marker)
    end = text.index("\n}\n", start) + len("\n}\n")
    return text[start:end]


def acl_stub():
    """Return a minimal acl/acl.h built on the shared Device-pointer stub of the host tests."""
    shared = (ROOT / "tests" / "common" / "acl_device_pointer_stub.h").read_text(
        encoding="utf-8"
    )
    start = shared.index("struct aclMemLocation")
    body = shared[start:]
    return (
        "#pragma once\n#include <cstddef>\ntypedef int aclError;\ntypedef void* aclrtStream;\n"
        + ("#define ACL_SUCCESS 0\n")
        + body
    )


@pytest.fixture(scope="module")
def run_scenario(tmp_path_factory):
    """Build the driver once with the production sources; return a runner: one fresh process per call."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to build the parameter and logger sources")
    build = tmp_path_factory.mktemp("params_logger")
    (build / "acl").mkdir()
    (build / "acl" / "acl.h").write_text(acl_stub(), encoding="utf-8")
    driver = build / "driver.cpp"
    driver.write_text(
        DRIVER.replace("@@REPORT_ERROR@@", report_error_source()).replace(
            "@@RELEASE_CHOLESKY@@", release_cholesky_source()
        ),
        encoding="utf-8",
    )
    binary = build / "params_logger"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror=format",
            "-pthread",
            "-I" + str(build),
            "-I" + str(INCLUDE),
            "-I" + str(UTILS),
            str(driver),
            str(UTILS / "aclsolver_params.cpp"),
            str(UTILS / "aclsolver_logger.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )

    def run(workdir, scenario, env=None, timeout=60):
        log_file = workdir / "aclsolver.log"
        bad_path = workdir / "missing" / "aclsolver.log"
        if env is None:
            # 其余用例不得受开发机上的日志环境变量影响
            env = {
                name: value
                for name, value in os.environ.items()
                if not name.startswith("ACLSOLVERDN_LOG_")
            }
        completed = subprocess.run(
            [str(binary), scenario, str(log_file), str(bad_path)],
            capture_output=True,
            text=True,
            check=True,
            env=env,
            # 死锁表现为超时失败，而不是让整个测试会话挂起
            timeout=timeout,
        )
        return completed.stdout, log_file

    return run


def result_lines(stdout):
    """Return the RESULT lines of the driver output keyed by their tag."""
    rows = {}
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "RESULT":
            rows[parts[1]] = parts[2:]
    return rows


def test_params_lifecycle_registry_and_adv_options(tmp_path, run_scenario):
    """参数对象：输出被直接覆盖；空指针、Device 指针和越界取值被拒绝；未创建或已销毁的指针不被访问。"""
    stdout, _ = run_scenario(tmp_path, "params")
    # 状态码：INVALID_VALUE=3，SUCCESS=0
    # <Create(覆盖已赋值的输出)> <得到的是新对象> <Create(空指针)> <Create(输出指向 Device)>
    # <SetAdvOptions(空 params)> <SetAdvOptions(function 越界)> <SetAdvOptions(algo 越界)>
    # <SetAdvOptions(GETRF, ALG_1)：接受的组合> <SetAdvOptions(POTRF, ALG_1)：不接受的组合>
    # <SetAdvOptions(SYEVD, ALG_2)：接受的组合> <SetAdvOptions(GETRF, ALG_2)：不接受的组合>
    # <SetAdvOptions(GEEV, ALG_0)> <读回 GETRF 的算法> <读回 SYEVD 的算法>
    # <读回空指针的算法，为默认值> <读回未创建对象的算法，为默认值>
    # <SetAdvOptions(未创建的指针)> <该指针指向的内容未被改写>
    # <Destroy(空指针)> <Destroy(未创建的指针)> <Destroy(正常)> <Destroy(重复销毁)> <SetAdvOptions(已销毁的对象)>
    assert result_lines(stdout)["params"] == [
        "0",
        "1",
        STATUS_INVALID_VALUE,
        STATUS_INVALID_VALUE,
        STATUS_INVALID_VALUE,
        STATUS_INVALID_VALUE,
        STATUS_INVALID_VALUE,
        "0",
        STATUS_INVALID_VALUE,
        "0",
        STATUS_INVALID_VALUE,
        "0",
        "1",
        "2",
        "0",
        "0",
        STATUS_INVALID_VALUE,
        "1",
        STATUS_INVALID_VALUE,
        STATUS_INVALID_VALUE,
        "0",
        STATUS_INVALID_VALUE,
        STATUS_INVALID_VALUE,
    ], stdout


def test_logger_level_mask_file_callback_and_force_disable(tmp_path, run_scenario):
    """默认不输出；级别范围外的取值被拒绝而掩码不限范围；文件、回调和 ForceDisable 的行为。"""
    stdout, log_file = run_scenario(tmp_path, "logger")
    # <SetLevel(正常)> <SetLevel(6)> <SetLevel(-1)> <SetMask(正常)> <SetMask(32，不限范围)>
    # <SetMask(恢复有效掩码)> <SetCallback(空指针)>
    assert result_lines(stdout)["levelmask"] == ["0", "3", "3", "0", "0", "0", "0"], (
        stdout
    )
    # 文件打开前输出到标准输出：一条直接记录的消息和三条被拒绝调用的错误消息（带接口名）
    logged = sorted(
        line for line in stdout.splitlines() if line.startswith("[ACLSOLVER]")
    )
    assert logged == [
        "[ACLSOLVER][Error][aclsolverDnLoggerOpenFile] logFile cannot be opened",
        "[ACLSOLVER][Error][aclsolverDnLoggerOpenFile] logFile is null",
        "[ACLSOLVER][Error][aclsolverDnLoggerSetFile] file is null",
        "[ACLSOLVER][Error][fn] error-on",
    ], stdout
    # <SetFile(空指针)> <OpenFile(空指针)> <OpenFile(无法打开)> <OpenFile(正常)>
    assert result_lines(stdout)["file"] == ["3", "3", "6", "0"], stdout
    # 文件接收三条消息：直接写入的一条、回调内嵌套写入的一条、回调抛出异常后改写入文件的一条
    assert (
        log_file.read_text(encoding="utf-8")
        == "[ACLSOLVER][Info][fn] info-to-file\n[ACLSOLVER][Error][nested] nested-from-callback\n"
        "[ACLSOLVER][Error][api] from-throwing-callback\n"
    )
    # <SetCallback(Capture)> <SetCallback(会重入的回调)> <SetCallback(会抛异常的回调)> <ForceDisable>
    # <Capture 收到的条数> <重入回调被调用的次数> <抛异常回调被调用的次数>
    # <Capture 最后一条的函数名> <消息> <级别>
    assert result_lines(stdout)["callback"] == [
        "0",
        "0",
        "0",
        "0",
        "2",
        "1",
        "1",
        "api",
        "info-to-callback",
        "4",
    ], stdout
    text = log_file.read_text(encoding="utf-8")
    assert (
        "after-force" not in text
        and "outer" not in text
        and "error-to-callback" not in text
    )


def test_error_reporting_reaches_the_logger(tmp_path, run_scenario):
    """错误上报函数在日志关闭时不产生日志；开启后把错误消息原样送达回调，成功状态不记录。"""
    stdout, _ = run_scenario(tmp_path, "hook")
    # <返回的状态码不变> <日志关闭时回调收到的条数> <开启后回调收到的条数> <函数名> <消息> <级别>
    assert result_lines(stdout)["hook"] == [
        "3",
        "0",
        "1",
        "aclsolver",
        "hook-on",
        "1",
    ], stdout


def test_logging_never_runs_user_code_under_an_internal_lock(tmp_path, run_scenario):
    """用户在回调里再次调用参数对象和日志接口时不得死锁；嵌套调用产生的日志写入文件。"""
    stdout, log_file = run_scenario(tmp_path, "reenter")
    # 设置回调的调用自身会产生一条跟踪日志，因此回调共被触发四次：设置回调一次，三次顶层调用各一次；
    # 回调内部的调用不再次进入回调；它们产生的日志在回调期间直接写入当时的输出目标
    nested = [line for line in stdout.splitlines() if line.startswith("[ACLSOLVER]")]
    assert "[ACLSOLVER][ApiTrace][aclsolverDnDestroyParams] destroyed" in nested, stdout
    assert "[ACLSOLVER][ApiTrace][aclsolverDnCreateParams] created" in nested, stdout
    # 回调每次都重新打开并清空日志文件，文件里只保留最后一次调用写入的那一行
    assert (
        log_file.read_text(encoding="utf-8")
        == "[ACLSOLVER][ApiTrace][aclsolverDnLoggerOpenFile] opened\n"
    )


def test_callback_suppression_scope_redirects_messages_to_the_file(
    tmp_path, run_scenario
):
    """抑制作用域内的日志写入文件而不调用回调；作用域结束后恢复调用回调。"""
    stdout, log_file = run_scenario(tmp_path, "suppress")
    # 作用域前后各一条消息送达回调
    assert result_lines(stdout)["suppress"] == ["2"], stdout
    assert (
        log_file.read_text(encoding="utf-8") == "[ACLSOLVER][Error][api] inside-scope\n"
    )


def test_cleanup_error_never_reaches_the_user_callback(tmp_path, run_scenario):
    """句柄清理函数在循环中报错时不触发用户回调，错误消息只写入文件，暂存块保持不变。"""
    stdout, log_file = run_scenario(tmp_path, "cleanup")
    # <返回 INTERNAL_ERROR=6> <回调收到的条数> <两块暂存块都因释放失败而被保留>
    assert result_lines(stdout)["cleanup"] == ["6", "0", "2"], stdout
    assert log_file.read_text(encoding="utf-8") == (
        "[ACLSOLVER][Error][aclsolver] cannot release Cholesky scratch\n"
        "[ACLSOLVER][Error][aclsolver] cannot release Cholesky scratch\n"
    )


def test_api_trace_and_error_log_carry_api_names(tmp_path, run_scenario):
    """API 跟踪级别记录每次成功的调用；被拒绝的调用以错误级别记录；条目都带有接口名。"""
    stdout, _ = run_scenario(tmp_path, "trace")
    assert result_lines(stdout)["trace"] == ["7"], stdout
    entries = [
        line.split()[1:] for line in stdout.splitlines() if line.startswith("ENTRY ")
    ]
    assert entries == [
        ["5", "aclsolverDnCreateParams"],
        ["1", "aclsolverDnSetAdvOptions"],
        ["5", "aclsolverDnSetAdvOptions"],
        ["5", "aclsolverDnDestroyParams"],
        ["1", "aclsolverDnDestroyParams"],
        ["5", "aclsolverDnLoggerSetMask"],
        ["5", "aclsolverDnLoggerForceDisable"],
    ], stdout


def test_caller_holding_the_stdout_lock_does_not_deadlock(tmp_path, run_scenario):
    """调用方持有标准输出的流锁时调用本库：不得与正在写日志的线程互相等待而卡死。"""
    stdout, _ = run_scenario(tmp_path, "streamlock")
    # 两次调用都成功返回：发生死锁时驱动程序不会结束，由 run_scenario 的超时报告失败
    assert result_lines(stdout)["streamlock"] == ["0", "0"]


def test_force_disable_while_holding_stdout_lock_does_not_deadlock(
    tmp_path, run_scenario
):
    """没有库自管文件时 ForceDisable 不等待写往标准输出的线程，调用方持流锁也不会死锁。"""
    stdout, _ = run_scenario(tmp_path, "streamlockforce")
    # <ForceDisable 返回成功> <另一线程的 SetMask 返回成功>
    assert result_lines(stdout)["streamlockforce"] == ["0", "0"], stdout


def test_environment_enables_logging_before_any_api_call(tmp_path, run_scenario):
    """环境变量设置级别、掩码和带进程号的文件名；掩码之外的消息不输出。"""
    env = dict(os.environ)
    env.update(
        {
            "ACLSOLVERDN_LOG_LEVEL": "5",
            "ACLSOLVERDN_LOG_MASK": str(16),
            "ACLSOLVERDN_LOG_FILE": str(tmp_path / "env_%i.log"),
        }
    )
    stdout, _ = run_scenario(tmp_path, "env", env=env)
    files = sorted(tmp_path.glob("env_*.log"))
    assert len(files) == 1 and files[0].name != "env_%i.log", files
    assert (
        files[0].read_text(encoding="utf-8")
        == "[ACLSOLVER][ApiTrace][aclsolverDnLoggerSetMask] mask=16\n"
    )
    assert "[ACLSOLVER]" not in stdout and "env-error-outside-mask" not in files[
        0
    ].read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "level, mask",
    [("abc", "31"), ("9", "31"), ("-1", "31"), ("5", "abc"), ("5", "32"), ("", "31")],
)
def test_environment_invalid_values_are_ignored(tmp_path, run_scenario, level, mask):
    """级别或掩码取值非法时日志保持关闭，环境指定的文件也不会被创建。"""
    env = dict(os.environ)
    env.update(
        {
            "ACLSOLVERDN_LOG_LEVEL": level,
            "ACLSOLVERDN_LOG_MASK": mask,
            "ACLSOLVERDN_LOG_FILE": str(tmp_path / "env.log"),
        }
    )
    stdout, _ = run_scenario(tmp_path, "env", env=env)
    assert "[ACLSOLVER]" not in stdout and not list(tmp_path.glob("env.log"))


def test_environment_log_file_fifo_does_not_block(tmp_path, run_scenario):
    """环境变量指定的日志路径是无读端 FIFO 时不阻塞，日志回落到标准输出。"""
    fifo = tmp_path / "env.fifo"
    os.mkfifo(fifo)
    env = dict(os.environ)
    env.update(
        {
            "ACLSOLVERDN_LOG_LEVEL": "5",
            "ACLSOLVERDN_LOG_MASK": str(16),
            "ACLSOLVERDN_LOG_FILE": str(fifo),
        }
    )
    stdout, _ = run_scenario(tmp_path, "env", env=env, timeout=10)
    assert "[ACLSOLVER][ApiTrace][aclsolverDnLoggerSetMask] mask=16" in stdout


def test_environment_log_file_fifo_with_reader_is_rejected(tmp_path, run_scenario):
    """环境变量指定的日志路径是带读端的 FIFO 时由 fstat 拒绝，不写入 FIFO。"""
    fifo = tmp_path / "env.fifo"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK, 0o600)
    try:
        env = dict(os.environ)
        env.update(
            {
                "ACLSOLVERDN_LOG_LEVEL": "5",
                "ACLSOLVERDN_LOG_MASK": str(16),
                "ACLSOLVERDN_LOG_FILE": str(fifo),
            }
        )
        stdout, _ = run_scenario(tmp_path, "env", env=env, timeout=10)
    finally:
        os.close(reader)
    assert "[ACLSOLVER][ApiTrace][aclsolverDnLoggerSetMask] mask=16" in stdout


def test_environment_integer_parser_accepts_only_plain_digits(tmp_path, run_scenario):
    """环境变量级别和掩码只接受纯十进制数字，拒绝前导空白、正负号和尾随字符。"""
    stdout, _ = run_scenario(tmp_path, "parse")
    assert result_lines(stdout)["parse"] == [
        "3",
        "16",
        "0",
        "-1",
        "-1",
        "-1",
        "-1",
        "-1",
        "-1",
        "-1",
        "-1",
    ], stdout


def test_environment_log_file_is_not_followed_through_a_symlink(tmp_path, run_scenario):
    """环境变量指定的日志路径是符号链接时拒绝写入：链接目标不被创建，日志回落到标准输出。"""
    target = tmp_path / "target.log"
    (tmp_path / "link.log").symlink_to(target)
    env = dict(os.environ)
    env.update(
        {
            "ACLSOLVERDN_LOG_LEVEL": "5",
            "ACLSOLVERDN_LOG_MASK": str(16),
            "ACLSOLVERDN_LOG_FILE": str(tmp_path / "link.log"),
        }
    )
    stdout, _ = run_scenario(tmp_path, "env", env=env)
    assert not target.exists()
    assert "[ACLSOLVER][ApiTrace][aclsolverDnLoggerSetMask] mask=16" in stdout


def test_environment_log_file_is_appended_to_and_private(tmp_path, run_scenario):
    """环境变量指定的日志文件已存在时追加写入，不截断原内容；新建时仅当前用户可读写。"""
    existing = tmp_path / "existing.log"
    existing.write_text("keep\n", encoding="utf-8")
    env = dict(os.environ)
    env.update(
        {
            "ACLSOLVERDN_LOG_LEVEL": "5",
            "ACLSOLVERDN_LOG_MASK": str(16),
            "ACLSOLVERDN_LOG_FILE": str(existing),
        }
    )
    run_scenario(tmp_path, "env", env=env)
    assert existing.read_text(encoding="utf-8") == (
        "keep\n[ACLSOLVER][ApiTrace][aclsolverDnLoggerSetMask] mask=16\n"
    )
    fresh = tmp_path / "fresh.log"
    env["ACLSOLVERDN_LOG_FILE"] = str(fresh)
    run_scenario(tmp_path, "env", env=env)
    assert fresh.stat().st_mode & 0o077 == 0


def test_logger_file_guards_and_force_disable_cleanup(tmp_path, run_scenario):
    """空串、符号链接、FIFO、设备文件被拒绝；ForceDisable 关闭库文件并清空状态，之后 OpenFile 不创建文件。"""
    stdout, _ = run_scenario(tmp_path, "guard")
    # 状态码：INVALID_VALUE=3，INTERNAL_ERROR=6，SUCCESS=0
    # <OpenFile(空串)> <OpenFile(符号链接)> <链接目标未被截断> <OpenFile(FIFO) 未阻塞>
    # <OpenFile(FIFO) 被拒绝> <OpenFile(/dev/null) 被拒绝> <被拒绝路径无 fd 泄漏> <OpenFile(正常)>
    # <新建文件带 FD_CLOEXEC> <新建文件清除了 O_NONBLOCK> <ForceDisable> <ForceDisable 关闭文件描述符>
    # <回调、sink 和 ownedFile 被清空> <禁用后 OpenFile(不存在路径)> <禁用后未创建文件>
    # <禁用后 OpenFile(空串)> <禁用后 OpenFile(已有文件)>
    assert result_lines(stdout)["guard"] == [
        STATUS_INVALID_VALUE,
        STATUS_INTERNAL_ERROR,
        "1",
        "1",
        STATUS_INTERNAL_ERROR,
        STATUS_INTERNAL_ERROR,
        "1",
        "0",
        "1",
        "1",
        "0",
        "1",
        "1",
        "0",
        "0",
        STATUS_INVALID_VALUE,
        "0",
    ], stdout
    assert (tmp_path / "aclsolver.log").exists()
    assert not (tmp_path / "aclsolver.log.after").exists()
    assert (tmp_path / "aclsolver.log.existing").read_text(
        encoding="utf-8"
    ) == "keep-me"


def test_force_disable_leaves_caller_owned_file_open(tmp_path, run_scenario):
    """ForceDisable 清空 sink 但不关闭调用方通过 SetFile 传入的文件。"""
    stdout, _ = run_scenario(tmp_path, "sink")
    # <SetFile> <ForceDisable> <调用方文件仍打开> <sink 和回调被清空> <调用方随后可正常关闭>
    assert result_lines(stdout)["sink"] == ["0", "0", "1", "1", "1"], stdout
    assert (tmp_path / "aclsolver.log.caller").exists()


def test_force_disable_closes_environment_log_file(tmp_path, run_scenario):
    """环境变量打开的日志文件在 ForceDisable 后关闭。"""
    env = dict(os.environ)
    env.update(
        {
            "ACLSOLVERDN_LOG_LEVEL": "5",
            "ACLSOLVERDN_LOG_MASK": str(16),
            "ACLSOLVERDN_LOG_FILE": str(tmp_path / "env_%i.log"),
        }
    )
    stdout, _ = run_scenario(tmp_path, "envforce", env=env)
    assert result_lines(stdout)["envfd"] == ["1", "1"], stdout
    files = sorted(tmp_path.glob("env_*.log"))
    assert len(files) == 1
