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
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>

namespace BunchKaufman
{
// Dispatch by the actual number of resident columns. Comparing by division
// avoids overflowing n*n*count. Real updates cost less than complex updates.
constexpr unsigned int MAX_HOST_WORKERS = 4;
constexpr int64_t HOST_BATCH = 32;
inline unsigned int HostWorkers(int64_t n, int64_t count, unsigned int cores, bool complexData)
{
    constexpr int64_t complexWork = 1 << 17;
    constexpr int64_t realWork = 1 << 18;
    const int64_t minWork = complexData ? complexWork : realWork;
    if (n < 128 || count < 8 || cores < 2 || count <= (minWork - 1) / n / n)
    {
        return 1;
    }
    const unsigned int limit = count <= (2 * minWork - 1) / n / n ? 2 : MAX_HOST_WORKERS;
    return std::min(cores, limit);
}

// Per-call workers never access the device. The caller waits for all active
// lanes before copying results or reusing the same Host buffer for the next batch.
template <class Rhs>
class HostTeam
{
   public:
    HostTeam(const Rhs& rhs, int64_t stride) : rhs_(rhs), stride_(stride) {}
    HostTeam(const HostTeam&) = delete;
    HostTeam& operator=(const HostTeam&) = delete;

    ~HostTeam()
    {
        if (started_ == 0)
        {
            return;
        }
        {
            std::lock_guard<std::mutex> guard(mutex_);
            stop_ = true;
        }
        ready_.notify_all();
        for (unsigned int i = 0; i < started_; ++i)
        {
            threads_[i].join();
        }
    }

    void Run(int64_t count, unsigned int workers)
    {
        if (workers <= 1)
        {
            SolveLane(0, count, 1);
            return;
        }
        Start(std::min(workers, MAX_HOST_WORKERS));
        const unsigned int lanes = std::min(workers, started_ + 1);
        {
            std::lock_guard<std::mutex> guard(mutex_);
            columns_ = count;
            lanes_ = lanes;
            pending_ = lanes - 1;
            ++generation_;
        }
        ready_.notify_all();
        SolveLane(0, count, lanes);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
    }

   private:
    void Start(unsigned int workers)
    {
        try
        {
            while (!limited_ && started_ + 1 < workers)
            {
                threads_[started_] = std::thread(&HostTeam::Worker, this, started_ + 1);
                ++started_;
            }
        }
        catch (const std::exception&)
        {
            // Redistribute every column over the caller and successfully started lanes.
            limited_ = true;
        }
    }

    void SolveLane(unsigned int lane, int64_t count, unsigned int lanes) const
    {
        auto column = rhs_;
        for (int64_t j = lane; j < count; j += lanes)
        {
            column.b = rhs_.b + j * stride_;
            column.SolveValidated();
        }
    }

    void Worker(unsigned int lane)
    {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_)
        {
            ready_.wait(lock, [this, seen] { return stop_ || generation_ != seen; });
            if (stop_)
            {
                return;
            }
            seen = generation_;
            if (lane < lanes_)
            {
                const int64_t count = columns_;
                const unsigned int lanes = lanes_;
                lock.unlock();
                SolveLane(lane, count, lanes);
                lock.lock();
                if (--pending_ == 0)
                {
                    done_.notify_one();
                }
            }
        }
    }

    Rhs rhs_;
    int64_t stride_;
    std::thread threads_[MAX_HOST_WORKERS - 1];
    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable done_;
    unsigned int started_ = 0;
    bool limited_ = false;
    bool stop_ = false;
    uint64_t generation_ = 0;
    int64_t columns_ = 0;
    unsigned int lanes_ = 1;
    unsigned int pending_ = 0;
};
}  // namespace BunchKaufman
