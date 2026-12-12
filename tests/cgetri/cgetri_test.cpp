/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <stdexcept>
#include <string>

#include "../utils/complex_solver_test.h"

// 查询/执行路径守卫用例（issue #810/#811，检视 #665）：_bufferSize 只做形状推导不
// 消费流，未绑定流的 handle 查询 workspace 应保持成功（Context requireStream=false
// 放行）；执行入口对未绑定流返回 INVALID_VALUE。守卫语义仅在 Ascend950 上可观测
// （Context 的 SoC 门控先于守卫返回），其余 SoC 跳过。
void CheckQueryExecStreamGuard()
{
    // Check/Require 定义在命名空间 ComplexSolverTest 内；main 的 using 指令对本函数不可见
    using ComplexSolverTest::Check;
    using ComplexSolverTest::Require;
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::strncmp(soc, "Ascend950", 9) != 0)
    {
        std::cout << "cgetri query/exec stream guard cases skipped on " << (soc == nullptr ? "unknown" : soc)
                  << std::endl;
        return;
    }
    aclsolverHandle_t bareHandle = nullptr;
    Check(aclsolverCreate(&bareHandle), "aclsolverCreate");
    int lwork = 0;
    Check(aclsolverCgetri_bufferSize(bareHandle, 32, nullptr, 32, &lwork), "bufferSize on unbound-stream handle");
    Require(lwork > 0, "bufferSize produced no workspace size");
    const int execRet = aclsolverCgetri(bareHandle, 32, nullptr, 32, nullptr, nullptr, 0, nullptr);
    Require(execRet == ACLSOLVER_STATUS_INVALID_VALUE, "exec entry must reject unbound-stream handle");
    Check(aclsolverDestroy(bareHandle), "aclsolverDestroy");
    std::cout << "[Success] cgetri query/exec stream guard cases behaved as expected." << std::endl;
}

namespace
{
int ParseIntArg(const char* value, const char* name)
{
    const std::string text(value);
    std::size_t consumed = 0;
    const int parsed = std::stoi(text, &consumed);
    if (consumed != text.size())
    {
        throw std::invalid_argument(std::string("invalid integer argument for ") + name + ": " + text);
    }
    return parsed;
}
}  // namespace

int main(int argc, char** argv)
{
    using namespace ComplexSolverTest;
    try
    {
        int device = argc > 1 ? ParseIntArg(argv[1], "device") : 0;
        int m = argc > 2 ? ParseIntArg(argv[2], "m") : 32;
        int n = m;
        int batch = 1;
        Require(m > 0 && n > 0 && batch > 0, "positive dimensions required");
        Session session(device);
        CheckQueryExecStreamGuard();
        RunSingle(session, true, m, n, "cgetri");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
