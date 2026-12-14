/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../utils/complex_solver_test.h"

using namespace ComplexSolverTest;

// 查询/执行路径守卫用例（issue #810/#811，检视 #665）：_bufferSize 只做形状推导不
// 消费流，未绑定流的 handle 查询 workspace 应保持成功（Context requireStream=false
// 放行）；执行入口对未绑定流返回 INVALID_VALUE。守卫语义仅在 Ascend950 上可观测
// （Context 的 SoC 门控先于守卫返回），其余 SoC 跳过。
void CheckQueryExecStreamGuard()
{
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::strncmp(soc, "Ascend950", 9) != 0)
    {
        std::cout << "cgetrf query/exec stream guard cases skipped on " << (soc == nullptr ? "unknown" : soc)
                  << std::endl;
        return;
    }
    aclsolverHandle_t bareHandle = nullptr;
    Check(aclsolverCreate(&bareHandle), "aclsolverCreate");
    int lwork = 0;
    // 仅 m > 768 且 n > 8 的分布式面板路径需要 workspace，32x32 的查询合法地返回 0；
    // 用启用分布式面板的形状查询，lwork > 0 的断言才有区分力
    Check(aclsolverCgetrf_bufferSize(bareHandle, 1024, 32, nullptr, 1024, &lwork),
          "bufferSize on unbound-stream handle");
    Require(lwork > 0, "bufferSize produced no workspace size");
    const int execRet = aclsolverCgetrf(bareHandle, 32, 32, nullptr, 32, nullptr, nullptr, nullptr);
    Require(execRet == ACLSOLVER_STATUS_INVALID_VALUE, "exec entry must reject unbound-stream handle");
    Check(aclsolverDestroy(bareHandle), "aclsolverDestroy");
    std::cout << "[Success] cgetrf query/exec stream guard cases behaved as expected." << std::endl;
}

void CheckPivotRange(const Session& session, int m, int n, float d)
{
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::strncmp(soc, "Ascend950", 9) != 0)
    {
        return;
    }
    // (d/2) / (d + di) is exactly (1-i)/4 for every tested scale.
    std::vector<aclFloatComplex> matrix(static_cast<size_t>(m) * n, aclFloatComplex{0.0f, 0.0f});
    matrix[0] = {d, d};
    matrix[m - 1] = {0.5f * d, 0.0f};
    for (int k = 1; k < n; ++k)
    {
        matrix[k * m + k] = {1.0f, 0.0f};
    }
    const size_t bytes = matrix.size() * sizeof(aclFloatComplex);
    DeviceBuffer a(bytes), pivots(n * sizeof(int)), info(sizeof(int));
    a.Upload(matrix.data(), bytes);
    Factor(session, m, n, a.As<aclFloatComplex>(), m, pivots.As<int>(), info.As<int>());
    CheckInfo(info, 1);
    a.Download(matrix.data(), bytes);
    const auto lower = matrix[m - 1];
    Require(matrix[0].real == d && matrix[0].imag == d && lower.real == 0.25f && lower.imag == -0.25f &&
                matrix[m + 1].real == 1.0f && matrix[m + 1].imag == 0.0f,
            "complex pivot normalization corrupted the LU factors");
}

// 负向用例（issue #896）：全 NaN 枢轴列曾使分布式面板的枢轴归约停在 0x7fffffff
// 哨兵行上，原样写入用户可见 devIpiv，并被行重排核当作行索引产生设备越界读写。
// 修复后 NaN 分数按缓存路径 PivotScore 的 "NaN has the inactive score" 口径归一为
// 无效分，全 NaN 枢轴列退化为主元行 = 对角行（自换位），devIpiv 落在合法 1-based
// 行号域。分布式面板仅由 3510（Ascend950）的 SIMT VF 路径使用（m > 768 使能），
// 其余 SoC 跳过。
void CheckAllNanPivotColumn(const Session& session)
{
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::strncmp(soc, "Ascend950", 9) != 0)
    {
        std::cout << "cgetrf all-NaN pivot column case skipped on " << (soc == nullptr ? "unknown" : soc) << std::endl;
        return;
    }
    constexpr int m = 1024;  // > 768 使能分布式面板路径
    constexpr int n = 16;
    std::vector<aclFloatComplex> matrix(static_cast<size_t>(m) * n, aclFloatComplex{1.0f, 1.0f});
    for (int row = 0; row < m; ++row)
    {
        matrix[static_cast<size_t>(row)] = aclFloatComplex{std::nanf(""), 0.0f};
    }
    DeviceBuffer a(matrix.size() * sizeof(aclFloatComplex)), pivots(static_cast<size_t>(n) * sizeof(int)),
        info(sizeof(int));
    a.Upload(matrix.data(), matrix.size() * sizeof(aclFloatComplex));
    Factor(session, m, n, a.As<aclFloatComplex>(), m, pivots.As<int>(), info.As<int>());
    std::vector<int> values(n);
    pivots.Download(values.data(), values.size() * sizeof(int));
    Require(std::all_of(values.begin(), values.end(), [m](int value) { return value >= 1 && value <= m; }),
            "all-NaN pivot column produced an out-of-range pivot row in devIpiv");
    std::cout << "[Success] cgetrf all-NaN pivot column case behaved as expected." << std::endl;
}

void CheckFinitePanelUpdate(const Session& session, int m, int n, bool imaginary)
{
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::strncmp(soc, "Ascend950", 9) != 0)
    {
        return;
    }
    // v + 3v/8 overflows float, but the other product cancels the increment exactly.
    constexpr float v = 0x1.8p127f;
    std::vector<aclFloatComplex> matrix(static_cast<size_t>(m) * n, aclFloatComplex{0.0f, 0.0f});
    matrix[0] = {1.0f, 0.0f};
    matrix[1] = {0.375f, 0.375f};
    matrix[m] = {imaginary ? v : -v, -v};
    matrix[m + 1] = imaginary ? aclFloatComplex{0.0f, v} : aclFloatComplex{v, 0.0f};
    for (int k = 2; k < n; ++k)
    {
        matrix[k * m + k] = {1.0f, 0.0f};
    }
    const size_t bytes = matrix.size() * sizeof(aclFloatComplex);
    DeviceBuffer a(bytes), pivots(n * sizeof(int)), info(sizeof(int));
    a.Upload(matrix.data(), bytes);
    Factor(session, m, n, a.As<aclFloatComplex>(), m, pivots.As<int>(), info.As<int>());
    CheckInfo(info, 1);
    a.Download(matrix.data(), bytes);
    const auto u = matrix[m + 1];
    Require(u.real == (imaginary ? -0.75f * v : v) && u.imag == (imaginary ? v : 0.75f * v),
            "finite complex panel update lost cancellation at U(2,2)");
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
        int n = argc > 3 ? ParseIntArg(argv[3], "n") : 32;
        int batch = 1;
        Require(m > 0 && n > 0 && batch > 0, "positive dimensions required");
        Session session(device);
        CheckQueryExecStreamGuard();
        CheckPivotRange(session, 1024, 9, 0x1p-140f);
        CheckPivotRange(session, 2048, 8, -0x1p-140f);
        CheckPivotRange(session, 4096, 9, 0x1p-140f);
        CheckPivotRange(session, 4096, 9, 0x1.8p127f);
        CheckAllNanPivotColumn(session);
        for (bool imaginary : {false, true})
        {
            CheckFinitePanelUpdate(session, 2, 2, imaginary);
            CheckFinitePanelUpdate(session, 2048, 8, imaginary);
            CheckFinitePanelUpdate(session, 4096, 9, imaginary);
        }
        RunSingle(session, false, m, n, "cgetrf");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
