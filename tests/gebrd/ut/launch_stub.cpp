/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "utils/gm_addr.h"
#include "sgesvda_strided_batched/arch35/gesvda_workspace.h"
#include <array>
#include <cstdint>
#include <type_traits>
namespace
{
int launches = 0;
std::array<uint64_t, 21> args{};
template <class T>
uint64_t Encode(T value)
{
    if constexpr (std::is_pointer_v<T>)
        return reinterpret_cast<uintptr_t>(value);
    else
        return static_cast<uint64_t>(value);
}

template <class... Args>
void Record(int op, Args... values)
{
    ++launches;
    args = {Encode(op), Encode(values)...};
}
}  // namespace
extern "C" void ResetLaunch() { launches = 0; }
extern "C" int LaunchCount() { return launches; }
extern "C" uint64_t LaunchArg(unsigned index) { return args.at(index); }
void sgebrd_kernel_do(void* stream, GM_ADDR a, GM_ADDR d, GM_ADDR e, GM_ADDR q, GM_ADDR p, GM_ADDR info, int m, int n,
                      int ld)
{
    Record(0, stream, a, d, e, q, p, info, m, n, ld);
}
void sorgbr_kernel_do(void* stream, GM_ADDR a, GM_ADDR tau, GM_ADDR info, int m, int n, int ld, int k, int right)
{
    Record(1, stream, a, tau, info, m, n, ld, k, right);
}
void sgesvda_strided_batched_kernel_do(void* stream, GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work,
                                       GM_ADDR info, int m, int n, int rank, int lda, int ldu, int ldv, int batches,
                                       int vectors, int residual, int64_t sa, int64_t ss, int64_t su, int64_t sv,
                                       GesvdaLayout::Plan plan)
{
    Record(2, stream, a, s, u, v, work, info, m, n, rank, lda, ldu, ldv, batches, vectors, residual, sa, ss, su, sv);
    if (residual)
    {
        auto* norms = reinterpret_cast<float*>(work) + plan.errors;
        for (int b = 0; b < batches; ++b) norms[b] = 0.25f * (b + 1);
    }
}
void cgebrd_kernel_do(void* stream, GM_ADDR a, GM_ADDR d, GM_ADDR e, GM_ADDR q, GM_ADDR p, GM_ADDR info, int m, int n,
                      int ld)
{
    Record(3, stream, a, d, e, q, p, info, m, n, ld);
}
void cungbr_kernel_do(void* stream, GM_ADDR a, GM_ADDR tau, GM_ADDR info, int m, int n, int ld, int k, int right)
{
    Record(4, stream, a, tau, info, m, n, ld, k, right);
}
void cgesvda_strided_batched_kernel_do(void* stream, GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work,
                                       GM_ADDR info, int m, int n, int rank, int lda, int ldu, int ldv, int batches,
                                       int vectors, int residual, int64_t sa, int64_t ss, int64_t su, int64_t sv,
                                       GesvdaLayout::Plan plan)
{
    Record(5, stream, a, s, u, v, work, info, m, n, rank, lda, ldu, ldv, batches, vectors, residual, sa, ss, su, sv);
    if (residual)
    {
        auto* norms = reinterpret_cast<float*>(work) + plan.errors;
        for (int b = 0; b < batches; ++b) norms[b] = 0.25f * (b + 1);
    }
}
