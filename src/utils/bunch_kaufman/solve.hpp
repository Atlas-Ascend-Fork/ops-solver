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

// Reuse the scaled division and column-major factor indexing used by Xsytrf.
#ifdef OPS_SOLVER_BK_SIMT
#define OPS_SOLVER_XSYTRF_SIMT
#define BK_INLINE __simt_callee__ inline
#else
#define BK_INLINE inline
#endif
#include "../../xsytrf/kernel/xsytrf_factor.hpp"
#undef OPS_SOLVER_XSYTRF_SIMT

#ifdef OPS_SOLVER_BK_SIMT
// On Ascend 950, the sign-bit ternary for infinite components can lower to
// unsupported fcopysign. Convert the sign through integer arithmetic instead.
template <>
BK_INLINE float Xsytrf::Value<float, true>::UnitInfComponent(float x)
{
    using Traits = Xsytrf::ScalarTraits<float>;
    const uint32_t bits = Traits::ToBits(x);
    if ((bits & Traits::MAG_MASK) != Traits::EXP_MASK)
    {
        return 0.0F;
    }
    const int sign = static_cast<int>(bits >> 31);
    return static_cast<float>(1 - 2 * sign);
}
#endif

namespace BunchKaufman
{
#ifdef OPS_SOLVER_BK_SIMT
template <int Lanes>
__simt_vf__ __aicore__ LAUNCH_BOUND(Lanes) void PackVf(__gm__ const uint32_t* a, __gm__ uint32_t* packed, int64_t n,
                                                       int64_t lda, int64_t first, int64_t count, bool upper, int width)
{
    for (int64_t j = first + blockIdx.x; j < first + count; j += gridDim.x)
    {
        // Sum the lengths of the columns preceding j in this slice.
        const int64_t offset = (j - first) * (upper ? j + first + 1 : 2 * n - j - first + 1) / 2;
        const int64_t source = j * lda + (upper ? 0 : j);
        const int64_t words = (upper ? j + 1 : n - j) * width;
        for (int64_t k = threadIdx.x; k < words; k += Lanes)
        {
            packed[offset * width + k] = a[source * width + k];
        }
    }
}
#endif

// Reverse both matrix axes and the RHS row order for an upper factorization.
// Each column is independent. Mirror only the off-diagonal of D and the
// multipliers in the backward substitution for a Hermitian system.
template <typename T, bool Complex, bool Hermitian, class FactorPtr, class RhsPtr, class IndexPtr,
          class Factors = Xsytrf::Triangle<T, Complex, FactorPtr>>
struct Column
{
    using Scalar = Xsytrf::Value<T, Complex>;
    Factors a;
    RhsPtr b;
    IndexPtr pivots;

    BK_INLINE Scalar Mirror(Scalar x) const { return {x.re, Hermitian ? -x.im : x.im}; }

    BK_INLINE Scalar Diagonal(int64_t i) const
    {
        const Scalar x = a.Load(i, i);
        return {x.re, Hermitian ? T(0) : x.im};
    }

    BK_INLINE Scalar Load(int64_t i) const
    {
        const int64_t row = a.Physical(i);
        if constexpr (Complex)
        {
            return {b[2 * row], b[2 * row + 1]};
        }
        return {b[row], 0};
    }

    BK_INLINE void Store(int64_t i, Scalar x) const
    {
        const int64_t row = a.Physical(i);
        if constexpr (Complex)
        {
            b[2 * row] = x.re;
            b[2 * row + 1] = x.im;
        }
        else
        {
            b[row] = x.re;
        }
    }

    BK_INLINE int64_t Pivot(int64_t i) const
    {
        const int64_t row = a.Physical(i);
        return pivots == nullptr ? row + 1 : pivots[row];
    }

    BK_INLINE int64_t Target(int64_t pivot) const { return a.Physical((pivot < 0 ? -pivot : pivot) - 1); }

    BK_INLINE bool ValidPivots() const
    {
        for (int64_t i = 0; i < a.n; ++i)
        {
            const int64_t p = Pivot(i);
            if (p == 0 || p < -a.n || p > a.n)
            {
                return false;
            }
            if (p < 0)
            {
                ++i;
                if (i == a.n || Pivot(i) != p)
                {
                    return false;
                }
            }
            if (Target(p) < i)
            {
                return false;
            }
        }
        return true;
    }

    BK_INLINE void Swap(int64_t i, int64_t p) const
    {
        const int64_t j = Target(p);
        if (i != j)
        {
            const Scalar x = Load(i);
            Store(i, Load(j));
            Store(j, x);
        }
    }

    BK_INLINE void SolveBlock(int64_t k, Scalar x, Scalar y) const
    {
        // Normalize both rows by their respective off-diagonal entries.
        // This avoids squaring a potentially large or tiny pivot.
        const Scalar lower = a.Load(k + 1, k);
        const Scalar upper = Mirror(lower);
        const Scalar d1 = Diagonal(k).DivideBy(upper);
        const Scalar d2 = Diagonal(k + 1).DivideBy(lower);
        const Scalar det = d1 * d2 - Scalar{1, 0};
        const Scalar r = x.DivideBy(upper);
        const Scalar s = y.DivideBy(lower);
        Store(k, (d2 * r - s).DivideBy(det));
        Store(k + 1, (d1 * s - r).DivideBy(det));
    }

    BK_INLINE bool Solve() const
    {
        if (pivots != nullptr && !ValidPivots())
        {
            return false;
        }
        SolveValidated();
        return true;
    }

    BK_INLINE void SolveValidated() const
    {
        // The packed multipliers precede subsequent interchanges, so apply
        // each pivot immediately before its triangular update.
        for (int64_t k = 0; k < a.n;)
        {
            const int64_t p = Pivot(k);
            const int64_t end = p < 0 ? k + 1 : k;
            Swap(end, p);
            const Scalar x = Load(k);
            const Scalar y = Load(end);
            for (int64_t i = end + 1; i < a.n; ++i)
            {
                Scalar z = Load(i) - a.Load(i, k) * x;
                if (p < 0)
                {
                    z = z - a.Load(i, end) * y;
                }
                Store(i, z);
            }
            if (p < 0)
            {
                SolveBlock(k, x, y);
            }
            else
            {
                Store(k, x.DivideBy(Diagonal(k)));
            }
            k = end + 1;
        }
        // Solve with the transpose or adjoint, undoing swaps in reverse.
        for (int64_t end = a.n - 1; end >= 0;)
        {
            const int64_t p = Pivot(end);
            const int64_t start = p < 0 ? end - 1 : end;
            for (int64_t j = start; j <= end; ++j)
            {
                Scalar x = Load(j);
                for (int64_t i = end + 1; i < a.n; ++i)
                {
                    x = x - Mirror(a.Load(i, j)) * Load(i);
                }
                Store(j, x);
            }
            Swap(end, p);
            end = start - 1;
        }
    }
};
}  // namespace BunchKaufman
#undef BK_INLINE
