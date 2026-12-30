/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "solver_test/device.h"

namespace
{
using namespace solver_test::device;
constexpr auto lower = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto fp64 = ACLSOLVER_C_64F;
constexpr auto ok = ACLSOLVER_STATUS_SUCCESS;
constexpr auto invalid = ACLSOLVER_STATUS_INVALID_VALUE;

class XsytrsBoundary : public ::testing::Test
{
   protected:
    Session session{DeviceIdFromEnvironment()};
    Buffer matrix{64}, rhs{64}, piv{16}, status{sizeof(int)};
    int64_t n = 2, nrhs = 2, lda = 2, ldb = 2;
    const void* a = matrix.Get();
    void* b = rhs.Get();
    const int64_t* pivots = piv.As<int64_t>();
    int* info = status.As<int>();
    aclsolverDataType_t typeA = fp64, typeB = fp64;
    double scratch[14]{};
    void* host = scratch;
    size_t bytes = sizeof(scratch);

    void Check(aclsolverStatus_t expected, int result)
    {
        UploadVector(status, std::vector<int>{-99});
        ASSERT_EQ(aclsolverDnXsytrs(session.Handle(), lower, n, nrhs, typeA, a, lda, pivots, typeB, b, ldb, nullptr, 0,
                                    host, bytes, info),
                  expected);
        session.Synchronize();
        EXPECT_EQ(DownloadVector<int>(status, 1)[0], result);
    }
};

TEST_F(XsytrsBoundary, L0_Empty)
{
    n = 0;
    a = b = nullptr;
    host = nullptr;
    Check(ok, 0);
}

TEST_F(XsytrsBoundary, L1_NoRhs)
{
    nrhs = 0;
    a = b = nullptr;
    host = nullptr;
    Check(ok, 0);
}

TEST_F(XsytrsBoundary, L2_NegativeOrder)
{
    n = -1;
    Check(invalid, -2);
}
TEST_F(XsytrsBoundary, L2_NegativeRhs)
{
    nrhs = -1;
    Check(invalid, -3);
}
TEST_F(XsytrsBoundary, L2_NoFactors)
{
    a = nullptr;
    Check(invalid, -5);
}
TEST_F(XsytrsBoundary, L2_ShortLda)
{
    lda = 1;
    Check(invalid, -6);
}
TEST_F(XsytrsBoundary, L2_PivotOverlap)
{
    pivots = matrix.As<int64_t>();
    Check(invalid, -7);
}
TEST_F(XsytrsBoundary, L2_MixedTypes)
{
    typeB = ACLSOLVER_C_32F;
    Check(ACLSOLVER_STATUS_NOT_SUPPORTED, -8);
}
TEST_F(XsytrsBoundary, L2_NoB)
{
    b = nullptr;
    Check(invalid, -9);
}
TEST_F(XsytrsBoundary, L2_RhsOverlap)
{
    b = matrix.Get();
    Check(invalid, -9);
}
TEST_F(XsytrsBoundary, L2_ShortLdb)
{
    ldb = 1;
    Check(invalid, -10);
}
TEST_F(XsytrsBoundary, L2_Overflow)
{
    ldb = INT64_MAX;
    Check(invalid, -10);
}
TEST_F(XsytrsBoundary, L2_NoHost)
{
    host = nullptr;
    Check(invalid, -13);
}
TEST_F(XsytrsBoundary, L2_ShortHost)
{
    --bytes;
    Check(invalid, -14);
}
TEST_F(XsytrsBoundary, L2_InfoOverlap)
{
    info = rhs.As<int>();
    Check(invalid, -99);
}
TEST_F(XsytrsBoundary, L2_MalformedBlock)
{
    UploadVector(piv, std::vector<int64_t>{-2, 2});
    Check(ok, -7);
}

TEST_F(XsytrsBoundary, L2_NullInfo)
{
    info = nullptr;
    Check(invalid, -99);
}

TEST_F(XsytrsBoundary, L2_InfoInsidePivots)
{
    const std::vector<int64_t> indices{1, 2};
    UploadVector(piv, indices);
    info = piv.As<int>();
    Check(invalid, -99);
    EXPECT_EQ(DownloadVector<int64_t>(piv, 2), indices);
}

TEST_F(XsytrsBoundary, L2_PivotsInsideRhs)
{
    pivots = rhs.As<int64_t>();
    Check(invalid, -9);
}

TEST_F(XsytrsBoundary, L2_FactorSpanOverflow)
{
    lda = INT64_MAX;
    Check(invalid, -6);
}

TEST_F(XsytrsBoundary, L2_DeviceAsHostWorkspace)
{
    host = rhs.Get();
    Check(invalid, -13);
}

TEST_F(XsytrsBoundary, L2_InvalidDevicePivot)
{
    // The FP32 kernel must reject a zero pivot index before writing either RHS column.
    typeA = typeB = ACLSOLVER_C_32F;
    host = nullptr;
    bytes = 0;
    const std::vector<float> original{1, 2, 3, 4, 5, 6, 7, 8};
    UploadVector(matrix, std::vector<float>{1, 0, 0, 0, 0, 0, 1, 0});
    UploadVector(piv, std::vector<int64_t>{1, 0});
    UploadVector(rhs, original);
    Check(ok, -7);
    EXPECT_EQ(DownloadVector<float>(rhs, original.size()), original);
}

class XsytrsGuard : public ::testing::TestWithParam<aclsolverDataType_t>
{
   protected:
    static constexpr int order = 32;
    static constexpr int stride = order + 1;
    const int width = GetParam() == ACLSOLVER_C_32F ? 2 : 1;
    Session session{DeviceIdFromEnvironment()};

    void Check(aclsolverFillMode_t uplo, int columns, const std::vector<float>& factors,
               const std::vector<int64_t>& indices, const std::vector<float>& original, int expected, int n = order)
    {
        const auto type = GetParam();
        Buffer matrix(factors.size() * sizeof(float)), rhs(original.size() * sizeof(float));
        Buffer piv(indices.size() * sizeof(int64_t)), status(sizeof(int));
        UploadVector(matrix, factors);
        UploadVector(rhs, original);
        UploadVector(piv, indices);
        UploadVector(status, std::vector<int>{-99});
        const auto result =
            aclsolverDnXsytrs(session.Handle(), uplo, n, columns, type, matrix.Get(), n, piv.As<int64_t>(), type,
                              rhs.Get(), n + 1, nullptr, 0, nullptr, 0, status.As<int>());
        ASSERT_EQ(result, ok);
        session.Synchronize();
        const auto info = DownloadVector<int>(status, 1);
        const auto actualFactors = DownloadVector<float>(matrix, factors.size());
        const auto actualPivots = DownloadVector<int64_t>(piv, indices.size());
        const auto actualRhs = DownloadVector<float>(rhs, original.size());
        EXPECT_EQ(info.front(), expected) << ::testing::PrintToString(indices);
        EXPECT_EQ(actualFactors, factors);
        EXPECT_EQ(actualPivots, indices);
        EXPECT_EQ(actualRhs, original);
    }

    void CheckCrossPanelOverflow(aclsolverFillMode_t uplo, float multiplier, float x)
    {
        constexpr int n = 512;
        constexpr int ldb = n + 1;
        const int pivot = uplo == lower ? 0 : n - 1;
        const int step = uplo == lower ? 1 : -1;
        const int component = uplo == lower ? 0 : width - 1;
        std::vector<float> factors(width * n * n);
        for (int i = 0; i < n; ++i)
        {
            factors[width * i * (n + 1)] = 1.0F;
        }
        for (int i : {1, 2, 65, 66})
        {
            factors[width * (pivot * n + pivot + step * i) + component] = multiplier;
        }

        // Each pair exceeds FLT_MAX after multiplication, but the two panels cancel exactly.
        // The pivot entry is zero, so both triangular solves must preserve the entire RHS.
        for (int columns : {1, 2, 5, 8, 9})
        {
            SCOPED_TRACE(columns);
            std::vector<float> original(width * ldb * columns);
            for (int j = 0; j < columns; ++j)
            {
                original[width * (j * ldb + n)] = -77.0F;
            }
            SCOPED_TRACE(x);
            for (int i : {1, 2, 65, 66})
            {
                original[width * ((columns - 1) * ldb + pivot + step * i)] = i < 64 ? x : -x;
            }
            Check(uplo, columns, factors, {}, original, 0, n);
        }
    }

    // Place a 2x2 pivot and a nonzero multiplier on opposite sides of an update boundary.
    struct TiledSystem
    {
        int n;
        int components;
        int first;
        int second;
        int last;
        int columns;
        bool exchange;

        void UploadFactors(Buffer& matrix, std::vector<int64_t>& indices) const
        {
            std::vector<float> factors(components * n * n);
            for (int i = 0; i < n; ++i)
            {
                indices[i] = i + 1;
                if (i != first && i != second)
                {
                    factors[components * i * (n + 1)] = 1.0F;
                }
            }
            // D(second,first) = t and the multiplier in the last logical row is t/2,
            // where t is 1 for real factors and i for complex factors.
            indices[first] = -((exchange ? last : second) + 1);
            indices[second] = indices[first];
            factors[components * (second + first * n) + components - 1] = 1.0F;
            factors[components * (last + first * n) + components - 1] = 0.5F;
            UploadVector(matrix, factors);
        }

        void BuildRhs(std::vector<float>& input, std::vector<float>& solution) const
        {
            const int ldb = n + 1;
            const int rowB = exchange ? second : last;
            const int rowC = exchange ? last : second;
            // The three active entries follow the same permutation in the solution and RHS.
            for (int j = 0; j < columns; ++j)
            {
                const float scale = static_cast<float>(j + 1);
                const int offset = components * j * ldb;
                for (int i = 0; i < n; ++i)
                {
                    solution[offset + components * i] = scale * static_cast<float>(i + 1);
                }
                solution[offset + components * first] = 2.0F * scale;
                solution[offset + components * rowB] = 3.0F * scale;
                solution[offset + components * rowC] = 4.0F * scale;
                solution[offset + components * n] = -77.0F;
            }
            input = solution;
            for (int j = 0; j < columns; ++j)
            {
                const float scale = static_cast<float>(j + 1);
                const int offset = components * j * ldb;
                const int a = offset + components * first;
                const int b = offset + components * rowB;
                const int c = offset + components * rowC;
                if (components == 1)
                {
                    input[a] = 4.0F * scale;
                    input[b] = 5.0F * scale;
                    input[c] = 3.5F * scale;
                    continue;
                }
                input[a] = 0.0F;
                input[a + 1] = 4.0F * scale;
                input[b] = scale;
                input[c] = -1.5F * scale;
                input[c + 1] = 2.0F * scale;
            }
        }
    };

    void CheckTiled(aclsolverFillMode_t uplo, int n, int columns, int offset = 0, bool exchange = true)
    {
        const int ldb = n + 1;
        const int first = uplo == lower ? offset : n - 1 - offset;
        const int second = uplo == lower ? first + 1 : first - 1;
        const TiledSystem data{n, width, first, second, uplo == lower ? n - 1 : 0, columns, exchange};
        std::vector<int64_t> indices(n);
        std::vector<float> input, solution(width * ldb * columns);
        Buffer matrix(width * n * n * sizeof(float)), rhs(solution.size() * sizeof(float));
        Buffer piv(indices.size() * sizeof(int64_t)), status(sizeof(int));
        data.UploadFactors(matrix, indices);
        data.BuildRhs(input, solution);
        const auto type = GetParam();
        for (int expected : {-7, 0})
        {
            SCOPED_TRACE(expected);
            indices[data.last] = expected == 0 ? data.last + 1 : 0;
            UploadVector(piv, indices);
            UploadVector(rhs, input);
            UploadVector(status, std::vector<int>{-99});
            const auto result =
                aclsolverDnXsytrs(session.Handle(), uplo, n, columns, type, matrix.Get(), n, piv.As<int64_t>(), type,
                                  rhs.Get(), ldb, nullptr, 0, nullptr, 0, status.As<int>());
            ASSERT_EQ(result, ok);
            session.Synchronize();
            const auto info = DownloadVector<int>(status, 1);
            const auto actual = DownloadVector<float>(rhs, input.size());
            EXPECT_EQ(info.front(), expected);
            EXPECT_EQ(actual, expected == 0 ? solution : input);
        }
    }
};

// A second round on 72 cores crosses the 4096-row cache boundary.
TEST_P(XsytrsGuard, TiledLower) { CheckTiled(lower, 4097, 73); }

TEST_P(XsytrsGuard, TiledUpper) { CheckTiled(ACLSOLVER_FILL_MODE_UPPER, 4098, 73); }

// Split the 2x2 pivot across two panels, both with and without a distant exchange.
TEST_P(XsytrsGuard, SingleRhsLower)
{
    CheckTiled(lower, 1025, 1, 63);
    CheckTiled(lower, 1025, 1, 63, false);
}

TEST_P(XsytrsGuard, SingleRhsUpper)
{
    CheckTiled(ACLSOLVER_FILL_MODE_UPPER, 1025, 1, 63);
    CheckTiled(ACLSOLVER_FILL_MODE_UPPER, 1025, 1, 63, false);
}

// Every RHS must survive a bad pivot. Then solve with a 2x2 pivot spanning two panels.
TEST_P(XsytrsGuard, FewRhsLower) { CheckTiled(lower, 1025, 2, 63); }

TEST_P(XsytrsGuard, FewRhsUpper) { CheckTiled(ACLSOLVER_FILL_MODE_UPPER, 1025, 8, 63); }

TEST_P(XsytrsGuard, FewRhsOverflow)
{
    // Only the last column needs the full dot product to avoid overflowing a panel subtotal.
    constexpr int n = 512;
    constexpr int columns = 5;
    std::vector<float> factors(width * n * n);
    std::vector<float> original(width * (n + 1) * columns);
    for (int i = 0; i < n; ++i)
    {
        factors[width * i * (n + 1)] = 1.0F;
    }
    for (int i : {1, 64, 66, 67})
    {
        factors[width * i] = 1.0F;
        for (int j = 0; j < columns; ++j)
        {
            const float scale = j == columns - 1 ? 2.0e38F : static_cast<float>(j + 1);
            original[width * (j * (n + 1) + i)] = (i == 1 || i == 67) ? -scale : scale;
        }
    }
    Check(lower, columns, factors, {}, original, 0, n);

    // Preserve the same products but keep every RHS below the full-dot threshold.
    for (int i : {1, 64, 66, 67})
    {
        factors[width * i] = 1024.0F;
        original[width * ((columns - 1) * (n + 1) + i)] *= 0x1p-10F;
    }
    Check(lower, columns, factors, {}, original, 0, n);
}

TEST_P(XsytrsGuard, CrossPanelOverflowLower)
{
    CheckCrossPanelOverflow(lower, 1024.0F, 0x1p117F);
    CheckCrossPanelOverflow(lower, 1024.0F, 2.0e38F * 0x1p-10F);
    CheckCrossPanelOverflow(lower, 0x1p100F, 0x1p100F);
    CheckCrossPanelOverflow(lower, 0x1p123F, 0x1p112F);
}

TEST_P(XsytrsGuard, CrossPanelOverflowUpper)
{
    CheckCrossPanelOverflow(ACLSOLVER_FILL_MODE_UPPER, 1024.0F, 0x1p117F);
    CheckCrossPanelOverflow(ACLSOLVER_FILL_MODE_UPPER, 1024.0F, 2.0e38F * 0x1p-10F);
    CheckCrossPanelOverflow(ACLSOLVER_FILL_MODE_UPPER, 0x1p100F, 0x1p100F);
    CheckCrossPanelOverflow(ACLSOLVER_FILL_MODE_UPPER, 0x1p123F, 0x1p112F);
}

TEST_P(XsytrsGuard, CrossPanelOverflowSwap)
{
    constexpr int n = 512;
    constexpr int columns = 8;
    constexpr float x = 0x1p117F;
    std::vector<float> factors(width * n * n);
    std::vector<int64_t> indices(n);
    std::vector<float> original(width * (n + 1) * columns);
    for (int i = 0; i < n; ++i)
    {
        factors[width * i * (n + 1)] = 1.0F;
        indices[i] = i + 1;
    }
    // The 2x2 pivot swaps rows 1 and 65. Both rows of the block must combine
    // packed rows 2 and 65 with remote rows 66 and 67 before undoing the swap.
    factors[width] = 2.0F;  // D starts with the nonsingular block [[1, 2], [2, 1]].
    indices[0] = -66;
    indices[1] = -66;
    for (int i : {2, 65, 66, 67})
    {
        factors[width * i] = 1024.0F;
        factors[width * (n + i)] = 1024.0F;
    }
    for (int j = 0; j < columns; ++j)
    {
        const int base = j * (n + 1);
        original[width * (base + 1)] = x;
        original[width * (base + 2)] = x;
        original[width * (base + 66)] = -x;
        original[width * (base + 67)] = -x;
    }
    Check(lower, columns, factors, indices, original, 0, n);
}

TEST_P(XsytrsGuard, SingleRhsOverflow)
{
    // The tail alone contains two same-sign terms before cancellation. The complete
    // dot product cancels in order and must leave a finite, unchanged first entry.
    constexpr int n = 512;
    std::vector<float> factors(width * n * n);
    std::vector<float> original(width * (n + 1));
    for (int i = 0; i < n; ++i)
    {
        factors[width * i * (n + 1)] = 1.0F;
    }
    for (int i : {1, 64, 66, 67})
    {
        factors[width * i] = 1.0F;
        original[width * i] = (i == 1 || i == 67) ? -2.0e38F : 2.0e38F;
    }
    Check(lower, 1, factors, {}, original, 0, n);
}

TEST_P(XsytrsGuard, SingleRhsRepeatedPivot)
{
    constexpr int n = 1025;
    std::vector<float> factors(width * n * n);
    std::vector<int64_t> indices(n);
    std::vector<float> original(width * (n + 1), -77.0F);
    for (int i = 0; i < n; ++i)
    {
        factors[width * i * (n + 1)] = 1.0F;
        indices[i] = i + 1;
        original[width * i] = static_cast<float>(i + 1);
    }
    // Two adjacent 2x2 pivots share the same swap target. Four equal negative
    // indices still encode two pairs when the second straddles the panel edge.
    for (int k : {61, 63})
    {
        indices[k] = -n;
        indices[k + 1] = -n;
        factors[width * k * (n + 1)] = 0.0F;
        factors[width * (k + 1) * (n + 1)] = 0.0F;
        factors[width * (k * n + k + 1)] = 1.0F;
    }
    // Each off-diagonal block swaps equal values after applying the two interchanges.
    original[width * (n - 1)] = original[width * 61];
    original[width * 62] = original[width * 63];
    Check(lower, 1, factors, indices, original, 0, n);
    indices[64] = -(n - 1);
    Check(lower, 1, factors, indices, original, -7, n);
}

TEST_P(XsytrsGuard, InvalidPivots)
{
    constexpr int columns = 32;
    std::vector<float> factors(width * order * order);
    std::vector<int64_t> indices(order);
    for (int i = 0; i < order; ++i)
    {
        factors[width * i * (order + 1)] = 2.0F;
        indices[i] = i + 1;
    }
    std::vector<float> original(width * stride * columns);
    for (size_t i = 0; i < original.size(); ++i)
    {
        original[i] = static_cast<float>(i + 1);
    }
    // At physical row zero, narrowing 2^32 + 1 would give a legal pivot in either triangle.
    constexpr int64_t oversized = (int64_t{1} << 32) + 1;
    for (auto uplo : {lower, ACLSOLVER_FILL_MODE_UPPER})
    {
        SCOPED_TRACE(uplo);
        for (int64_t pivot : {int64_t{0}, oversized})
        {
            SCOPED_TRACE(pivot);
            auto malformed = indices;
            malformed.front() = pivot;
            Check(uplo, columns, factors, malformed, original, -7);
        }
        auto isolated = indices;
        isolated[uplo == lower ? order - 1 : 0] = -1;
        Check(uplo, columns, factors, isolated, original, -7);
        auto broken = indices;
        const int first = uplo == lower ? 0 : order - 2;
        broken[first] = -2;
        broken[first + 1] = -3;
        Check(uplo, columns, factors, broken, original, -7);
    }
}

TEST_P(XsytrsGuard, OverflowRecovery)
{
    // D = I, and only the first column of L has multipliers. Equal signs meet
    // in the reduction tree but consecutive terms cancel in the ordered sum.
    std::vector<float> factors(width * order * order);
    std::vector<float> original(width * stride);
    for (int i = 0; i < order; ++i)
    {
        factors[width * i * (order + 1)] = 1.0F;
        factors[width * i] = 1.0F;
    }
    for (int i = 1; i < order - 1; ++i)
    {
        original[width * i] = i % 2 == 1 ? 2.0e38F : -2.0e38F;
    }
    Check(lower, 1, factors, {}, original, 0);
}

INSTANTIATE_TEST_SUITE_P(Parallel, XsytrsGuard, ::testing::Values(ACLSOLVER_R_32F, ACLSOLVER_C_32F));
}  // namespace
