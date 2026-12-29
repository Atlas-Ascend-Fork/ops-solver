/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Use independent seeds for the quick checks and the exhaustive boundary grid.
std::vector<MatrixCase> SmokeCases()
{
    return {
        {'C', 'L', 3, "Dominant", 2}, {'Z', 'U', 4, "Random", 3},  {'C', 'L', 31, "Singular", 2},
        {'Z', 'U', 32, "NoPivot", 3}, {'C', 'L', 64, "Block2", 2}, {'Z', 'U', 128, "Swap", 3},
    };
}

// Reference already covers these orders with padding and with unpadded random matrices.
// The singleton has no second row for an interchange or a 2x2 pivot.
void AddCompactCases(std::vector<MatrixCase>& cases, char type, char uplo)
{
    for (int n : {1, 2, 33, 65, 129})
    {
        for (auto variant : {"Dominant", "Singular", "NoPivot"})
        {
            cases.push_back({type, uplo, n, variant, 1});
        }
        if (n > 1)
        {
            cases.push_back({type, uplo, n, "Block2", 1});
            cases.push_back({type, uplo, n, "Swap", 1});
        }
    }
}

void AddOrderGrid(std::vector<MatrixCase>& cases, char type, char uplo)
{
    for (int n : {3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128})
    {
        for (auto variant : {"Dominant", "Random", "Singular", "NoPivot", "Block2", "Swap"})
        {
            cases.push_back({type, uplo, n, variant, 0});
            cases.push_back({type, uplo, n, variant, 1});
        }
    }
}

std::vector<MatrixCase> BoundaryCases()
{
    std::vector<MatrixCase> cases;
    for (char type : {'C', 'Z'})
    {
        for (char uplo : {'L', 'U'})
        {
            AddCompactCases(cases, type, uplo);
            AddOrderGrid(cases, type, uplo);
        }
    }
    return cases;
}

std::vector<MatrixCase> ParallelCases()
{
    std::vector<MatrixCase> cases;
    for (char uplo : {'L', 'U'})
    {
        // Alternate the padded and compact layouts across the dispatch and row-tile boundaries.
        for (int n : {127, 128, 129, 130, 159, 160, 161, 255, 256, 257, 289})
        {
            cases.push_back({'C', uplo, n, "Random", 2 + n % 2});
        }
        for (int n : {127, 159, 255})
        {
            cases.push_back({'C', uplo, n, "Singular", 2});
            cases.push_back({'C', uplo, n + 1, "NoPivot", 3});
            cases.push_back({'C', uplo, n + 2, "Block2", 2});
        }
        cases.push_back({'C', uplo, 130, "Swap", 3});
        cases.push_back({'C', uplo, 289, "Swap", 2});
        cases.push_back({'C', uplo, 161, "TiedBlock2", 3});
        cases.push_back({'C', uplo, 257, "TiedBlock2", 2});
        cases.push_back({'C', uplo, 160, "TailBefore", 2});
        cases.push_back({'C', uplo, 161, "TailCross", 3});
        cases.push_back({'C', uplo, 159, "DoubleSingular", 2});
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(L0, HetrfLapack, ::testing::ValuesIn(SmokeCases()), Name);
INSTANTIATE_TEST_SUITE_P(L1, HetrfLapack, ::testing::ValuesIn(BoundaryCases()), Name);
INSTANTIATE_TEST_SUITE_P(Parallel, HetrfLapack, ::testing::ValuesIn(ParallelCases()), Name);
