/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Exercise both sides of the 32-lane boundary and the 32-block grid limit.
// Keep wide right-hand sides small in the row dimension.
void AddRhsBoundaries(std::vector<MatrixCase>& cases, char type, char uplo)
{
    cases.push_back({type, uplo, 1, 5, "NoPivot", 7});
    cases.push_back({type, uplo, 1, 4, "Random", 0});
    cases.push_back({type, uplo, 2, 2, "Block2", 1});
    cases.push_back({type, uplo, 3, 3, "Swap", 0});
    cases.push_back({type, uplo, 4, 31, "Block2", 0});
    cases.push_back({type, uplo, 4, 32, "NoPivot", 2});
    cases.push_back({type, uplo, 4, 33, "Swap", 1});
    cases.push_back({type, uplo, 3, 63, "Swap", 3});
    cases.push_back({type, uplo, 3, 64, "Block2", 0});
    cases.push_back({type, uplo, 3, 1023, "Block2", 1});
    cases.push_back({type, uplo, 3, 1024, "Swap", 0});
    cases.push_back({type, uplo, 17, 1, "Random", 3});
    cases.push_back({type, uplo, 64, 2, "NoPivot", 7});
}

std::vector<MatrixCase> Cases(int level)
{
    std::vector<MatrixCase> cases;
    for (char type : {'S', 'D', 'C', 'Z'})
    {
        for (char uplo : {'L', 'U'})
        {
            if (level == 0)
            {
                cases.push_back({type, uplo, 5, 3, "Block2", 1});
                cases.push_back({type, uplo, 1, 1, "NoPivot", 0});
                continue;
            }
            for (int n : {2, 3, 17, 31, 32, 33, 65, 129, 257})
            {
                for (const auto* variant : {"NoPivot", "Swap", "Block2", "Random"})
                {
                    cases.push_back({type, uplo, n, 1, variant, 0});
                    cases.push_back({type, uplo, n, 4, variant, 3});
                }
            }
            cases.push_back({type, uplo, 4, 65, "Block2", 2});
            cases.push_back({type, uplo, 3, 1025, "NoPivot", 1});
            AddRhsBoundaries(cases, type, uplo);
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(L0, SytrsLapack, ::testing::ValuesIn(Cases(0)), Name);
INSTANTIATE_TEST_SUITE_P(L1, SytrsLapack, ::testing::ValuesIn(Cases(1)), Name);

// Change one dispatch boundary at a time with well-conditioned factors.
void AddParallelCases(std::vector<MatrixCase>& cases, char type, char uplo)
{
    for (int n : {31, 32, 33})
    {
        cases.push_back({type, uplo, n, 1, "Block2", 1});
        cases.push_back({type, uplo, n, 31, "Swap", 0});
        cases.push_back({type, uplo, n, 32, "Block2", 3});
        cases.push_back({type, uplo, n, 33, "NoPivot", 1});
    }
}

// Cross the core-count and column-group boundaries with a partial final row tile.
void AddGroupedRhsCases(std::vector<MatrixCase>& cases, char type, char uplo)
{
    const auto* variant = uplo == 'L' ? "Swap" : "Block2";
    for (int nrhs : {33,  63,  64,  65,  71,  72,  73,   79,   80,   81,   95,   96,  97,
                     127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 1151, 1152, 1153})
    {
        cases.push_back({type, uplo, 35, nrhs, variant, 3});
    }
    cases.push_back({type, uplo, 256, uplo == 'L' ? 128 : 129, variant, 1});
}

// Single-column solves around the order threshold and the next panel boundary.
void AddSingleRhsCases(std::vector<MatrixCase>& cases, char type, char uplo)
{
    cases.push_back({type, uplo, 511, 1, "NoPivot", 0});
    cases.push_back({type, uplo, 512, 1, "Identity", 3});
    cases.push_back({type, uplo, 513, 1, "NoPivot", 1});
    cases.push_back({type, uplo, 575, 1, "Block2", 3});
    cases.push_back({type, uplo, 576, 1, "Swap", 0});
    cases.push_back({type, uplo, 577, 1, "Identity", 1});
}

// Cross the order and column cutoffs, including uneven block assignments.
void AddFewRhsCases(std::vector<MatrixCase>& cases, char type)
{
    cases.push_back({type, 'L', 511, 2, "Swap", 1});
    cases.push_back({type, 'L', 512, 2, "Swap", 1});
    cases.push_back({type, 'U', 512, 8, "NoPivot", 0});
    cases.push_back({type, 'U', 512, 9, "NoPivot", 0});
    cases.push_back({type, 'U', 513, 3, "Block2", 3});
    cases.push_back({type, 'L', 513, 4, "NoPivot", 1});
    cases.push_back({type, 'U', 513, 5, "Swap", 0});
    cases.push_back({type, 'L', 513, 6, "Block2", 0});
    cases.push_back({type, 'U', 513, 7, "NoPivot", 3});
    cases.push_back({type, 'L', 513, 8, "Block2", 1});
}

void AddFp64Cases(std::vector<MatrixCase>& cases, char type)
{
    // Vary order, RHS count and total work independently around the Host thresholds.
    for (int n : {127, 128, 129})
    {
        cases.push_back({type, 'L', n, 97, "Block2", 1});
    }
    for (int nrhs : {7, 8, 9})
    {
        cases.push_back({type, 'U', 384, nrhs, "Swap", 0});
    }
    for (int nrhs : {15, 16, 17})
    {
        cases.push_back({type, 'L', 256, nrhs, "NoPivot", 3});
    }
    // Check both sides of the first and second 32-column batch boundaries.
    for (int nrhs : {31, 32, 33})
    {
        cases.push_back({type, 'U', 193, nrhs, "Block2", 3});
        cases.push_back({type, 'L', 193, nrhs + 32, "Swap", 0});
    }
}

void AddFp64BatchCases(std::vector<MatrixCase>& cases, char type)
{
    // Check the packing threshold and the 32-column batch capacity.
    for (int n : {31, 32, 33, 63, 64, 65})
    {
        cases.push_back({type, 'U', n, 33, "Block2", 0});
    }
    for (int n : {255, 256, 257})
    {
        cases.push_back({type, 'L', n, 33, "Swap", 0});
    }
    // Run two to four full batches, then exercise tails of 16, 7, 8 and 1 columns.
    for (int nrhs : {64, 96, 128})
    {
        cases.push_back({type, 'L', 192, nrhs, "NoPivot", 0});
    }
    cases.push_back({type, 'U', 256, 80, "Block2", 3});
    cases.push_back({type, 'L', 384, 39, "Swap", 1});
    cases.push_back({type, 'L', 384, 40, "Swap", 1});
    cases.push_back({type, 'U', 512, 33, "NoPivot", 0});
    cases.push_back({type, 'U', 512, 71, "Block2", 0});
}

std::vector<MatrixCase> ParallelCases()
{
    std::vector<MatrixCase> cases;
    for (char uplo : {'L', 'U'})
    {
        AddParallelCases(cases, 'S', uplo);
        AddParallelCases(cases, 'C', uplo);
    }
    // Sample both triangles at each large order to bound the LAPACK cost.
    for (int n : {511, 512, 513})
    {
        cases.push_back({'C', 'L', n, 1, "Block2", 1});
        cases.push_back({'S', 'U', n, 31, "Swap", 0});
        cases.push_back({'C', 'U', n, 32, "Block2", 3});
        cases.push_back({'S', 'L', n, 33, "NoPivot", 1});
    }
    for (char uplo : {'L', 'U'})
    {
        AddGroupedRhsCases(cases, 'S', uplo);
        AddSingleRhsCases(cases, 'S', uplo);
        AddGroupedRhsCases(cases, 'C', uplo);
        AddSingleRhsCases(cases, 'C', uplo);
    }
    cases.push_back({'C', 'U', 513, 65, "Swap", 1});
    cases.push_back({'S', 'L', 1023, 2, "Block2", 3});
    cases.push_back({'S', 'U', 1024, 1, "Swap", 1});
    cases.push_back({'C', 'L', 1024, 2, "Block2", 3});
    cases.push_back({'C', 'U', 1025, 1, "Swap", 1});
    cases.push_back({'C', 'L', 1024, 129, "Block2", 2});
    cases.push_back({'C', 'U', 35, 4097, "Swap", 3});
    // Cross the former order limit and exercise the new column packing.
    cases.push_back({'S', 'L', 1025, 3, "Block2", 3});
    cases.push_back({'S', 'U', 1025, 73, "Swap", 3});
    cases.push_back({'S', 'U', 1153, 1, "Block2", 3});
    cases.push_back({'S', 'L', 1536, 2, "Swap", 3});
    cases.push_back({'C', 'L', 1025, 3, "Block2", 3});
    cases.push_back({'C', 'U', 1025, 73, "Swap", 3});
    cases.push_back({'C', 'U', 1153, 1, "Block2", 3});
    cases.push_back({'C', 'L', 1536, 2, "Swap", 3});
    AddFewRhsCases(cases, 'S');
    AddFewRhsCases(cases, 'C');
    AddFp64Cases(cases, 'D');
    AddFp64Cases(cases, 'Z');
    AddFp64BatchCases(cases, 'D');
    AddFp64BatchCases(cases, 'Z');
    // The packed upper triangle exceeds 16 MiB. Check slice offsets with a padded leading dimension.
    cases.push_back({'Z', 'U', 1450, 1, "Swap", 3});
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Parallel, SytrsLapack, ::testing::ValuesIn(ParallelCases()), Name);
