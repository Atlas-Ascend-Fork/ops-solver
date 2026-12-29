/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

std::vector<Case> SmokeCases()
{
    return {
        {'L', 1, 0, "Diagonal", 41}, {'U', 2, 2, "Random", 42}, {'L', 7, 3, "Random", 43}, {'U', 33, 0, "Random", 44}};
}

void AppendOrder(std::vector<Case>& cases, int n, int& seed)
{
    for (char uplo : {'L', 'U'})
    {
        for (int pad : {0, 5})
        {
            for (auto variant : {"Random", "Diagonal", "Tridiagonal", "Small", "Large"})
            {
                cases.push_back({uplo, n, pad, variant, ++seed});
            }
        }
    }
}

std::vector<Case> BoundaryCases()
{
    std::vector<Case> cases;
    int seed = 950;
    for (int n : {1, 2, 3, 15, 16, 17, 31, 32, 33, 64, 65, 128})
    {
        AppendOrder(cases, n, seed);
    }
    cases.push_back({'L', 257, 0, "Random", ++seed});
    cases.push_back({'U', 257, 7, "Random", ++seed});

    // Keep earlier seeds stable. Exercise aligned strides and the tails of warp reductions.
    for (int n : {4, 5, 7, 8, 9, 18, 34, 47, 48, 49, 63, 66, 127, 129})
    {
        AppendOrder(cases, n, seed);
    }
    // The widest reflector has 513 entries, requiring another pass by a 512-thread block.
    cases.push_back({'L', 514, 0, "Random", ++seed});
    cases.push_back({'U', 514, 5, "Random", ++seed});
    return cases;
}

std::vector<Case> ParallelCases()
{
    std::vector<Case> cases;
    int seed = 2000;
    for (char uplo : {'L', 'U'})
    {
        // The widest reflector spans n - 1 rows. Include partial panels and padded column strides.
        for (int n : {63, 64, 65, 66, 80, 81, 82, 127, 128, 129, 130, 289, 290, 305, 306})
        {
            cases.push_back({uplo, n, 3, "Random", ++seed});
        }
        cases.push_back({uplo, 130, 7, "Mixed", ++seed});
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(L0, SorgtrLapack, ::testing::ValuesIn(SmokeCases()), Name);
INSTANTIATE_TEST_SUITE_P(L1, SorgtrLapack, ::testing::ValuesIn(BoundaryCases()), Name);
INSTANTIATE_TEST_SUITE_P(Parallel, SorgtrLapack, ::testing::ValuesIn(ParallelCases()), Name);
