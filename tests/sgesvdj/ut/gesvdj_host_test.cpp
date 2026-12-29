/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
 * an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations under the License.
 */

// Host arithmetic only. No ACL initialization or device allocation.
#include "sgesvdj/arch35/gesvdj_host.h"
#include <limits>

static int CheckPlans()
{
    using namespace GesvdjHost;
    constexpr auto vectors = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto values = ACLSOLVER_EIG_MODE_NOVECTOR;
    constexpr int limit = std::numeric_limits<int>::max();
    Plan plan;
    if (!MakePlan(vectors, 1, 3, 5, 1, false, plan) || !plan.swapped || plan.uCols != 3 || plan.vCols != 3 ||
        plan.rightOffset != 15 || plan.controlOffset != 24 || plan.total != 26)
    {
        return 1;
    }
    if (!MakePlan(values, 0, 1, limit - 2, 1, false, plan) || plan.total != limit ||
        MakePlan(values, 0, 1, limit - 1, 1, false, plan))
    {
        return 2;
    }
    if (!MakePlan(vectors, 0, 32, 32, limit / 2, true, plan) ||
        MakePlan(vectors, 0, 32, 32, limit / 2 + 1, true, plan))
    {
        return 3;
    }
    if (!MakePlan(values, 0, 8, 4, 513, true, plan) || plan.total != 1026 ||
        !MakePlan(vectors, 0, 32, 32, 1, true, plan) || plan.total != 2 ||
        !MakePlan(vectors, 0, 0, 32, 3, true, plan) || plan.total != 3)
    {
        return 6;
    }
    return 0;
}
int main()
{
    using namespace GesvdjHost;
    constexpr int limit = std::numeric_limits<int>::max();
    const int status = CheckPlans();
    if (status != 0)
    {
        return status;
    }
    uint64_t bytes = 1;
    if (!MatrixBytes(limit, limit, 0, 8, bytes) || bytes != 0 || MatrixBytes(limit, limit, limit, 8, bytes) ||
        CheckedBytes(std::numeric_limits<uint64_t>::max(), 8, bytes) || !MatrixBytes(5, 3, 2, 8, bytes) || bytes != 240)
    {
        return 4;
    }
    char storage[16]{};
    if (Overlap(storage, 0, storage, 4) || Overlap(storage, 8, storage + 8, 8) ||
        !Overlap(storage + 7, 8, storage, 8) || !Overlap(storage, 8, storage + 7, 8))
    {
        return 5;
    }
    return 0;
}
