# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from common import host_api


def test_ssyevj_batched_c_signatures(tmp_path):
    host_api.compile_c_header(
        tmp_path,
        """
aclsolverStatus_t (*query)(aclsolverHandle_t, aclsolverEigMode_t, aclsolverFillMode_t,
                            int, const float*, int, const float*, int*, aclsolverSyevjInfo_t, int)
    = aclsolverDnSsyevjBatched_bufferSize;
aclsolverStatus_t (*solve)(aclsolverHandle_t, aclsolverEigMode_t, aclsolverFillMode_t,
                            int, float*, int, float*, float*, int, int*, aclsolverSyevjInfo_t, int)
    = aclsolverDnSsyevjBatched;
""",
    )


def test_ssyevj_batched_mixed_waves(tmp_path):
    source = tmp_path / "waves.cpp"
    source.write_text(
        """
#include "src/syevj/arch35/ssyevj_tiling_data.h"
#include <climits>
using namespace Syevj;

constexpr auto empty = DivideCounts(7, 0);
static_assert(empty.quot == 0 && empty.rem == 0);
static_assert(CeilDiv(7, 2) == 4 && CeilDiv(6, 2) == 3);
static_assert(CeilDiv(7, 0) == 0 && CeilDiv(0, 0) == 0);
static_assert(CeilDiv(7, -1) == 0 && CeilDiv(-1, 2) == 0);
static_assert(CeilDiv(INT_MAX, 2) == INT_MAX / 2 + 1);
static_assert(PlanWave(0, 28, 4).Blocks() == 0);
static_assert(PlanWave(-1, 28, 4).groups == 0);
static_assert(PlanMixedWaves(0, 12, 28, true, 12).LaunchBlocks() == 0);
static_assert(PlanMixedWaves(10, 0, 28, true, 12).LaunchBlocks() == 0);
static_assert(PlanMixedWaves(10, 12, 28, true, 0).LaunchBlocks() == 0);

constexpr auto plan = PlanMixedWaves(320 / PANEL, 12, 28, true, 12);
static_assert(plan.LaunchBlocks() == 28 && plan.full.groups == 4 && plan.tail.groups == 0);
static_assert(plan.full.cube.perGroup == 7 && plan.full.vector.perGroup == 14);
static_assert(PlanMixedWaves(320 / PANEL, 12, 28, false, 12).full.groups == 4);

// Eleven matrices with five panels each fit in 56 AIVs, even with only 28 AICs.
constexpr auto uneven = PlanMixedWaves(5, 11, 28, true, 11);
static_assert(uneven.full.groups == 11 && uneven.tail.groups == 0);
static_assert(uneven.full.cube.perGroup == 2 && uneven.full.cube.extraGroups == 6);
static_assert(uneven.full.vector.perGroup == 5 && uneven.full.vector.extraGroups == 1);

constexpr auto tail = PlanMixedWaves(16, 16, 28, true, 16);
static_assert(tail.full.groups == 14 && tail.tail.groups == 2 && tail.tail.cube.perGroup == 14);
constexpr auto capped = PlanMixedWaves(3, 57, 28, true, 57);
static_assert(capped.LaunchBlocks() == 28 && capped.tail.groups == 1 && capped.tail.Blocks() == 9);
static_assert(PlanMixedWaves(14, 7, 28, true, 7).full.groups == 4);
static_assert(PlanMixedWaves(2, 1, 28, true, 1).LaunchBlocks() == 4);
static_assert(PlanMixedWaves(64, 7, 28, true, 7).full.groups == 1);
static_assert(PlanMixedWaves(3, 2147483647, 28, true, 6).full.groups <= 6);
static_assert(PlanMixedWaves(10, 1, 0, true, 1).LaunchBlocks() == 0);

int main() {}
""",
        encoding="utf-8",
    )
    host_api.run_cpp_probe(tmp_path, ["-I", host_api.ROOT, source])
