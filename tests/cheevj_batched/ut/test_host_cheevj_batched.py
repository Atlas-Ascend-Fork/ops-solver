# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from common import host_api


def test_cheevj_batched_c_signatures(tmp_path):
    host_api.compile_c_header(
        tmp_path,
        """
aclsolverStatus_t (*query)(aclsolverHandle_t, aclsolverEigMode_t, aclsolverFillMode_t,
                            int, const aclsolverFloatComplex*, int, const float*, int*, aclsolverSyevjInfo_t, int)
    = aclsolverDnCheevjBatched_bufferSize;
aclsolverStatus_t (*solve)(aclsolverHandle_t, aclsolverEigMode_t, aclsolverFillMode_t,
                            int, aclsolverFloatComplex*, int, float*, aclsolverFloatComplex*, int, int*,
                            aclsolverSyevjInfo_t, int) = aclsolverDnCheevjBatched;
""",
    )


def test_cheevj_batched_waves(tmp_path):
    source = tmp_path / "batch.cpp"
    source.write_text(
        """
#include "src/cheevj/arch35/cheevj_tiling_data.h"
#include <cassert>
#include <climits>

int main()
{
    for (int panels : {2, 3, 5, 10, 32, 65})
    {
        for (int count : {1, 2, 11, 29, 57, 257, INT_MAX})
        {
            for (int limit : {1, 7, INT_MAX})
            {
                const int strips = panels * JacobiBatch::CeilDiv(panels * Cheevj::PANEL, Cheevj::VECTOR_WIDTH);
                const auto plan = JacobiBatch::PlanMixedWaves(panels, count, 28, strips, limit);
                assert(plan.full.groups > 0 && plan.full.groups <= std::min(count, limit));
                assert(plan.tail.groups == count % plan.full.groups);
                assert(plan.LaunchBlocks() > 0 && plan.LaunchBlocks() <= 28);
                for (auto wave : {plan.full, plan.tail})
                {
                    if (wave.groups == 0) continue;
                    assert(wave.cube.perGroup >= 1 && wave.vector.perGroup >= 2);
                    assert(wave.vector.perGroup * wave.groups + wave.vector.extraGroups == 2 * wave.Blocks());
                }
            }
        }
    }
}
""",
        encoding="utf-8",
    )
    host_api.run_cpp_probe(tmp_path, ["-I", host_api.ROOT, source])
