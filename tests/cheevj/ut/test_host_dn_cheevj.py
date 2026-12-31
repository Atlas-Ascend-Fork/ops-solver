# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from common import host_api


def test_cheevj_c_signatures(tmp_path):
    host_api.compile_c_header(
        tmp_path,
        """
aclsolverStatus_t (*query)(aclsolverHandle_t, aclsolverEigMode_t, aclsolverFillMode_t,
                            int, const aclsolverFloatComplex*, int, const float*, int*, aclsolverSyevjInfo_t)
    = aclsolverDnCheevj_bufferSize;
aclsolverStatus_t (*solve)(aclsolverHandle_t, aclsolverEigMode_t, aclsolverFillMode_t,
                            int, aclsolverFloatComplex*, int, float*, aclsolverFloatComplex*, int, int*,
                            aclsolverSyevjInfo_t) = aclsolverDnCheevj;
""",
    )
