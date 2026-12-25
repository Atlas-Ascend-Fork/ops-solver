#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

cd -- "${1:?build directory required}"
soc=$(sed -n 's/^SOC_VERSION:[^=]*=//p' CMakeCache.txt)
case "${soc,,}" in
    ascend950*) ;;
    ascend910b*|ascend910_93*|ascend310p*)
        echo "[SKIP] gesvdj_info tests require Ascend950, skipping on ${soc}"
        exit 0
        ;;
    *)
        echo "[ERROR] Missing or unsupported SOC_VERSION in CMakeCache.txt: ${soc}" >&2
        exit 1
        ;;
esac

exec ctest -R '^aclsolverDnGesvdjInfo$' --no-tests=error --output-on-failure
