#!/usr/bin/env bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
set -euo pipefail
export SOLVER_BUILD="${1:?build directory required}"
shift
# CI invokes custom runners directly, bypassing the CTest registration gate.
arch=$(sed -n 's/^SOLVER_TEST_ARCH:[^=]*=//p' "${SOLVER_BUILD}/CMakeCache.txt")
case "${arch}" in
    arch35) ;;
    arch22|arch20)
        echo "[SKIP] gebrd family tests require arch35, skipping on ${arch}"
        exit 0
        ;;
    *)
        echo "[ERROR] Missing or unknown SOLVER_TEST_ARCH in CMakeCache.txt: ${arch}" >&2
        exit 1
        ;;
esac
export OPENBLAS_NUM_THREADS=1
exec python3 -m pytest -q "$(dirname "$0")/st/check_gebrd.py" "$@"
