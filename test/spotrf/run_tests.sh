#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Deterministic CI smoke entry for spotrf: run the same 16 x 16 sample in both
# uplo modes so the L and U factor layouts are covered by one operator.
set -euo pipefail

test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_dir=$(cd -- "${1:?Usage: run_tests.sh BUILD_DIR}" && pwd)
repo_root=$(cd -- "${test_dir}/../.." && pwd)
device=${NPU_DEVICE_ID:-0}
python_bin=${PYTHON:-python3}
binary="${build_dir}/test/spotrf/spotrf_test"
# 两种 uplo 共用一个单算子执行预算。
deadline=${SMOKE_TEST_TIMEOUT_SECONDS:-240}

if [ ! -x "${binary}" ]; then
    echo "[ERROR] spotrf: expected test executable is missing: ${binary}" >&2
    exit 1
fi

# LD_LIBRARY_PATH 未设置时不追加空项：加载器把空项解释为当前目录，可能从调用方目录加载同名库
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    export LD_LIBRARY_PATH="${build_dir}:${LD_LIBRARY_PATH}"
else
    export LD_LIBRARY_PATH="${build_dir}"
fi

# 生成、执行、校验成对出现：任一环节失败即终止，避免用旧数据误判通过。
# spotrf_test 用 ./test/spotrf/data/... 相对 CWD 读写（见 README 运行前提），
# 因此三条命令统一在仓库根目录执行；build_dir 已在入口转成绝对路径。
cd -- "${repo_root}"
timeout --signal=TERM --kill-after=30s "${deadline}s" bash -e -c '
    python_bin=$1
    data_dir=$2
    binary=$3
    device=$4
    for uplo in L U; do
        echo "==== spotrf smoke: 16 x 16, uplo=${uplo} ===="
        "${python_bin}" "${data_dir}/gen_data.py" --n 16 --uplo "${uplo}"
        "${binary}" "${device}" 16 16 "${uplo}"
        "${python_bin}" "${data_dir}/verify_result.py" --n 16 --uplo "${uplo}"
    done
' _ "${python_bin}" "${test_dir}/data" "${binary}" "${device}"
echo "[PASS] spotrf (uplo=L and uplo=U)"
