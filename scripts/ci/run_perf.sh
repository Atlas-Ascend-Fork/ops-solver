#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# 性能模式执行入口（可选流水线 / 本地）。需要已安装 CANN 且已构建测试程序：
#   bash build.sh --soc=ascend950 --ops=<op>
# 用法（运算子可逗号或空格分隔；未知算子直接报错，fail-closed）：
#   bash scripts/ci/run_perf.sh [op ...]
#   PERF_OPS="sgeqrf,xlarft" bash scripts/ci/run_perf.sh
set -euo pipefail

ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT_PATH}"
BUILD_DIR="${ROOT_PATH}/build/tests"
DEVICE_ID=${DEVICE_ID:-0}
PERF_TIMEOUT_SECONDS=${PERF_TIMEOUT_SECONDS:-600}

if [ "$#" -gt 0 ]; then
    RAW_OPS="$*"
else
    RAW_OPS="${PERF_OPS:-sgeqrf xlarft sorgqr sormqr sgels cheevj}"
fi
OPS_STR=$(printf '%s' "${RAW_OPS}" | tr ',\r\n' ' ')
read -r -a OPS <<< "${OPS_STR}"
if [ "${#OPS[@]}" -eq 0 ]; then
    echo "[ERROR] no operators selected" >&2
    exit 2
fi

run_bounded() {
    timeout --signal=TERM --kill-after=30s "${PERF_TIMEOUT_SECONDS}s" "$@"
}

run_op() {
    local op=$1
    local rc=0
    RUN_OP_RESULT=fail
    case "${op}" in
        cheevj)
            # cheevj_benchmark <device> <n> <jobz> <uplo> <warmup> <repeat>
            run_bounded "${PYTHON:-python3}" tests/cheevj/st/golden.py 1024 V L 42 random_hermitian &&
                run_bounded "${BUILD_DIR}/cheevj/cheevj_benchmark" "${DEVICE_ID}" 1024 V L 10 30
            ;;
        sgeqrf|sorgqr|sormqr|sgels)
            local manifest="${BUILD_DIR}/${op}/data/${op}_cases.txt"
            if [ ! -s "${manifest}" ]; then
                echo "[ERROR] ${op}: missing or empty case list: ${manifest}" >&2
                return 1
            fi
            run_bounded "${BUILD_DIR}/${op}/${op}_test" perfsweep "${manifest}"
            ;;
        xlarft)
            run_bounded "${BUILD_DIR}/xlarft/xlarft_test" perf
            ;;
        cholesky)
            # cholesky 的 native benchmark 依赖配置文件；默认不启用，按 tests/cholesky/README.md 手工执行。
            echo "[SKIP] cholesky: native benchmark 需配置，见 tests/cholesky/README.md" >&2
            RUN_OP_RESULT=skip
            return 0
            ;;
        *)
            echo "[ERROR] ${op}: 未定义性能入口（可在 scripts/ci/run_perf.sh 中补充）" >&2
            return 1
            ;;
    esac
    rc=$?
    if [ "${rc}" -ne 0 ]; then
        # 显式返回被测命令的退出码（124=超时），避免调用侧的 if 条件吞掉失败。
        echo "[FAIL] perf ${op} (rc=${rc})" >&2
        return "${rc}"
    fi
    RUN_OP_RESULT=pass
    echo "[PASS] perf ${op}"
}

failed=()
skipped=()
executed=()
for op in "${OPS[@]}"; do
    echo "==== perf: ${op} ===="
    if run_op "${op}"; then
        case "${RUN_OP_RESULT}" in
            pass)
                executed+=("${op}")
                ;;
            skip)
                skipped+=("${op}")
                ;;
            *)
                failed+=("${op}")
                ;;
        esac
    else
        failed+=("${op}")
    fi
done

if [ "${#failed[@]}" -ne 0 ]; then
    echo "[ERROR] perf failed: ${failed[*]}" >&2
    if [ "${#executed[@]}" -ne 0 ]; then
        echo "[INFO] perf executed: ${executed[*]}" >&2
    fi
    if [ "${#skipped[@]}" -ne 0 ]; then
        echo "[SKIP] perf skipped: ${skipped[*]}" >&2
    fi
    exit 1
fi
if [ "${#executed[@]}" -eq 0 ]; then
    echo "[ERROR] perf suite: no benchmarks executed (skipped: ${skipped[*]})" >&2
    exit 2
fi
if [ "${#skipped[@]}" -ne 0 ]; then
    echo "[PASS] perf suite: executed: ${executed[*]}; skipped: ${skipped[*]}"
else
    echo "[PASS] perf suite: ${executed[*]}"
fi
