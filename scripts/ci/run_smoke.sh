#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Select PR-related operator tests, build once, then run each with an execution deadline.
set -euo pipefail

ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
if [ "$#" -eq 1 ] && [ "$1" != all ] && [ -f "$1" ]; then
    set -- "$(realpath -- "$1")"
fi
cd "${ROOT_PATH}"
PYTHON_BIN=${PYTHON:-python3}
SOC_VERSION=${SOC_VERSION:-ascend910b}
DEVICE_ID=${DEVICE_ID:-0}
SMOKE_TIMEOUT_SECONDS=${SMOKE_TIMEOUT_SECONDS:-2340}
SMOKE_TEST_TIMEOUT_SECONDS=${SMOKE_TEST_TIMEOUT_SECONDS:-240}
declare -a SELECTED_OPS=()

# test 内建只支持 64 位整数：对超长数字串直接做 -lt 比较会返回 2，在 if 中表现为
# "条件不成立"，脚本会静默穿过校验继续执行。这里先裁掉前导零，再按位数与字典序
# 比较上界，最后才进入整数比较，保证任何非法取值都以退出码 2 结束。
SMOKE_TIMEOUT_MAX=2147483647
for name in SMOKE_TIMEOUT_SECONDS SMOKE_TEST_TIMEOUT_SECONDS; do
    value=${!name}
    case "${value}" in
        ''|*[!0-9]*)
            echo "[ERROR] ${name} must be a positive integer" >&2
            exit 2
            ;;
    esac
    normalized=${value#"${value%%[!0]*}"}
    if [ -z "${normalized}" ]; then
        normalized=0
    fi
    # 位数先卡住 18 位：保证下一步的算术展开不会越过 64 位整数上限，再用 10# 显式
    # 按十进制求值（前导零已裁掉，避免被当作八进制）。
    if [ ${#normalized} -gt 18 ] ||
        [ $((10#${normalized})) -gt "${SMOKE_TIMEOUT_MAX}" ]; then
        echo "[ERROR] ${name} must be a positive integer no greater than ${SMOKE_TIMEOUT_MAX}" >&2
        exit 2
    fi
    if [ "${normalized}" -lt 1 ]; then
        echo "[ERROR] ${name} must be a positive integer" >&2
        exit 2
    fi
done

if [ $# -eq 0 ] || { [ $# -eq 1 ] && [ "$1" = all ]; }; then
    all_ops=$("${PYTHON_BIN}" -c \
        'from pathlib import Path; print("\n".join(sorted(p.parent.name for p in Path("tests").glob("*/CMakeLists.txt") if p.parent.name not in {"common", "utils"})))') || exit $?
    # Python writes CRLF line endings on Windows; strip them for uniform parsing.
    all_ops=${all_ops//$'\r'/}
    if [ -n "${all_ops}" ]; then
        mapfile -t SELECTED_OPS <<< "${all_ops}"
    fi
    reason=all
elif [ $# -eq 1 ] && [ -f "$1" ]; then
    filelist=$(realpath "$1")
    if ! grep -q '[^[:space:]]' "${filelist}"; then
        echo "[ERROR] PR changed-file list is empty: ${filelist}" >&2
        exit 2
    fi
    selection=$("${PYTHON_BIN}" scripts/ci/select_ops.py "${filelist}") || exit $?
    selection=${selection//$'\r'/}
    mapfile -t selection <<< "${selection}"
    reason=${selection[0]#reason=}
    IFS=',' read -r -a SELECTED_OPS <<< "${selection[1]#ops=}"
    if [ -z "${SELECTED_OPS[0]:-}" ]; then
        SELECTED_OPS=()
    fi
else
    reason=selected
    SELECTED_OPS=("$@")
fi

if [ ${#SELECTED_OPS[@]} -eq 0 ]; then
    if [ "${reason}" = none ]; then
        echo "[INFO] No device smoke test is needed for these changes (reason=none)."
        exit 0
    fi
    echo "[ERROR] Smoke selection produced no operator (reason=${reason}); refusing to report success" >&2
    exit 2
fi
for op in "${SELECTED_OPS[@]}"; do
    if [ ! -f "tests/${op}/CMakeLists.txt" ]; then
        echo "[ERROR] Unknown operator '${op}': tests/${op}/CMakeLists.txt not found" >&2
        exit 2
    fi
done
BUILD_OPS=$(IFS=,; echo "${SELECTED_OPS[*]}")
export NPU_DEVICE_ID="${DEVICE_ID}"
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-2}
export ASCEND_SLOG_PRINT_TO_STDOUT=${ASCEND_SLOG_PRINT_TO_STDOUT:-0}

echo "==== ops-solver smoke: reason=${reason}, ops=${BUILD_OPS}, soc=${SOC_VERSION}, device=${DEVICE_ID} ===="
echo "==== total deadline=${SMOKE_TIMEOUT_SECONDS}s, per-operator execution deadline=${SMOKE_TEST_TIMEOUT_SECONDS}s ===="

set +e
SOC_VERSION="${SOC_VERSION}" DEVICE_ID="${DEVICE_ID}" PYTHON_BIN="${PYTHON_BIN}" \
    SMOKE_TEST_TIMEOUT_SECONDS="${SMOKE_TEST_TIMEOUT_SECONDS}" \
    timeout --signal=TERM --kill-after=30s "${SMOKE_TIMEOUT_SECONDS}s" \
    bash scripts/ci/smoke_suite.sh "${SELECTED_OPS[@]}"
status=$?
set -e
if [ "${status}" -eq 124 ] || [ "${status}" -eq 137 ]; then
    echo "[ERROR] Smoke exceeded ${SMOKE_TIMEOUT_SECONDS}s or an operator exceeded ${SMOKE_TEST_TIMEOUT_SECONDS}s" >&2
elif [ "${status}" -ne 0 ]; then
    echo "[ERROR] Smoke failed with exit code ${status}" >&2
fi
exit "${status}"
