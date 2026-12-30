#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Share PR selection and test dependencies between the compile gate and device smoke.
set -euo pipefail

ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
compile_only=false
selection_args=()
if [[ "${1:-}" == --compile-only ]]; then
    if [[ $# != 2 || "$2" == all || ! -f "$2" ]]; then
        echo "[ERROR] Usage: run_smoke.sh --compile-only <PR changed-file list>" >&2
        exit 2
    fi
    shift
    compile_only=true
    selection_args+=(--changed-only)
fi
if [ "$#" -eq 1 ] && [ "$1" != all ] && [ -f "$1" ]; then
    set -- "$(realpath -- "$1")"
fi
PYTHON_BIN=${PYTHON:-python3}
# Resolve relative interpreter paths from the caller before switching to the repo root.
case "$PYTHON_BIN" in
    /*|[a-zA-Z]:/*) ;;
    */*) PYTHON_BIN="$PWD/$PYTHON_BIN" ;;
esac
cd "${ROOT_PATH}"
SOC_VERSION=${SOC_VERSION:-ascend910b}
# Preserve an explicitly empty value so it reaches the validation below. Bash's
# `:-` form would replace an empty DEVICE_ID with 0 and bypass the check.
DEVICE_ID=${NPU_DEVICE_ID-${DEVICE_ID-0}}
case "${DEVICE_ID}" in
    ''|*[!0-9]*)
        echo "[ERROR] DEVICE_ID/NPU_DEVICE_ID must be a non-negative decimal integer" >&2
        exit 2
        ;;
esac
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
    selection=$("${PYTHON_BIN}" scripts/ci/select_ops.py "${filelist}" "${selection_args[@]}") || exit $?
    selection=${selection//$'\r'/}
    mapfile -t selection <<< "${selection}"
    reason=${selection[0]#reason=}
    IFS=',' read -r -a SELECTED_OPS <<< "${selection[1]#ops=}"
    if [ -z "${SELECTED_OPS[0]:-}" ]; then
        SELECTED_OPS=()
    fi
else
    reason=selected
    # Keep the first occurrence when several explicit selections overlap.
    SELECTED_OPS=("$1")
    shift
    for op in "$@"; do
        duplicate=false
        for existing in "${SELECTED_OPS[@]}"; do
            if [ "$existing" = "$op" ]; then
                duplicate=true
                break
            fi
        done
        if [ "$duplicate" = false ]; then
            SELECTED_OPS+=("$op")
        fi
    done
fi

if [ ${#SELECTED_OPS[@]} -eq 0 ]; then
    if [ "${reason}" = none ]; then
        if "${compile_only}"; then
            echo "[INFO] No operator changes to compile for ${SOC_VERSION}."
            exit 0
        fi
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
# 判断系统是否登记了名称匹配正则 $1 的共享库。先把 ldconfig 的输出整体读入再匹配：在 pipefail 下，
# `ldconfig -p | grep -q` 中的 grep 匹配后立即退出，可能让 ldconfig 收到 SIGPIPE 并返回 141，
# 结果被误判为"库不存在"。ldconfig 不存在或调用失败时视为未登记。
has_shared_library() {
    local libraries
    libraries=$(ldconfig -p 2>/dev/null || true)
    [[ "${libraries}" =~ $1 ]]
}

# GoogleTest 既可以是已编译的库，也可以是 /usr/src/googletest 下的源码
# （tests/common/framework/framework.cmake 找不到库时会从源码现场编译）。
has_gtest() {
    has_shared_library "libgtest\.so[[:space:]]" || compgen -G "/usr/lib*/libgtest.a" >/dev/null ||
        compgen -G "/usr/lib/*/libgtest.a" >/dev/null || [ -f /usr/src/googletest/CMakeLists.txt ]
}

# 使用 C++ 一致性测试基础库的测试以系统 LAPACK 为参考实现，并用 GoogleTest 组织用例；判断依据是
# 测试目录的 CMakeLists.txt 引入了 framework.cmake。这些测试目前只在 Ascend 950 上构建，其他 SoC 下
# 测试目录在 CMake 配置阶段跳过，不需要这两个依赖。镜像未预装时在此安装；安装失败不在这里报错，
# 由 CMake 查找依赖时给出明确的错误信息。
uses_test_framework=false
for op in "${SELECTED_OPS[@]}"; do
    if grep -q "framework.cmake" "tests/${op}/CMakeLists.txt"; then
        uses_test_framework=true
    fi
done
if [[ "${SOC_VERSION,,}" == ascend950* ]] && "${uses_test_framework}" &&
    { ! has_shared_library "liblapack\.so[[:space:]]" || ! has_gtest; }; then
    apt-get install -y libblas-dev liblapack-dev libgtest-dev ||
        echo "[WARN] Failed to install LAPACK/GoogleTest; CMake will report the missing dependency" >&2
fi
BUILD_OPS=$(IFS=,; echo "${SELECTED_OPS[*]}")
if "${compile_only}"; then
    # Each build.sh invocation starts with a clean build tree. Linking each
    # suite alone catches missing dependencies hidden by another operator.
    for op in "${SELECTED_OPS[@]}"; do
        echo "==== compile operator: soc=${SOC_VERSION}, ops=${op} ===="
        bash build.sh --soc="${SOC_VERSION}" --ops="${op}"
    done
    # Also exercise CMake targets shared across test directories.
    if (( ${#SELECTED_OPS[@]} > 1 )); then
        echo "==== compile together: soc=${SOC_VERSION}, ops=${BUILD_OPS} ===="
        bash build.sh --soc="${SOC_VERSION}" --ops="${BUILD_OPS}"
    fi
    exit 0
fi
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
