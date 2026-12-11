#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Internal helper for run_smoke.sh; do not invoke without the required environment.
set -euo pipefail

: "${SOC_VERSION:?required}" "${DEVICE_ID:?required}" "${PYTHON_BIN:?required}"
: "${SMOKE_TEST_TIMEOUT_SECONDS:?required}"
ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT_PATH}"
BUILD_OPS=$(IFS=,; echo "$*")

# build.sh compiles the complete library but only creates selected test executables.
# Preserve configure warnings to distinguish a declared SoC skip from a broken build.
BUILD_DIR=$(mktemp -d)
trap 'rm -rf "${BUILD_DIR}"' EXIT
TEST_LD_LIBRARY_PATH="${ROOT_PATH}/build"
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    TEST_LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH}"
fi
bash build.sh --soc="${SOC_VERSION}" --ops="${BUILD_OPS}" 2>&1 | tee "${BUILD_DIR}/configure-build.log"

run_bounded() {
    timeout --signal=TERM --kill-after=30s "${SMOKE_TEST_TIMEOUT_SECONDS}s" "$@"
}

for op in "$@"; do
    echo "==== smoke execute: ${op} ===="
    binary="${ROOT_PATH}/build/test/${op}/${op}_test"
    target_dir="${ROOT_PATH}/build/test/${op}/CMakeFiles/${op}_test.dir"
    if [ ! -x "${binary}" ]; then
        # Only a declared SoC gate may explain a missing binary: the message
        # must come with no ${op}_test target in the build tree. Operators
        # that emit the warning unconditionally still build their target, so
        # a missing executable there is a broken build, never a skip.
        soc_lower=$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')
        if [ ! -d "${target_dir}" ] && grep -Eq "${op} tests require .* skipping on ${soc_lower}" "${BUILD_DIR}/configure-build.log"; then
            echo "[INFO] ${op}: declared unsupported on ${SOC_VERSION}, skip."
            continue
        fi
    fi

    # Custom suites can run adapters without a standalone test binary.
    if [ -f "test/${op}/run_tests.sh" ] && { [ -x "${binary}" ] || [ ! -d "${target_dir}" ]; }; then
        run_bounded bash "test/${op}/run_tests.sh" "${ROOT_PATH}/build"
        echo "[PASS] ${op}"
        continue
    fi
    if [ ! -x "${binary}" ]; then
        echo "[ERROR] ${op}: expected test executable is missing: ${binary}" >&2
        exit 1
    fi

    gen_script="test/${op}/data/gen_data.py"
    verify_script="test/${op}/data/verify_result.py"
    case "${op}" in
        sgetrf|sgetri|sgetri_batched|smatinv_batched|sgeqrf|sorgqr|sormqr|xlarft|sgels)
            # Match build.sh: these suites prepare small inputs and verify Device results internally.
            if [ "${op}" = sgetrf ]; then
                subnormal_binary="${ROOT_PATH}/build/test/sgetrf/sgetrf_subnormal_pivot_test"
                if [ ! -x "${subnormal_binary}" ]; then
                    echo "[ERROR] sgetrf: expected test executable is missing: ${subnormal_binary}" >&2
                    exit 1
                fi
                run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" \
                    bash -c '"$1" && "$2"' _ "${binary}" "${subnormal_binary}"
            else
                run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${binary}"
            fi
            ;;
        *)
            if [ ! -f "${gen_script}" ] || [ ! -f "${verify_script}" ]; then
                echo "[INFO] ${op}: data scripts are absent; build-only check, skip execution."
                continue
            elif [ "${op}" = spotrf ]; then
                # A deterministic 16x16 Cholesky sample for the CI self-test.
                run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" bash -c \
                    '"$1" "$2" --n 16 && "$3" "$4" 16 16 && "$1" "$5" --n 16' _ \
                    "${PYTHON_BIN}" "${gen_script}" "${binary}" "${DEVICE_ID}" "${verify_script}"
            else
                # These binaries take device ID first and default to zero when it is omitted.
                device_args=()
                case "${op}" in
                    cgetrf|cgetri|cgetri_batched|cgetrs|cheevj|cmatinv_batched|cpotrf|cpotrf_950|cpotrf_batched|cpotri|cpotrs|cpotrs_batched|sgetrs)
                        device_args=("${DEVICE_ID}")
                        ;;
                esac
                run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" bash -c \
                    '"$1" "$2" && "$3" "${@:5}" && SOLVER_REQUIRE_ALL_GETRS_TRANS=1 "$1" "$4"' _ \
                    "${PYTHON_BIN}" "${gen_script}" "${binary}" "${verify_script}" "${device_args[@]}"
            fi
            ;;
    esac
    echo "[PASS] ${op}"
done
