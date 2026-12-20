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
    # Declared suites (tests/<op>/st/cases.json + st/golden.py) run through the common
    # generator/executor/comparator in tests/common/solver_smoke/runner.py. The
    # runner prints JSONL per case, exits 0 on pass/skip and non-zero otherwise.
    if [ -f "tests/${op}/st/cases.json" ]; then
        if run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${PYTHON_BIN}" \
            tests/common/solver_smoke/runner.py --op "${op}" --build "${ROOT_PATH}/build" \
            --root "${ROOT_PATH}" --device "${DEVICE_ID}" --soc "${SOC_VERSION}"; then
            echo "[PASS] ${op}"
        else
            status=$?
            echo "[ERROR] ${op}: declared smoke suite failed" >&2
            exit "${status}"
        fi
        # sgetri, real batched inverses and real QR keep their device-side boundary
        # self-checks (empty shapes, k=0, bad params and non-zero info) on top of the
        # declared file cases, so run the no-argument basic mode as well.
        case "${op}" in
            sgetri|sgetri_batched|smatinv_batched|sgeqrf|sorgqr|sormqr)
                if [ -x "${ROOT_PATH}/build/tests/${op}/${op}_test" ]; then
                    if run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" \
                        "${ROOT_PATH}/build/tests/${op}/${op}_test"; then
                        echo "[PASS] ${op} (basic functionality and boundaries)"
                    else
                        status=$?
                        echo "[ERROR] ${op}: basic-mode self-check failed" >&2
                        exit "${status}"
                    fi
                fi
                ;;
        esac
        # The complex_qr package runner remains a second execution after every
        # declared file suite, preserving the independent and official coverage.
        case "${op}" in
            cgeqrf|cungqr|cunmqr|ccgels)
                if [ -f "tests/${op}/run_tests.sh" ]; then
                    if run_bounded bash "tests/${op}/run_tests.sh" "${ROOT_PATH}/build"; then
                        echo "[PASS] ${op} (complex_qr package runner)"
                    else
                        status=$?
                        echo "[ERROR] ${op}: complex_qr package runner failed" >&2
                        exit "${status}"
                    fi
                fi
                ;;
        esac
        continue
    fi

    # Complex QR and future custom suites already provide their own small smoke entry.
    if [ -f "tests/${op}/run_tests.sh" ]; then
        run_bounded bash "tests/${op}/run_tests.sh" "${ROOT_PATH}/build"
        echo "[PASS] ${op}"
        continue
    fi

    binary="${ROOT_PATH}/build/tests/${op}/${op}_test"
    if [ ! -x "${binary}" ]; then
        # Only a declared SoC gate may explain a missing binary: the message
        # must come with no ${op}_test target in the build tree. Operators
        # that emit the warning unconditionally still build their target, so
        # a missing executable there is a broken build, never a skip.
        target_dir="${ROOT_PATH}/build/tests/${op}/CMakeFiles/${op}_test.dir"
        soc_lower=$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')
        if [ ! -d "${target_dir}" ] && grep -Eq "${op} tests require .* skipping on ${soc_lower}" "${BUILD_DIR}/configure-build.log"; then
            echo "[INFO] ${op}: declared unsupported on ${SOC_VERSION}, skip."
            continue
        fi
        echo "[ERROR] ${op}: expected test executable is missing: ${binary}" >&2
        exit 1
    fi

    gen_script="tests/${op}/data/gen_data.py"
    verify_script="tests/${op}/data/verify_result.py"
    # Batched inverses and real QR have declared suites now and route through the runner
    # branch above; keep only the remaining basic-mode ops in this legacy fallback.
    case "${op}" in
        sgetrf|xlarft|sgels)
            # Match build.sh: these suites prepare small inputs and verify Device results internally.
            if [ "${op}" = sgetrf ]; then
                subnormal_binary="${ROOT_PATH}/build/tests/sgetrf/sgetrf_subnormal_pivot_test"
                if [ ! -x "${subnormal_binary}" ]; then
                    echo "[ERROR] sgetrf: expected test executable is missing: ${subnormal_binary}" >&2
                    exit 1
                fi
                run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" \
                    bash -c '"$1" "$3" && "$2" "$3"' _ "${binary}" "${subnormal_binary}" "${DEVICE_ID}"
            else
                run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${binary}"
            fi
            ;;
        *)
            if [ ! -f "${gen_script}" ] || [ ! -f "${verify_script}" ]; then
                echo "[INFO] ${op}: data scripts are absent; build-only check, skip execution."
                continue
            else
                # These binaries take device ID first and default to zero when it is omitted.
                # cheevj 已迁入声明式套件（tests/cheevj/st/cases.json），经上方的
                # solver_smoke runner 路由（--device 传入设备号），不再走本数据脚本分支。
                device_args=()
                case "${op}" in
                    cpotrf|cpotrf_batched|cpotri|cpotrs)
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
