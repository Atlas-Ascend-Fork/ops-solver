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

: "${SOC_VERSION:?required}" "${PYTHON_BIN:?required}"
: "${SMOKE_TEST_TIMEOUT_SECONDS:?required}"
DEVICE_ID="${NPU_DEVICE_ID:-${DEVICE_ID:-0}}"
ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT_PATH}"
BUILD_OPS=$(IFS=,; echo "$*")
BUILD_ONLY_OPS=()

# build.sh builds the selected operators, their dependencies and the requested test executables.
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

# Run the test executables of one operator that are built with the C++ conformance test framework
# (tests/common/framework). CMake lists them in build/solver_test_framework_targets.txt as <op>/<target>.
# They validate themselves: exit code 0 is a pass, and any other exit code fails the smoke run.
FRAMEWORK_TARGETS="${ROOT_PATH}/build/solver_test_framework_targets.txt"

framework_has_target() {
    [ -f "${FRAMEWORK_TARGETS}" ] && grep -Eq "^$1[[:space:]]*$" "${FRAMEWORK_TARGETS}"
}

run_framework_tests() {
    local fw_op fw_test fw_entry status
    [ -f "${FRAMEWORK_TARGETS}" ] || return 0
    # 每行是 <算子名>/<程序名>。
    while read -r fw_entry; do
        fw_op="${fw_entry%%/*}"
        fw_test="${fw_entry#*/}"
        if [ -z "${fw_entry}" ] || [ "${fw_op}" != "$1" ] || [ "${fw_test}" = "${fw_entry}" ]; then
            continue
        fi
        if [ ! -x "${ROOT_PATH}/build/tests/${fw_op}/${fw_test}" ]; then
            echo "[ERROR] ${fw_op}: framework test executable is missing: build/tests/${fw_op}/${fw_test}" >&2
            exit 1
        fi
        # </dev/null：循环正在读取清单文件，测试程序不能和循环共用标准输入，否则会读走后面的条目。
        if run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${ROOT_PATH}/build/tests/${fw_op}/${fw_test}" </dev/null; then
            echo "[PASS] ${fw_test}"
        else
            status=$?
            echo "[ERROR] ${fw_op}: ${fw_test} failed (exit=${status}, 124=timeout)" >&2
            exit "${status}"
        fi
    done < "${FRAMEWORK_TARGETS}"
}

for op in "$@"; do
    echo "==== smoke execute: ${op} ===="
    run_framework_tests "${op}"
    # When the operator's main test <op>_test is a framework test, it has just been run; the data-script
    # flow below would otherwise report the same binary as build-only.
    if framework_has_target "${op}/${op}_test"; then
        echo "[PASS] ${op}"
        continue
    fi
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
        # declared file cases, so run basic mode as well. CCgesv does the same for its
        # argument guards, failure paths and large cases.
        case "${op}" in
            sgetri|sgetri_batched|smatinv_batched|sgeqrf|sorgqr|sormqr|ccgesv)
                if [ -x "${ROOT_PATH}/build/tests/${op}/${op}_test" ]; then
                    basic_args=()
                    case "${op}" in
                        sgetri|sgetri_batched|smatinv_batched|ccgesv)
                            if [ "${DEVICE_ID}" != "0" ]; then
                                basic_args=("${DEVICE_ID}")
                            fi
                            ;;
                    esac
                    if run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" \
                        "${ROOT_PATH}/build/tests/${op}/${op}_test" "${basic_args[@]}"; then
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
        sgetrf|xlarft|sgels|syevj)
            # Match build.sh for self-checking executables, including the Host SyevjInfo check.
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
        complex_solver)
            # complex_solver 依赖 aclsolverCgetri（仅 Ascend950/arch35 实现），在其它 SoC
            # 上执行会以 "requires Ascend950" 失败，因此按 SoC 门控跳过。
            cs_soc=$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')
            if [[ "${cs_soc}" != ascend950* ]]; then
                echo "[INFO] complex_solver requires Ascend950 (actual ${SOC_VERSION}), skip."
                continue
            fi
            # complex_solver_test 的 CLI 只接受 --panel-regression 等显式模式（未知参数
            # 会以用法错误非零退出），运行前先校验参数契约：--help 的用法输出须包含
            # --panel-regression；随后显式检查退出码，失败/超时（124）都按原始退出码报错，
            # 不允许静默跳过或假 PASS。用例子集为 1000x100/800x64/1000x40 × 主元开关，
            # 规模可控，仍在单算子冒烟预算（SMOKE_TEST_TIMEOUT_SECONDS）内。
            help_rc=0
            help_output=$(run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${binary}" --help 2>&1) || help_rc=$?
            if [ "${help_rc}" -ne 0 ]; then
                echo "[ERROR] complex_solver: --help preflight failed (exit=${help_rc}, 124=timeout): ${help_output}" >&2
                exit "${help_rc}"
            fi
            case "${help_output}" in
                *--panel-regression*) ;;
                *)
                    echo "[ERROR] complex_solver: test binary does not support --panel-regression" >&2
                    exit 1
                    ;;
            esac
            rc=0
            run_bounded env LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${binary}" --panel-regression || rc=$?
            if [ "${rc}" -ne 0 ]; then
                echo "[ERROR] complex_solver: --panel-regression cases failed (exit=${rc}, 124=timeout)" >&2
                exit "${rc}"
            fi
            ;;
        *)
            if [ ! -f "${gen_script}" ] || [ ! -f "${verify_script}" ]; then
                echo "[WARN] ${op}: data scripts are absent; only the build was checked, case execution is SKIPPED." >&2
                BUILD_ONLY_OPS+=("${op}")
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

if [ "${#BUILD_ONLY_OPS[@]}" -ne 0 ]; then
    # 静默降级为“只编译”会让算子看起来有冒烟覆盖，这里显式汇总，避免被忽略。
    echo "[WARN] operators executed in build-only mode (no case execution): ${BUILD_ONLY_OPS[*]}" >&2
fi
