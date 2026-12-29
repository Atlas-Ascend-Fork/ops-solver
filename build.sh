#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

set -e

BUILD_OPS=""
OPS_EXPLICIT=FALSE
RUN_TEST=OFF
ENABLE_PACKAGE=FALSE

BASE_PATH=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export BASE_PATH
export BUILD_PATH="${BASE_PATH}/build"
export BUILD_OUT_PATH="${BASE_PATH}/build_out"
CANN_3RD_LIB_PATH="${BUILD_PATH}/third_party"
# 构建目录使用基于仓库根的绝对路径，避免误删/误建调用方当前目录下的同名 build 目录
BUILD_DIR="${BUILD_PATH}"

ARCH_INFO=$(uname -m)

# 分隔线和错误打印函数（参考 ops-blas build.sh）
dotted_line="----------------------------------------------------------------"
print_error() {
  echo
  echo $dotted_line
  local msg="$1"
  echo -e "\033[31m[ERROR] ${msg}\033[0m"
  echo $dotted_line
  echo
}

# 支持的 SOC 版本
# 按字符串长度从长到短排序，避免前缀匹配时出错
SUPPORT_COMPUTE_UNIT_SHORT=("ascend910_93" "ascend910b" "ascend950" "ascend310p")
SUPPORT_COMPUTE_UNIT_SHORT=($(printf '%s\n' "${SUPPORT_COMPUTE_UNIT_SHORT[@]}" | awk '{print length($0) " " $0}' | sort -rn | cut -d ' ' -f2-))

# ==========================
# 解析参数
# ==========================
# 参数解析先于 CANN 环境检查（issue #929）：未配置 CANN 环境时非法参数
# 与 usage 提示仍可达，不先被环境报错拦截
for arg in "$@"; do
    case $arg in
        --ops=*)
            BUILD_OPS="${arg#*=}"
            OPS_EXPLICIT=TRUE
            ;;
        --run)
            RUN_TEST=ON
            ;;
        --soc=*)
            SOC_VERSION="${arg#*=}"
            SOC_EXPLICIT=TRUE
            ;;
        --pkg)
            ENABLE_PACKAGE=TRUE
            ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage:"
            echo "  bash build.sh --soc=<芯片版本>                              # 只编译库（<芯片版本> 替换为实际机型，如 ascend910b / ascend910_93 / ascend950）"
            echo "  bash build.sh --soc=<芯片版本> --ops=cmatinv_batched        # 编译指定算子、依赖及其测试"
            echo "  bash build.sh --soc=<芯片版本> --ops=op1,op2                # 编译多个算子、依赖及其测试（逗号分隔）"
            echo "  bash build.sh --soc=<芯片版本> --run                        # 编译并运行全部 test"
            echo "  --soc=<芯片版本>                                            # 目标芯片（ascend910b / ascend910_93 / ascend950 / ascend310p）；未指定时默认 ascend910b，与实际机型不符会编出错误目标包"
            echo "  bash build.sh --soc=<芯片版本> --ops=cmatinv_batched --run  # 编译并运行指定算子测试"
            echo "  bash build.sh --soc=<芯片版本> --pkg                        # 编译并打包 run 包"
            echo "  bash build.sh --pkg --soc=ascend950                         # 打包指定 SOC 的 run 包（示例）"
            echo "  --ops 同时筛选库、测试和 run 包，自动包含所需依赖。省略 --ops 时编译当前 SOC 的完整库。"
            exit 1
            ;;
    esac
done

# ==========================
# 环境检查（Ascend/CANN）
# ==========================
ASCEND_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME}}"
if [ -z "${ASCEND_HOME}" ]; then
    echo "Error: Ascend/CANN environment is not configured."
    echo "Please source the environment script for your CANN installation. For CANN 9.0 default paths:"
    echo "  source /usr/local/Ascend/cann/set_env.sh"
    echo "  or source \${HOME}/Ascend/cann/set_env.sh"
    exit 1
fi
# 确保后续使用的 ASCEND_HOME_PATH 有值
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${ASCEND_HOME}}"
# test 使用变量
export LINUX_INCLUDE_PATH="${ASCEND_HOME_PATH}/${ARCH_INFO}-linux/include"
export EAGER_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64"

# 校验脚本位于有效的仓库根目录（存在 CMakeLists.txt），后续构建/清理仅作用于该仓库
if [ ! -f "${BASE_PATH}/CMakeLists.txt" ]; then
    print_error "CMakeLists.txt not found under ${BASE_PATH}; build.sh must be invoked from a valid ops-solver repository."
    exit 1
fi


if [ "${SOC_EXPLICIT:-FALSE}" == "TRUE" ] && [ -z "${SOC_VERSION}" ]; then
    print_error "Invalid --soc value: expected a non-empty SoC version."
    exit 1
fi

# 规范化并去重 --ops 列表：去除空项、保留首次出现顺序，非法空列表在清理 build/ 前退出
if [ "${OPS_EXPLICIT}" == "TRUE" ]; then
    # read consumes one line only. Never silently drop the rest of a selection.
    if [[ "${BUILD_OPS}" == *$'\n'* || "${BUILD_OPS}" == *$'\r'* ]]; then
        print_error "Invalid --ops value: expected a single comma-separated line."
        exit 1
    fi
    IFS=',' read -ra _RAW_OPS <<< "${BUILD_OPS}"
    _UNIQUE_OPS=()
    for _op in "${_RAW_OPS[@]}"; do
        [ -n "${_op}" ] || continue
        _seen=0
        for _existing in "${_UNIQUE_OPS[@]}"; do
            if [ "${_existing}" == "${_op}" ]; then
                _seen=1
                break
            fi
        done
        if [ "${_seen}" -eq 0 ]; then
            _UNIQUE_OPS+=("${_op}")
        fi
    done
    if [ ${#_UNIQUE_OPS[@]} -eq 0 ]; then
        print_error "Invalid --ops value '${BUILD_OPS}': expected at least one operator name."
        exit 1
    fi
    for _op in "${_UNIQUE_OPS[@]}"; do
        if [[ "${_op}" == "." || "${_op}" == ".." || "${_op}" == */* ]]; then
            print_error "Invalid operator name: ${_op}"
            exit 1
        fi
        if [ ! -f "${BASE_PATH}/tests/${_op}/CMakeLists.txt" ]; then
            print_error "TEST directory not found: ${_op}"
            exit 1
        fi
    done
    BUILD_OPS=$(IFS=','; echo "${_UNIQUE_OPS[*]}")
fi

# 校验 --run 和 --pkg 不能同时使用
if [ "${RUN_TEST}" == "ON" ] && [ "${ENABLE_PACKAGE}" == "TRUE" ]; then
  print_error "--run cannot be used with --pkg"
  exit 1
fi

# --run 且未指定 --ops：默认包含 tests 下所有含 CMakeLists.txt 的算子子目录
if [ "${RUN_TEST}" == "ON" ] && [ -z "${BUILD_OPS}" ]; then
    TEST_OP_LIST=()
    shopt -s nullglob
    for d in "${BASE_PATH}/tests"/*/; do
        [ -d "$d" ] || continue
        name=$(basename "$d")
        if [ -f "${d}/CMakeLists.txt" ]; then
            TEST_OP_LIST+=("$name")
        fi
    done
    shopt -u nullglob
    if [ ${#TEST_OP_LIST[@]} -eq 0 ]; then
        print_error "No tests found under tests/ (expected tests/<op>/CMakeLists.txt)"
        exit 1
    fi
    BUILD_OPS=$(printf '%s\n' "${TEST_OP_LIST[@]}" | sort | paste -sd, -)
fi

echo "BUILD_OPS=${BUILD_OPS}, RUN_TEST=${RUN_TEST}, ENABLE_PACKAGE=${ENABLE_PACKAGE}"

# ==========================
# 构建
# ==========================
# 切换到仓库根目录：无论调用方 cwd 在哪里，后续构建/测试/数据清理均在仓库内执行
# （test 的数据生成/校验脚本与测试二进制均按 ./tests/... 相对路径读写）
cd "${BASE_PATH}"

# 默认 SOC_VERSION，ASCEND_CANN_PACKAGE_PATH 使用环境变量
if [ -z "${SOC_VERSION}" ]; then
    SOC_VERSION="ascend910b"
    echo "[WARNING] --soc 未指定，将按默认 ${SOC_VERSION} 编译；Atlas A3（910C）请显式指定 --soc=ascend910_93，Atlas A2（910B）用 ascend910b，950 用 ascend950；可用 'npu-smi info' 确认芯片型号，取值说明见 docs/QUICKSTART.md"
fi

# 校验 SOC 是否在支持列表中（前缀匹配）
soc_lower=$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')
matched=""
for support_unit in "${SUPPORT_COMPUTE_UNIT_SHORT[@]}"; do
    if [[ "${soc_lower}" == "${support_unit}"* ]]; then
        matched="${support_unit}"
        break
    fi
done
if [ -z "${matched}" ]; then
    echo "Error: The soc [${SOC_VERSION}] is not supported."
    echo "Supported SOC: ${SUPPORT_COMPUTE_UNIT_SHORT[*]}"
    echo "Hint: 可用 'npu-smi info' 查看芯片型号，--soc 取值说明见 docs/QUICKSTART.md"
    exit 1
fi

# 防御性校验：待清理的构建目录必须位于仓库内，避免误删仓库外同名目录
if [[ "${BUILD_DIR}" != "${BASE_PATH}"/* ]]; then
    print_error "Refuse to remove build directory outside the repository: ${BUILD_DIR}"
    exit 1
fi
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

CMAKE_OPTIONS=("-DSOC_VERSION=${SOC_VERSION}" "-DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME}")

# 帮助 find_package(ASC) 定位配置文件：CANN 8.x/9.x 把 asc-config.cmake 直接放在 lib64/cmake 下
# （无 ASC/ 子目录），旧布局为 ASC/ASCConfig.cmake 或 ASC/asc-config.cmake；两种布局都认
if [ -z "${ASC_DIR}" ]; then
    for p in "${ASCEND_HOME}/lib64/cmake" "${ASCEND_HOME}/compiler/latest/lib64/cmake" \
             "${ASCEND_HOME}/ascendc/lib64/cmake"; do
        if [ -f "${p}/ASC/ASCConfig.cmake" ] || [ -f "${p}/ASC/asc-config.cmake" ] \
            || [ -f "${p}/asc-config.cmake" ] || [ -f "${p}/ASCConfig.cmake" ]; then
            CMAKE_OPTIONS+=("-DCMAKE_PREFIX_PATH=${p}")
            break
        fi
    done
fi
[ -n "${ASC_DIR}" ] && CMAKE_OPTIONS+=("-DASC_DIR=${ASC_DIR}")

if [ -n "${BUILD_OPS}" ]; then
    # 将逗号分隔转换为分号分隔（CMake 列表格式）
    TEST_NAMES_CMAKE="${BUILD_OPS//,/;}"
    CMAKE_OPTIONS+=("-DBUILD_TEST=ON" "-DTEST_NAMES=${TEST_NAMES_CMAKE}")
    # --run 自动发现的测试列表不限制库的源码范围。
    if [ "${OPS_EXPLICIT}" == "TRUE" ]; then
        CMAKE_OPTIONS+=("-DSOLVER_OPS=${TEST_NAMES_CMAKE}")
    fi
fi

if [ "${ENABLE_PACKAGE}" == "TRUE" ]; then
    CMAKE_OPTIONS+=("-DENABLE_PACKAGE=ON" "-DCANN_3RD_LIB_PATH=${CANN_3RD_LIB_PATH}")
fi

# 捕获 configure 输出：运行阶段需要据此识别"构建期已知跳过"的测试目录（issue #351）。
# 失败时透传 cmake 原始退出码（issue #445，恢复 #214 的退出码传播契约）：
# || { ... } 形态不触发 errexit，$? 为 cmake 退出码；此前 if ! + exit 1 会把
# configure 失败硬编码为 1，test_cmake_failure_still_stops_driver[-S] 因此回归。
CMAKE_CONFIGURE_OUTPUT=$(cmake -S "${BASE_PATH}" -B "${BUILD_DIR}" "${CMAKE_OPTIONS[@]}" 2>&1) || {
    configure_status=$?
    printf '%s\n' "${CMAKE_CONFIGURE_OUTPUT}"
    print_error "cmake configure failed"
    exit "${configure_status}"
}
printf '%s\n' "${CMAKE_CONFIGURE_OUTPUT}"
build_parallel_args=(-j)
if [[ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]]; then
    build_parallel_args+=("${CMAKE_BUILD_PARALLEL_LEVEL}")
fi
if [ "${ENABLE_PACKAGE}" != "TRUE" ] && grep -qs '^CMAKE_CONFIGURATION_TYPES:[^=]*=.' "${BUILD_DIR}/CMakeCache.txt"; then
    # The install target builds and installs the same generator configuration.
    cmake --build "${BUILD_DIR}" --target install "${build_parallel_args[@]}"
else
    cmake --build "${BUILD_DIR}" "${build_parallel_args[@]}"
    if [ "${ENABLE_PACKAGE}" == "TRUE" ]; then
        cmake --build "${BUILD_DIR}" --target package
    else
        cmake --install "${BUILD_DIR}"
    fi
fi


# ==========================
# 运行算子测试
# ==========================
if [ "${RUN_TEST}" == "ON" ]; then
    # 将逗号分隔的算子名转换为数组
    IFS=',' read -ra OP_ARRAY <<< "${BUILD_OPS}"

    FAILED_OPS=()
    PASSED_OPS=()
    SKIPPED_OPS=()
    FRAMEWORK_PASSED=()
    FRAMEWORK_FAILED=()

    # 运行算子目录下使用 C++ 一致性测试基础库（tests/common/framework）的测试程序。
    # 清单由 CMake 配置时生成，每行是 <算子名>/<程序名>；这些程序自带校验，退出码 0 即通过。
    # 运行结束后 FRAMEWORK_OP_FAILED 为 1 表示该算子名下至少一个程序没有通过。
    FRAMEWORK_TARGETS="${BUILD_DIR}/solver_test_framework_targets.txt"
    framework_has_target() {
        [ -f "${FRAMEWORK_TARGETS}" ] && grep -Eq "^$1[[:space:]]*$" "${FRAMEWORK_TARGETS}"
    }

    run_framework_tests() {
        local fw_op fw_test fw_entry
        FRAMEWORK_OP_FAILED=0
        [ -f "${FRAMEWORK_TARGETS}" ] || return 0
        # 每行是 <算子名>/<程序名>。
        while read -r fw_entry; do
            fw_op="${fw_entry%%/*}"
            fw_test="${fw_entry#*/}"
            if [ -z "${fw_entry}" ] || [ "${fw_op}" != "$1" ] || [ "${fw_test}" = "${fw_entry}" ]; then
                continue
            fi
            echo ""
            echo "========== Running ${fw_test} (LAPACK conformance) =========="
            if [ ! -x "${BUILD_DIR}/tests/${fw_op}/${fw_test}" ]; then
                echo "[ERROR] Test binary not found: ${BUILD_DIR}/tests/${fw_op}/${fw_test}"
                FRAMEWORK_FAILED+=("${fw_test}")
                FRAMEWORK_OP_FAILED=1
            # </dev/null：循环正在读取清单文件，测试程序不能和循环共用标准输入，否则会读走后面的条目。
            elif NPU_DEVICE_ID="${NPU_DEVICE_ID:-${DEVICE_ID:-0}}" LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" \
                "${BUILD_DIR}/tests/${fw_op}/${fw_test}" </dev/null; then
                echo "[PASS] ${fw_test}"
                FRAMEWORK_PASSED+=("${fw_test}")
            else
                echo "[FAIL] ${fw_test}"
                FRAMEWORK_FAILED+=("${fw_test}")
                FRAMEWORK_OP_FAILED=1
            fi
        done < "${FRAMEWORK_TARGETS}"
    }
    # 测试二进制统一前置构建目录以加载本地编译的 ops_solver 库；LD_LIBRARY_PATH 未设置时
    # 不留尾随空项——glibc 把空项解释为当前目录，会从调用方目录加载同名库
    if [ -n "${LD_LIBRARY_PATH:-}" ]; then
        TEST_LD_LIBRARY_PATH="${BUILD_PATH}:${LD_LIBRARY_PATH}"
    else
        TEST_LD_LIBRARY_PATH="${BUILD_PATH}"
    fi

    for op in "${OP_ARRAY[@]}"; do
        run_framework_tests "${op}"
        # 算子的主测试 <op>_test 本身就是基础库测试时，上面已经运行过，不再走下方的数据脚本流程。
        if framework_has_target "${op}/${op}_test"; then
            if [ "${FRAMEWORK_OP_FAILED}" -eq 0 ]; then
                PASSED_OPS+=("${op}")
            else
                FAILED_OPS+=("${op}")
            fi
            continue
        fi
        # 声明式冒烟套件（tests/<op>/st/cases.json）统一走公共 runner：生成、执行、
        # 比对与架构门控都在 tests/common/solver_smoke/ 内完成，退出码 0 即通过；
        # 输出含 ", skip." 表示 cases.json 的 requires_arch 与当前 SoC 不符。
        DECLARED_CASES="${BASE_PATH}/tests/${op}/st/cases.json"
        if [ -f "${DECLARED_CASES}" ]; then
            if LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" python3 "${BASE_PATH}/tests/common/solver_smoke/runner.py" \
                --op "${op}" --build "${BUILD_DIR}" --root "${BASE_PATH}" --soc "${SOC_VERSION}"; then
                # sgetri、实数批量求逆与实数 QR 的声明用例之外，仍保留设备端边界自检：
                # 空问题、k=0、非零 info、参数位置等不属于文件样例的覆盖，再执行
                # 一次 basic 模式（sgetri 在同一设备执行）；非 arch35 构建下二进制缺失
                # （CMake 门控跳过），不重复执行。ccgesv 同理：它的自检套件覆盖参数守卫、
                # 失败路径和大规模用例，声明式文件用例不包含这些内容。
                case "${op}" in
                    sgetri|sgetri_batched|smatinv_batched|sgeqrf|sorgqr|sormqr|ccgesv)
                        if [ -x "${BUILD_DIR}/tests/${op}/${op}_test" ]; then
                            basic_args=()
                            if [[ "${op}" == sgetri || "${op}" == sgetri_batched || "${op}" == smatinv_batched || "${op}" == ccgesv ]]; then
                                basic_args+=("${NPU_DEVICE_ID:-${DEVICE_ID:-0}}")
                            fi
                            if LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${BUILD_DIR}/tests/${op}/${op}_test" "${basic_args[@]}"; then
                                echo "[PASS] ${op}_test (basic functionality and boundaries)"
                            else
                                echo "[FAIL] ${op}_test (basic mode)"
                                FAILED_OPS+=("${op}")
                                continue
                            fi
                        fi
                        ;;
                esac
                # complex_qr 四件套：声明式套件覆盖文件样例，算子自身的包运行器
                # （in-tree 官方套件，或设了 COMPLEX_QR_CASES_ROOT 时的官方任务包）
                # 仍继续执行，迁移声明不削减这部分既有覆盖。
                if [[ "${op}" = "cgeqrf" || "${op}" = "cungqr" || "${op}" = "cunmqr" || "${op}" = "ccgels" ]] && [ -f "${BASE_PATH}/tests/${op}/run_tests.sh" ]; then
                    if bash "${BASE_PATH}/tests/${op}/run_tests.sh" "${BUILD_DIR}"; then
                        echo "[PASS] ${op} (complex_qr package runner)"
                    else
                        echo "[FAIL] ${op} complex_qr package runner"
                        FAILED_OPS+=("${op}")
                        continue
                    fi
                fi
                PASSED_OPS+=("${op}")
            else
                FAILED_OPS+=("${op}")
            fi
            continue
        fi
        # Some test suites drive several public interfaces through one runner.
        # Retain the existing generate/binary/verify workflow for other suites.
        TEST_RUNNER="${BASE_PATH}/tests/${op}/run_tests.sh"
        if [ -f "${TEST_RUNNER}" ]; then
            if bash "${TEST_RUNNER}" "${BUILD_DIR}"; then
                PASSED_OPS+=("${op}")
            else
                FAILED_OPS+=("${op}")
            fi
            continue
        fi
        TEST_BIN="${BUILD_DIR}/tests/${op}/${op}_test"
        GEN_SCRIPT="${BASE_PATH}/tests/${op}/data/gen_data.py"
        VERIFY_SCRIPT="${BASE_PATH}/tests/${op}/data/verify_result.py"

        echo ""
        echo "========== Running ${op}_test =========="

        if [ ! -f "${TEST_BIN}" ]; then
            # 测试目录 CMakeLists 自带 SoC 门控（configure 期 message "... skipping on <soc>"
            # 后 return()）时，二进制缺失属构建期已知跳过：计入 SKIPPED 而非 FAILED，与下方
            # 数据脚本缺失的处理对称（issue #351）；其余缺失仍视为失败，不掩盖真实构建问题。
            # 门控文案有两种合法形式：950 专属 "<op> tests require Ascend950, ..." 与
            # A2/A3 legacy "<op> tests require Atlas A2/A3 ..."；中段用 .* 匹配，不要收紧为
            # 只认 "require Ascend950"，否则 legacy 门控会被误判为 "Test binary not found"。
            # 文案需保持单行：CMake 折行后 grep 逐行匹配会失配。
            if grep -Eq "${op} tests require .* skipping on ${soc_lower}" <<< "${CMAKE_CONFIGURE_OUTPUT}"; then
                echo "[INFO] ${op}: 当前 SOC 不满足该测试的构建条件（见 configure WARNING），跳过运行"
                SKIPPED_OPS+=("${op}")
            else
                echo "[ERROR] Test binary not found: ${TEST_BIN}"
                FAILED_OPS+=("${op}")
            fi
            continue
        fi

        # These executables check their own results without data scripts.
        # The SyevjInfo C API check runs on the Host on every supported SoC.
        # 已迁入 st/cases.json 的批量求逆与实数 QR 走上方声明分支并保留 basic 二次执行，
        # 不再列于本回退分支。
        case "${op}" in
            sgetrf|xlarft|sgels|syevj)
                basic_args=()
                if [ "${op}" == "sgetrf" ]; then
                    basic_args+=("${NPU_DEVICE_ID:-${DEVICE_ID:-0}}")
                fi
                if LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${TEST_BIN}" "${basic_args[@]}"; then
                    if [ "${op}" == "sgetrf" ]; then
                        SUBNORMAL_TEST_BIN="${BUILD_DIR}/tests/sgetrf/sgetrf_subnormal_pivot_test"
                        if [ ! -x "${SUBNORMAL_TEST_BIN}" ] ||
                           ! LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${SUBNORMAL_TEST_BIN}" "${basic_args[@]}"; then
                            echo "[FAIL] sgetrf_subnormal_pivot_test"
                            FAILED_OPS+=("${op}")
                            continue
                        fi
                        echo "[PASS] sgetrf_subnormal_pivot_test"
                    fi
                    echo "[PASS] ${op}_test (basic functionality and boundaries)"
                    PASSED_OPS+=("${op}")
                else
                    echo "[FAIL] ${op}_test"
                    FAILED_OPS+=("${op}")
                fi
                continue
                ;;
        esac

        # 数据脚本缺失的算子（如仅完成联调、尚未提供 data 脚本的算子）跳过运行阶段，
        # 不再因 set -e 中止整个测试循环（issue #296）；独立运行型算子已在上方 case 分支处理
        if [ ! -f "${GEN_SCRIPT}" ] || [ ! -f "${VERIFY_SCRIPT}" ]; then
            echo "[INFO] ${op}: data/gen_data.py 或 data/verify_result.py 缺失，跳过运行（仅编译验证）"
            SKIPPED_OPS+=("${op}")
            continue
        fi

        echo "step 1: generate test data..."
        new_data_dirs=()
        for data_kind in input output golden; do
            data_dir="${BASE_PATH}/tests/${op}/data/${data_kind}"
            if [ ! -e "${data_dir}" ] && [ ! -L "${data_dir}" ]; then
                new_data_dirs+=("${data_dir}")
            fi
        done
        if ! python3 "${GEN_SCRIPT}"; then
            echo "[FAIL] ${op}_test (test data generation failed)"
            FAILED_OPS+=("${op}")
            # 清理本轮生成的半成品目录，保留生成前已经存在的数据目录。
            if [ "${#new_data_dirs[@]}" -gt 0 ]; then
                rm -rf -- "${new_data_dirs[@]}"
            fi
            continue
        fi

        echo -e "\nstep 2: run ${op}_test..."
        # 临时禁用 errexit 以捕获测试退出码
        set +e
        # 优先加载本地编译的 ops_solver 库，避免与系统安装的版本冲突
        LD_LIBRARY_PATH="${TEST_LD_LIBRARY_PATH}" "${TEST_BIN}"
        exit_code=$?
        set -e

        echo -e "\nstep 3: verify result..."
        if [ "$exit_code" -eq 0 ] &&
           SOLVER_REQUIRE_ALL_GETRS_TRANS=1 python3 "${VERIFY_SCRIPT}"; then
            echo "[PASS] ${op}_test"
            PASSED_OPS+=("${op}")
        else
            echo "[FAIL] ${op}_test"
            FAILED_OPS+=("${op}")
        fi

        # 清理临时数据（可选；清理后如需直接运行测试二进制，需先重新生成测试数据）
        if [ "${#new_data_dirs[@]}" -gt 0 ]; then
            rm -rf -- "${new_data_dirs[@]}"
            echo "[INFO] 已清理 ${op} 本轮新建的数据目录；直接运行 ${op}_test 前请先重新生成: python3 tests/${op}/data/gen_data.py"
        fi

        echo -e "Test for $op completed.\n"
        echo "-------------------------------------------"
    done

    # 汇总测试结果
    echo ""
    echo "========================================"
    echo "Test Summary:"
    echo "  Passed: ${#PASSED_OPS[@]} - ${PASSED_OPS[*]}"
    echo "  Failed: ${#FAILED_OPS[@]} - ${FAILED_OPS[*]}"
    echo "  Skipped: ${#SKIPPED_OPS[@]} - ${SKIPPED_OPS[*]}"
    echo "  LAPACK conformance tests passed: ${#FRAMEWORK_PASSED[@]} - ${FRAMEWORK_PASSED[*]}"
    echo "  LAPACK conformance tests failed: ${#FRAMEWORK_FAILED[@]} - ${FRAMEWORK_FAILED[*]}"
    echo "========================================"

    if [ ${#FAILED_OPS[@]} -gt 0 ] || [ ${#FRAMEWORK_FAILED[@]} -gt 0 ]; then
        exit 1
    fi
fi
