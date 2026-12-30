#!/bin/bash
# ============================================================================
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

PIGZ_SKIPPED=false

set -euo pipefail

runs_directly_as_root() {
    (( EUID == 0 )) && ! command -v sudo &> /dev/null
}

run_privileged() {
    if runs_directly_as_root; then
        "$@"
    else
        sudo "$@"
    fi
}

run_command() {
    if [[ "${1:-}" == sudo ]] && runs_directly_as_root; then
        shift
    fi
    local cmd="$*"
    echo "Executing command: $cmd"

    # 真实退出码只能在 else 分支首条语句处取（issue #199）：`if ! cmd` 的
    # then 分支内 $? 是 ! 反转后的状态（恒为 0）；而条件失败且无 else 时
    # if 复合命令整体返回 0，fi 之后的 $? 同样为 0——两者都会把依赖安装
    # 失败静默上报为 exit 0。else 分支入口处 $? 仍为条件中命令的真实状态
    if output=$("$@" 2>&1); then
        return 0
    else
        local exit_code=$?
        echo -e "\nCommand execution failed!"
        echo -e "\nFailed command: $cmd"
        echo -e "\nError output: $output"
        echo -e "\nExit code: $exit_code"
        exit $exit_code
    fi
}

probe_python_version() {
    local out
    if ! out=$(python3 --version 2>&1); then
        return 0
    fi
    printf '%s\n' "$out" | awk '/^Python[[:space:]]+[0-9]/ {print $2; exit}'
}

probe_gcc_version() {
    local bin="$1"
    local out first_line ver=""
    if ! out=$("$bin" --version 2>/dev/null); then
        return 0
    fi
    first_line=$(printf '%s\n' "$out" | head -n 1)
    # 仅解析 GNU GCC/G++ 的 "<bin> (<info>) <major>.<minor>[.<patch>]" 版本号，
    # 避免 RHEL/Debian 横幅中 $NF 取到日期(20150623)或末尾发行版字样，同时跳过 Apple clang。
    ver=$(printf '%s\n' "$first_line" | sed -nE 's/^([^[:space:]]*-)?(gcc|g\+\+)[^[:space:]]*[[:space:]]+\([^)]*\)[[:space:]]+([0-9]+\.[0-9]+(\.[0-9]+)?).*/\3/p')
    if [[ -z "$ver" ]] && [[ "$first_line" =~ (^|-)(gcc|g\+\+) ]] && out=$("$bin" -dumpfullversion -dumpversion 2>/dev/null); then
        ver=$(printf '%s\n' "$out" | head -n 1 | sed -nE 's/^([0-9]+\.[0-9]+(\.[0-9]+)?).*/\1/p')
    fi
    printf '%s\n' "$ver"
}

probe_cmake_version() {
    local out
    if ! out=$(cmake --version 2>/dev/null); then
        return 0
    fi
    printf '%s\n' "$out" | awk '/^cmake[[:space:]]+version[[:space:]]+[0-9]/ {print $3; exit}'
}

probe_pigz_version() {
    local out
    if ! out=$(pigz --version 2>&1); then
        return 0
    fi
    printf '%s\n' "$out" | awk '/^pigz[[:space:]]+[0-9]/ {print $2; exit}'
}

version_ge() {
    # Version comparison, format: xx.xx.xx (base-10, pre-release aware, Bash 3.2 safe)
    local curr_core="${1%%[-+~]*}"
    local req_core="${2%%[-+~]*}"
    curr_core="${curr_core:-0}"
    req_core="${req_core:-0}"
    local -a curr_arr=() req_arr=()
    IFS='.' read -r -a curr_arr <<< "$curr_core"
    IFS='.' read -r -a req_arr <<< "$req_core"

    local max_len=${#req_arr[@]}
    if (( ${#curr_arr[@]} > max_len )); then
        max_len=${#curr_arr[@]}
    fi

    local i curr req zeros
    for ((i=0; i<max_len; i++)); do
        curr="${curr_arr[i]:-0}"
        curr="${curr%%[^0-9]*}"
        zeros="${curr%%[!0]*}"
        curr="${curr#${zeros}}"
        curr="${curr:-0}"

        req="${req_arr[i]:-0}"
        req="${req%%[^0-9]*}"
        zeros="${req%%[!0]*}"
        req="${req#${zeros}}"
        req="${req:-0}"

        if (( ${#curr} != ${#req} )); then
            (( ${#curr} > ${#req} )) && return 0 || return 1
        elif [[ "$curr" != "$req" ]]; then
            [[ "$curr" > "$req" ]] && return 0 || return 1
        fi
    done

    local curr_l req_l
    curr_l=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
    req_l=$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')
    local pre_re='(^|[-.~_+0-9])(alpha|beta|rc|dev|pre)([0-9._-]|$)'
    if [[ "$curr_l" =~ $pre_re ]] && ! [[ "$req_l" =~ $pre_re ]]; then
        return 1
    fi
    return 0
}

detect_os() {
    if [[ "$(uname -s)" == "Linux" ]]; then
        if [[ -f /etc/debian_version ]]; then
            OS="debian"
            PKG_MANAGER="apt"
        elif [[ -f /etc/redhat-release ]]; then
            OS="rhel"
            if command -v dnf &> /dev/null; then
                PKG_MANAGER="dnf"
            else
                PKG_MANAGER="yum"
            fi
        elif grep -qE '^NAME="openEuler"$|^NAME="EulerOS"$' /etc/os-release 2>/dev/null; then
            OS="euler"
            PKG_MANAGER="dnf"
        else
            echo "Unsupported Linux distribution, please install manually"
            exit 1
        fi
    elif [[ "$(uname -s)" == "Darwin" ]]; then
        OS="macos"
        if ! command -v brew &> /dev/null; then
            echo "Please install Homebrew first"
            exit 1
        fi
        PKG_MANAGER="brew"
    else
        echo "Unsupported OS type, please install manually"
        exit 1
    fi
}

install_gawk() {
    echo -e "\n==== Checking gawk ===="
    if command -v gawk &> /dev/null; then
        echo "gawk has been installed"
        return
    fi
    echo "Installing gawk..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y gawk
            ;;
        rhel|euler)
            run_command sudo $PKG_MANAGER install -y gawk
            ;;
        macos)
            run_command brew install gawk
            ;;
    esac
    if command -v gawk &> /dev/null; then
        echo "gawk installed successfully"
    else
        echo "gawk installation failed"
        exit 1
    fi
}

install_python() {
    echo -e "\n==== Checking Python ===="
    local req_ver="3.7.0"
    local curr_ver=""
    if command -v python3 &> /dev/null; then
        curr_ver=$(probe_python_version)
        echo "Current Python version: ${curr_ver:-missing}"
        if version_ge "$curr_ver" "$req_ver"; then
            echo "Python version meets requirements"
            return
        fi
    fi
    echo "Installing Python..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y python3 python3-pip python3-dev
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                run_command sudo $PKG_MANAGER install -y centos-release-scl
                run_command sudo $PKG_MANAGER install -y rh-python38 rh-python38-python-devel
                # enable 必须在当前 shell 生效（对齐 install_gcc 分支的 #356/#305 口径）：
                # SCL enable 脚本可能引用未导出的 MANPATH/INFOPATH，source 前临时关闭
                # nounset 并先判存在，避免 set -e/-u 下脚本中断（issue #365）。
                if [[ -f /opt/rh/rh-python38/enable ]]; then
                    set +u
                    source /opt/rh/rh-python38/enable
                    set -u
                else
                    echo "Warning: /opt/rh/rh-python38/enable not found, fallback to explicit python paths."
                fi
                # 前置 PATH 保证复查时 command -v python3 命中 rh-python38 版本
                export PATH=/opt/rh/rh-python38/root/usr/bin:$PATH
            else
                run_command sudo $PKG_MANAGER install -y python3 python3-pip python3-devel
            fi
            ;;
        macos)
            run_command brew install python@3.10
            local brew_python_bin
            brew_python_bin="$(brew --prefix python@3.10)/libexec/bin"
            if [[ ! -x "${brew_python_bin}/python3" ]]; then
                echo "Homebrew Python executable not found: ${brew_python_bin}/python3" >&2
                exit 1
            fi
            printf 'export PATH=%q:$PATH\n' "$brew_python_bin" >> ~/.zshrc
            export PATH="$brew_python_bin:$PATH"
            ;;
        euler)
            run_command sudo $PKG_MANAGER install -y python3 python3-pip python3-devel
            ;;
    esac
    if command -v python3 &> /dev/null; then
        curr_ver=$(probe_python_version)
        if version_ge "$curr_ver" "$req_ver"; then
            echo "Python installed successfully ($curr_ver)"
        else
            echo "Python version still doesn't meet requirements, please install manually"
            exit 1
        fi
    else
        echo "Python installation failed"
        exit 1
    fi
}

install_python_deps() {
    echo -e "\n==== Checking Python dependencies ===="
    local SCRIPT_DIR
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    local REQ_FILE="${SCRIPT_DIR}/requirements.txt"
    if [[ ! -f "$REQ_FILE" ]]; then
        echo "requirements.txt not found, skipping"
        return
    fi
    # 检查当前 python3 的 pip 模块，避免使用属于其他解释器的 pip3。
    if ! python3 -m pip --version &> /dev/null; then
        echo "pip is missing for python3, installing python3-pip ..."
        case "$OS" in
            debian|rhel|euler)
                run_command sudo $PKG_MANAGER install -y python3-pip
                ;;
            macos)
                # brew 的 python 为 keg-only，不一定把 pip3 暴露到 PATH；为当前 python3 补装 pip 模块
                run_command python3 -m ensurepip --upgrade
                ;;
            *)
                echo "Unsupported OS "$OS" for installing python3-pip, please install pip3 manually" >&2
                exit 1
                ;;
        esac
        if ! python3 -m pip --version &> /dev/null; then
            echo "pip is still missing for python3 after installation; install pip for the selected interpreter" >&2
            exit 1
        fi
    fi
    echo "Installing Python dependencies from $REQ_FILE ..."
    run_command python3 -m pip install -r "$REQ_FILE"
    echo "Python dependencies installed successfully"
}

install_gcc() {
    echo -e "\n==== Checking GCC ===="
    local req_ver="7.3.0"
    # 探测 CMake 实际会采用的编译器：CC/CXX 已设置时优先（devtoolset、macOS brew
    # gcc@11 等导出的版本化二进制），未设置时回退裸命令名（检视意见 !1345）。
    local cc_bin="${CC:-gcc}"
    local cxx_bin="${CXX:-g++}"
    local curr_ver=""
    local gxx_ver=""
    if command -v "$cc_bin" &> /dev/null; then
        curr_ver=$(probe_gcc_version "$cc_bin")
    fi
    if command -v "$cxx_bin" &> /dev/null; then
        gxx_ver=$(probe_gcc_version "$cxx_bin")
    fi
    echo "Current GCC version: ${curr_ver:-missing}, G++ version: ${gxx_ver:-missing}"
    # 根 CMakeLists 的 project(... LANGUAGES ASC CXX) 与测试程序都要求 C++ 编译器：
    # 只有 gcc 没有 g++ 时不能判定 GCC 依赖已满足，否则 configure 在
    # "No CMAKE_CXX_COMPILER could be found." 处失败。
    if command -v "$cc_bin" &> /dev/null && command -v "$cxx_bin" &> /dev/null \
        && version_ge "$curr_ver" "$req_ver" && version_ge "$gxx_ver" "$req_ver"; then
        echo "GCC/G++ versions meet requirements ($curr_ver/$gxx_ver)"
        return
    fi
    echo "Installing GCC..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y gcc g++ build-essential
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                run_command sudo $PKG_MANAGER install -y centos-release-scl
                run_command sudo $PKG_MANAGER install -y devtoolset-9-gcc devtoolset-9-gcc-c++
                # enable 必须在当前 shell 生效：run_command 以命令替换子 shell 执行，
                # 导出的 PATH/CC/CXX 随子 shell 退出而丢失（issue #356）。
                # 对齐 macOS 分支的"当前 shell 直接生效"口径（issue #305），
                # 并前置 PATH 保证复查时 command -v gcc 命中 devtoolset 版本。
                # SCL enable 脚本可能引用未导出的 MANPATH/INFOPATH（无 ${VAR:-} 兜底），
                # source 前临时关闭 nounset 并先判存在，避免 set -u 下脚本中断（!193 检视意见）。
                if [[ -f /opt/rh/devtoolset-9/enable ]]; then
                    set +u
                    source /opt/rh/devtoolset-9/enable
                    set -u
                else
                    echo "Warning: /opt/rh/devtoolset-9/enable not found, fallback to explicit toolchain paths."
                fi
                export CC=/opt/rh/devtoolset-9/root/usr/bin/gcc
                export CXX=/opt/rh/devtoolset-9/root/usr/bin/g++
                export PATH=/opt/rh/devtoolset-9/root/usr/bin:$PATH
            else
                run_command sudo $PKG_MANAGER install -y gcc gcc-c++
            fi
            ;;
        macos)
            if ! xcode-select -p &> /dev/null; then
                xcode-select --install
            fi
            run_command brew install gcc@11
            echo 'export CC=/usr/local/bin/gcc-11' >> ~/.zshrc
            echo 'export CXX=/usr/local/bin/g++-11' >> ~/.zshrc
            # 同上（issue #305）：落盘 + 当前 shell 直接生效，不依赖子 shell source
            export CC=/usr/local/bin/gcc-11
            export CXX=/usr/local/bin/g++-11
            ;;
        euler)
            run_command sudo $PKG_MANAGER install -y gcc gcc-c++
            ;;
    esac
    # 安装分支可能导出 CC/CXX（devtoolset、macOS brew gcc@11），复查按导出后的
    # 实际编译器探测，否则 macOS 上裸 g++ 指向 Apple clang 会把成功安装误判为失败
    cc_bin="${CC:-gcc}"
    cxx_bin="${CXX:-g++}"
    if ! command -v "$cc_bin" &> /dev/null || ! command -v "$cxx_bin" &> /dev/null; then
        echo "GCC/G++ installation failed"
        exit 1
    fi
    curr_ver=$(probe_gcc_version "$cc_bin")
    gxx_ver=$(probe_gcc_version "$cxx_bin")
    if version_ge "$curr_ver" "$req_ver" && version_ge "$gxx_ver" "$req_ver"; then
        echo "GCC/G++ installed successfully ($curr_ver/$gxx_ver)"
    else
        echo "GCC/G++ version still doesn't meet requirements (current: ${curr_ver:-missing}/${gxx_ver:-missing}), please install manually."
        exit 1
    fi
}

install_cmake() {
    echo -e "\n==== Checking CMake ===="
    # Ascend 950 构建（含仅编译库）经 catlass-fetch.cmake 使用 FetchContent 的 SOURCE_SUBDIR，
    # sgetrf/sgetri/sgetri_batched/smatinv_batched 测试也要求 3.18，见 docs/zh/install/quick_install.md
    local req_ver="3.18.0"
    local curr_ver=""
    if command -v cmake &> /dev/null; then
        curr_ver=$(probe_cmake_version)
        echo "Current CMake version: ${curr_ver:-missing}"
        if version_ge "$curr_ver" "$req_ver"; then
            if [[ "$OS" != macos ]] && ! command -v make >/dev/null 2>&1; then
                run_command sudo "$PKG_MANAGER" install -y make
                if ! command -v make >/dev/null 2>&1; then
                    echo "Make installation failed" >&2
                    exit 1
                fi
            fi
            echo "CMake meets requirements"
            return
        fi
    fi
    echo "Installing CMake..."
    case "$OS" in
        debian)
            if grep -q "Ubuntu 18.04" /etc/os-release; then
                # 固定指纹校验：latest.asc 内容可变，未校验即写入系统 keyring 等于信任任意 key
                local key_asc key_fprs
                key_asc=$(wget -O - https://apt.kitware.com/keys/kitware-archive-latest.asc 2>/dev/null) \
                    || { echo "FATAL: download Kitware GPG key failed." >&2; exit 1; }
                key_fprs=$(printf '%s\n' "$key_asc" \
                    | gpg --batch --with-colons --import-options show-only --import 2>/dev/null \
                    | awk -F: '/^pub:/{w=1;next} w&&length($10)==40{print $10; w=0}') || true
                [[ "$key_fprs" == "4DBEBE3EEC96E7B8C6EC5BE99E92FDC6C5B9BA75" ]] \
                    || { echo "FATAL: Kitware GPG key fingerprint mismatch ($key_fprs); refuse to trust it." >&2; exit 1; }
                printf '%s\n' "$key_asc" | gpg --batch --dearmor | run_privileged tee /usr/share/keyrings/kitware-archive-keyring.gpg >/dev/null
                echo 'deb [signed-by=/usr/share/keyrings/kitware-archive-keyring.gpg] https://apt.kitware.com/ubuntu/ bionic main' | run_privileged tee /etc/apt/sources.list.d/kitware.list >/dev/null
                run_command sudo apt update
                run_command sudo apt install -y cmake make
            else
                run_command sudo $PKG_MANAGER update
                run_command sudo $PKG_MANAGER install -y cmake make
            fi
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                run_command sudo $PKG_MANAGER install -y epel-release
                run_command sudo $PKG_MANAGER install -y cmake3 make
                # -f 幂等覆盖：/usr/bin/cmake 已存在（发行版旧版 cmake 或上次安装
                # 残留）时 ln 不加 -f 会报 File exists 中断安装（issue #925）
                run_command sudo ln -sfn /usr/bin/cmake3 /usr/bin/cmake
            else
                run_command sudo $PKG_MANAGER install -y cmake make
            fi
            ;;
        macos)
            run_command brew install cmake
            ;;
        euler)
            run_command sudo $PKG_MANAGER install -y cmake make
            ;;
    esac
    if command -v cmake &> /dev/null; then
        curr_ver=$(probe_cmake_version)
        if version_ge "$curr_ver" "$req_ver"; then
            echo "CMake installed successfully ($curr_ver)"
        else
            echo "CMake version still doesn't meet requirements, please install manually"
            exit 1
        fi
    else
        echo "CMake installation failed"
        exit 1
    fi
}

install_pigz() {
    echo -e "\n==== Checking pigz ===="
    local req_ver="2.4"
    local curr_ver=""
    if command -v pigz &> /dev/null; then
        curr_ver=$(probe_pigz_version)
        echo "Current pigz version: ${curr_ver:-missing}"
        if version_ge "$curr_ver" "$req_ver"; then
            echo "pigz meets requirements"
            return
        fi
    fi
    # 非交互 stdin（CI / 管道 / < /dev/null）下 read 遇 EOF 返回非零，会触发 errexit
    # 静默终止整个安装（issue #357）：仅 tty 询问，非交互默认安装（pigz 体积小、
    # 无破坏性，与同文件其余安装项的无条件口径一致）。
    if [[ -t 0 ]]; then
        read -p "Install pigz? [Y/n] " -n 1 -r
        echo
        if [[ -n "$REPLY" && ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Skipping pigz installation"
            PIGZ_SKIPPED=true
            return
        fi
    fi
    echo "Installing pigz..."
    case "$OS" in
        debian|rhel|euler)
            (run_command sudo "$PKG_MANAGER" install -y pigz) || PIGZ_SKIPPED=true
            ;;
        macos)
            (run_command brew install pigz) || PIGZ_SKIPPED=true
            ;;
    esac
    if [[ "$PIGZ_SKIPPED" == "false" ]] && command -v pigz &> /dev/null; then
        curr_ver=$(probe_pigz_version)
        echo "pigz installed successfully"
    else
        PIGZ_SKIPPED=true
        echo "pigz installation failed, can be ignored"
    fi
}

install_dos2unix() {
    echo -e "\n==== Checking dos2unix ===="
    if command -v dos2unix &> /dev/null; then
        echo "dos2unix has been installed"
        return
    fi
    echo "Installing dos2unix..."
    case "$OS" in
        debian|rhel|euler)
            run_command sudo $PKG_MANAGER install -y dos2unix
            ;;
        macos)
            run_command brew install dos2unix
            ;;
    esac
    if command -v dos2unix &> /dev/null; then
        echo "dos2unix installed successfully"
    else
        echo "dos2unix installation failed"
        exit 1
    fi
}

install_patch() {
    echo -e "\n==== Checking patch ===="
    if command -v patch &> /dev/null; then
        echo "patch has been installed"
        return
    fi
    echo "Installing patch..."
    case "$OS" in
        # euler 分支对齐同文件 install_pigz/install_dos2unix 的口径（issue #359）：
        # openEuler/EulerOS 由 dnf 安装，缺分支时未预装 patch 的环境直接失败退出。
        debian|rhel|euler)
            run_command sudo $PKG_MANAGER install -y patch
            ;;
        macos)
            run_command brew install patch
            ;;
    esac
    if command -v patch &> /dev/null; then
        echo "patch installed successfully"
    else
        echo "patch installation failed"
        exit 1
    fi
}

# 复数 QR/最小二乘的 complex_qr 测试目标在 Ascend 950 分支无条件
# find_package(LAPACK REQUIRED)（tests/complex_qr/CMakeLists.txt），LAPACK 同时是 C++ 一致性测试
# 基础库的参考实现（tests/common/framework）。依赖缺失时
# 测试工程配置阶段直接失败且此前无任何安装/提示（issue #373）。库存在性不能用
# ldconfig 的子串判断：liblapack.so.3 运行库也会命中 "liblapack.so"，但缺少
# 无版本链接库/BLAS 时 find_package(LAPACK) 仍失败。这里用与消费者相同的 CMake
# 探测判定，macOS 仍走 brew 清单。
lapack_findable() {
    local probe_dir probe_log probe_rc
    if ! command -v cmake >/dev/null 2>&1; then
        echo "LAPACK probe cannot run: cmake is not available" >&2
        return 2
    fi
    if ! probe_dir=$(mktemp -d); then
        echo "LAPACK probe cannot run: failed to create a temporary directory" >&2
        return 3
    fi
    cat > "${probe_dir}/CMakeLists.txt" <<'PROBE'
cmake_minimum_required(VERSION 3.16)
project(lapack_probe C)
find_package(LAPACK REQUIRED)
PROBE
    probe_log=$(cmake -S "${probe_dir}" -B "${probe_dir}/build" 2>&1) && probe_rc=0 || probe_rc=$?
    rm -rf "${probe_dir}"
    if [[ ${probe_rc} -eq 0 ]]; then
        return 0
    fi
    # 让 "Could NOT find BLAS" 这类真实原因可见，避免把工具链问题误报为 LAPACK 缺失。
    echo "LAPACK probe failed (cmake exit ${probe_rc}):" >&2
    echo "${probe_log}" >&2
    # 只有 FindBLAS/FindLAPACK 明确报告未找到库时才按缺库处理；编译器缺失、
    # 版本过低、测试程序编译失败等配置错误都归为工具链问题。
    if grep -Eq "Could NOT find (BLAS|LAPACK)|Could not find (BLAS|LAPACK)" <<< "${probe_log}"; then
        return 1
    fi
    return 2
}

install_lapack() {
    local lapack_rc
    echo -e "\n==== Checking LAPACK ===="
    if [[ "$(uname -s)" == "Linux" ]]; then
        if lapack_findable; then
            echo "LAPACK has been installed"
            return
        else
            lapack_rc=$?
        fi
        if [[ ${lapack_rc} -eq 2 ]]; then
            echo "Cannot verify LAPACK: fix the CMake toolchain before retrying" >&2
            exit 1
        elif [[ ${lapack_rc} -eq 3 ]]; then
            echo "Cannot verify LAPACK: failed to create a temporary probe directory" >&2
            exit 1
        fi
    else
        if brew list --formula 2>/dev/null | grep -qx "lapack"; then
            echo "LAPACK has been installed"
            return
        fi
    fi
    echo "Installing LAPACK..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER install -y liblapack-dev
            ;;
        rhel|euler)
            run_command sudo $PKG_MANAGER install -y lapack-devel
            ;;
        macos)
            run_command brew install lapack
            ;;
    esac
    if [[ "$(uname -s)" == "Linux" ]]; then
        if lapack_findable; then
            lapack_rc=0
        else
            lapack_rc=$?
        fi
        if [[ ${lapack_rc} -eq 2 ]]; then
            echo "Cannot verify LAPACK after installation: fix the CMake toolchain before retrying" >&2
            exit 1
        elif [[ ${lapack_rc} -eq 3 ]]; then
            echo "Cannot verify LAPACK after installation: failed to create a temporary probe directory" >&2
            exit 1
        elif [[ ${lapack_rc} -ne 0 ]]; then
            echo "LAPACK installation failed, install manually (required by tests/complex_qr and the C++ conformance tests on Ascend 950, and by the host self-check tests/common/test_host_framework_lapack.py)"
            exit 1
        fi
    fi
    echo "LAPACK installed successfully"
}

# C++ 一致性测试基础库（tests/common/framework/framework.cmake）优先链接系统中已编译的
# GoogleTest，找不到时从 /usr/src/googletest 的源码现场编译。
gtest_findable() {
    local pattern
    if [[ -f /usr/src/googletest/CMakeLists.txt ]]; then
        return 0
    fi
    for pattern in "/usr/lib/libgtest.*" "/usr/lib/*/libgtest.*" "/usr/lib64/libgtest.*" \
                   "/usr/local/lib/libgtest.*" "/usr/local/lib64/libgtest.*" "/opt/homebrew/lib*/libgtest.*"; do
        if [[ -n "$(compgen -G "${pattern}")" ]]; then
            return 0
        fi
    done
    return 1
}

install_gtest() {
    echo -e "\n==== Checking GoogleTest ===="
    if gtest_findable; then
        echo "GoogleTest has been installed"
        return
    fi
    echo "Installing GoogleTest..."
    case "$OS" in
        debian)
            # run_command 在命令失败时会退出脚本；GoogleTest 只被 Ascend 950 的一致性测试使用，
            # 装不上时在下面提示手动安装，不中断其余依赖的安装。
            (run_command sudo "$PKG_MANAGER" install -y libgtest-dev) || true
            ;;
        rhel|euler)
            (run_command sudo "$PKG_MANAGER" install -y gtest-devel) || true
            ;;
        macos)
            (run_command brew install googletest) || true
            ;;
    esac
    if gtest_findable; then
        echo "GoogleTest installed successfully"
    else
        echo "GoogleTest installation failed, install manually (required by the C++ conformance tests on Ascend 950). On Debian/Ubuntu install libgtest-dev, on RHEL/openEuler install gtest-devel, or on macOS run brew install googletest."
    fi
}

main() {
    echo "===================================================="
    echo "Starting ops-solver dependency installation"
    echo "===================================================="

    detect_os
    install_gawk
    install_python
    install_python_deps
    install_gcc
    install_cmake
    install_pigz
    install_dos2unix
    install_patch
    install_lapack
    install_gtest

    echo -e "===================================================="
    if [[ "${PIGZ_SKIPPED:-false}" == "true" ]]; then
        local install_hint
        case "$OS" in
            macos)
                install_hint="brew install pigz"
                ;;
            *)
                install_hint="sudo $PKG_MANAGER install pigz"
                ;;
        esac
        echo "All mandatory dependencies installed successfully! (pigz skipped, run '$install_hint' to install manually)"
    else
        echo "All dependencies installed successfully!"
    fi
    echo "===================================================="
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
