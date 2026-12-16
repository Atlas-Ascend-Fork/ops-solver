#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# 参考 ops-blas scripts/util/gen_version_info.sh 实现
# 生成 version.info 文件，供 run 包使用

set -euo pipefail

# $1（ascend_install_dir）空值同样拒绝（issue #930）：否则产出缺 compiler
# 版本的 version.info 被打包静默带走，问题在产物层面才暴露
if [ "$#" -ne 3 ] || [ -z "$1" ] || [ -z "$2" ] || [ -z "$3" ]; then
    echo "Usage: $0 <ascend_install_dir> <gen_file_dir> <run_pkg_version>" >&2
    exit 1
fi

ascend_install_dir=$1
gen_file_dir=$2
run_pkg_version=$3
if [[ ! "$run_pkg_version" =~ [^[:space:]] || "$run_pkg_version" == *$'\n'* || "$run_pkg_version" == *$'\r'* ]]; then
    echo "Expected a non-blank, single-line run_pkg_version" >&2
    exit 1
fi

# Validate compiler metadata before touching the generated file.
compiler_info="${ascend_install_dir}/compiler/version.info"
compiler_version=
if [ -f "${compiler_info}" ]; then
  if ! compiler_version=$(awk '
    /^Version=/ {
      count++
      version = substr($0, length("Version=") + 1)
      sub(/^[[:space:]]+/, "", version)
      sub(/[[:space:]]+$/, "", version)
    }
    END {
      if (count != 1 || version == "") exit 1
      print version
    }
  ' "${compiler_info}"); then
    printf 'Expected exactly one nonempty Version= entry in %s\n' "${compiler_info}" >&2
    exit 1
  fi
fi

# 输出目录创建失败时立即以真实错误码退出（issue #189）：
# 否则末尾条件为假的 if 复合命令返回 0，缺失产物会被 CMake ALL 目标误判为成功
mkdir -p "${gen_file_dir}" || exit $?

# create version.info
# Version: run 包版本
echo "Version=${run_pkg_version}" > "${gen_file_dir}/version.info" || exit $?

if [ -n "${compiler_version}" ]; then
  printf 'custom_opp_compiler_version=%s\n' "${compiler_version}" >> "${gen_file_dir}/version.info" || exit $?
fi
