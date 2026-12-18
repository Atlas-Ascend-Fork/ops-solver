#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Populate the CI packaging-test cache; keep URL and digest in one place.
set -euo pipefail

CACHE=${SOLVER_MAKESELF_CACHE:-${TMPDIR:-/tmp}/ops-solver-makeself}
URL=https://gitcode.com/cann-src-third-party/makeself/releases/download/release-2.5.0-patch1.0/makeself-release-2.5.0-patch1.tar.gz
SHA256=bfa730a5763cdb267904a130e02b2e48e464986909c0733ff1c96495f620369a
ARCHIVE="${CACHE}/makeself-release-2.5.0-patch1.tar.gz"
mkdir -p "${CACHE}"
# 对齐 cpack hook：非空、无 makeself 标记、且无预期归档的目录不是缓存，拒绝写入以防污染；
# 「仅剩预期归档、尚未解压出标记」是本脚本 mv 后、tar 前被中断留下的合法中间态，必须放行，
# 以便后续 archive_matches_digest 命中时跳过下载、重新解压即可自愈（否则会陷入每轮退出 1 的死锁，#1523）。
if [ -n "$(ls -A "${CACHE}")" ] \
    && [ ! -f "${CACHE}/makeself.sh" ] \
    && [ ! -f "${CACHE}/makeself-header.sh" ] \
    && [ ! -f "${ARCHIVE}" ]; then
    echo "ERROR ${CACHE} is not a makeself cache; point SOLVER_MAKESELF_CACHE at an empty directory" >&2
    exit 1
fi

archive_matches_digest() {
    [ -f "${ARCHIVE}" ] || return 1
    echo "${SHA256}  ${ARCHIVE}" | sha256sum -c - >/dev/null 2>&1
}

if [ -f "${CACHE}/makeself.sh" ] && [ -f "${CACHE}/makeself-header.sh" ] && archive_matches_digest; then
    exit 0
fi
TEMP_DIR=$(mktemp -d)
trap 'rm -rf "${TEMP_DIR}"' EXIT
if ! archive_matches_digest; then
    curl -fsSL "${URL}" -o "${TEMP_DIR}/makeself.tar.gz"
    echo "${SHA256}  ${TEMP_DIR}/makeself.tar.gz" | sha256sum -c - >/dev/null
    mv "${TEMP_DIR}/makeself.tar.gz" "${ARCHIVE}"
fi
# The archive is digested on every use, so the extracted scripts are trusted.
tar xzf "${ARCHIVE}" -C "${CACHE}" --strip-components=1
