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
mkdir -p "${CACHE}"
ARCHIVE="${CACHE}/makeself-release-2.5.0-patch1.tar.gz"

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
