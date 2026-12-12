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
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
generator="$root/scripts/util/gen_version_info.sh"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/sdk/compiler"
compiler_info="$tmp/sdk/compiler/version.info"

printf 'Version=8.5\nSomething_Version=ignored\n' > "$compiler_info"
bash "$generator" "$tmp/sdk" "$tmp/out" 9.0
printf 'Version=9.0\ncustom_opp_compiler_version=8.5\n' > "$tmp/expected"
diff -u "$tmp/expected" "$tmp/out/version.info"
printf 'PASS: single nonempty Version entry\n'

reject() {
    local label=$1
    if bash "$generator" "$tmp/sdk" "$tmp/fresh" 9.0 2>"$tmp/error"; then
        printf 'Expected failure: %s\n' "$label" >&2
        exit 1
    fi
    grep -q 'Expected exactly one nonempty Version=' "$tmp/error"
    test ! -e "$tmp/fresh/version.info"

    if bash "$generator" "$tmp/sdk" "$tmp/out" 9.1 2>"$tmp/error"; then
        printf 'Expected failure with existing output: %s\n' "$label" >&2
        exit 1
    fi
    diff -u "$tmp/expected" "$tmp/out/version.info"
    printf 'PASS: %s rejected before writing\n' "$label"
}

printf 'Version=8.5\nVersion=8.6\n' > "$compiler_info"
reject 'duplicate keys'
printf 'Version=\n' > "$compiler_info"
reject 'empty value'
printf 'Version=   \n' > "$compiler_info"
reject 'whitespace-only value'
