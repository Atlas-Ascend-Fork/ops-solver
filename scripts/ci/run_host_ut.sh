#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Run all Host pytest cases without an NPU. The workflow step also limits dependency setup.
set -euo pipefail

ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON_BIN=${PYTHON:-python3}
# Resolve relative interpreter paths from the caller before switching to the repo root.
case "$PYTHON_BIN" in
    /*|[a-zA-Z]:/*) ;;
    */*) PYTHON_BIN="$PWD/$PYTHON_BIN" ;;
esac
cd "${ROOT_PATH}"
SKIP_INSTALL=OFF
PYTEST_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-install)
            SKIP_INSTALL=ON
            shift
            ;;
        --)
            shift
            PYTEST_ARGS+=("$@")
            break
            ;;
        *)
            PYTEST_ARGS+=("$1")
            shift
            ;;
    esac
done

UT_TIMEOUT_SECONDS=${UT_TIMEOUT_SECONDS:-2340}
case "${UT_TIMEOUT_SECONDS}" in
    ''|*[!0-9]*)
        echo "[ERROR] UT_TIMEOUT_SECONDS must be a positive integer" >&2
        exit 2
        ;;
esac
UT_TIMEOUT_SECONDS="${UT_TIMEOUT_SECONDS#"${UT_TIMEOUT_SECONDS%%[!0]*}"}"
UT_TIMEOUT_SECONDS="${UT_TIMEOUT_SECONDS:-0}"
if ! [ "${UT_TIMEOUT_SECONDS}" -gt 0 ] 2>/dev/null; then
    echo "[ERROR] UT_TIMEOUT_SECONDS must be a positive integer within the shell's range" >&2
    exit 2
fi

if [ "${SKIP_INSTALL}" != ON ]; then
    "${PYTHON_BIN}" -m pip install -r requirements.txt

    # tests/common/test_host_framework_lapack.py 链接系统 LAPACK。未安装时尽量补装；
    # 装不上只给出警告，该用例会自动 skip，不影响其余 Host 用例。
    # 先把 ldconfig 的输出整体读入再匹配，避免 pipefail 下 `ldconfig -p | grep -q` 因 SIGPIPE 被误判为缺少 LAPACK；
    # 只匹配无版本号的链接库 liblapack.so，仅有运行库 liblapack.so.3 时链接 -llapack 仍会失败。
    lapack_libraries=$(ldconfig -p 2>/dev/null || true)
    if ! [[ "${lapack_libraries}" =~ liblapack\.so[[:space:]] ]]; then
        apt-get install -y libblas-dev liblapack-dev \
            || echo "[WARN] LAPACK is unavailable; the framework self-check will be skipped"
    fi
fi
"${PYTHON_BIN}" -c 'import pytest' >/dev/null

# Use CANN's packaged makeself when available; no unverified download is needed.
if [ -z "${SOLVER_MAKESELF_PATH:-}" ] && [ -n "${ASCEND_HOME_PATH:-}" ]; then
    for arch in aarch64-linux x86_64-linux; do
        candidate="${ASCEND_HOME_PATH}/${arch}/tikcpp/ascendc_kernel_cmake/fwk_modules/util/makeself"
        if [ -f "${candidate}/makeself.sh" ] && [ -f "${candidate}/makeself-header.sh" ]; then
            export SOLVER_MAKESELF_PATH="${candidate}"
            break
        fi
    done
fi

# Ascend libraries in LD_LIBRARY_PATH can interfere with Host-only numpy/libffi.
set +e
env -u LD_LIBRARY_PATH timeout --signal=TERM --kill-after=30s "${UT_TIMEOUT_SECONDS}s" \
    "${PYTHON_BIN}" -m pytest -q tests/ scripts/ci/tests/ --ignore=tests/cholesky/test_runtime_failures.py --tb=short "${PYTEST_ARGS[@]}"
status=$?
set -e
if [ "${status}" -eq 124 ] || [ "${status}" -eq 137 ]; then
    echo "[ERROR] Host UT exceeded ${UT_TIMEOUT_SECONDS}s (including collection and execution)" >&2
fi
exit "${status}"
