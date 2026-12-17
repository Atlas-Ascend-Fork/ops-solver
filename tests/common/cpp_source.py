# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Extract brace-balanced C++ function blocks for Host UT source assertions."""

import subprocess


def extract_block(text, signature):
    """Return the source from ``signature`` through its closing brace."""
    start = text.index(signature)
    brace_open = text.index("{", start)
    depth = 0
    for idx in range(brace_open, len(text)):
        depth += (text[idx] == "{") - (text[idx] == "}")
        if depth == 0:
            block_end = idx + 1
            return text[start:block_end]
    raise AssertionError(f"unterminated block for {signature}")


def compile_driver(compiler, driver, binary, optimization, include_dirs=()):
    """Compile a Host driver with -std=c++17 and return the completed process."""
    args = [compiler, "-std=c++17", optimization]
    for directory in include_dirs:
        args += ["-I", str(directory)]
    args += [str(driver), "-o", str(binary)]
    return subprocess.run(args, capture_output=True, text=True, check=False)


CASES_RUNNER_TAIL = """
    int failures = 0;
    for (const auto& tc : cases) {
        failures += CheckCase(tc);
    }
    return failures == 0 ? 0 : 1;
}
"""
