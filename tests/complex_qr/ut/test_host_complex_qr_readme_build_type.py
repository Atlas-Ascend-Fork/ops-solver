# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""tests/complex_qr/README.md 构建类型说明守卫。"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CMAKE = ROOT / "CMakeLists.txt"
README = ROOT / "tests" / "complex_qr" / "README.md"
FORCE_RELEASE = re.compile(
    r"if\(\s*NOT\s+CMAKE_CONFIGURATION_TYPES\s+AND\s+CMAKE_BUILD_TYPE"
    r"\s+STREQUAL\s+\"\"\s*\)\s*"
    r"set\(\s*CMAKE_BUILD_TYPE\s+\"Release\"\s+CACHE\s+STRING\b[^)]*\bFORCE\s*\)"
)
EMPTY_FLAG = re.compile(r"-DCMAKE_BUILD_TYPE(?::[A-Za-z]+)?=(?=\s|$)")
EMPTY_CLAIM = re.compile(
    r"\b(?:uses?|using|used)\s+(?:an?\s+)?empty\s+`?CMAKE_BUILD_TYPE`?",
    re.IGNORECASE,
)


def _forces_release_when_empty():
    """根 CMakeLists.txt 是否仍把空的 CMAKE_BUILD_TYPE 强制为 Release。"""
    return FORCE_RELEASE.search(CMAKE.read_text(encoding="utf-8")) is not None


def test_root_cmake_forces_release_for_empty_build_type():
    """根 CMakeLists.txt 仍须在 CMAKE_BUILD_TYPE 为空时强制写入 Release。"""
    assert _forces_release_when_empty(), (
        "根 CMakeLists.txt 不再把空的 CMAKE_BUILD_TYPE 强制为 Release；"
        "若为有意变更，请同步更新本测试与 tests/complex_qr/README.md"
    )


def test_readme_does_not_use_empty_build_type():
    """README 不再传入空的 CMAKE_BUILD_TYPE，正文也不再声称构建使用空值。"""
    if not _forces_release_when_empty():
        pytest.skip("根 CMakeLists.txt 已不把空的 CMAKE_BUILD_TYPE 强制为 Release")
    text = README.read_text(encoding="utf-8")
    assert not EMPTY_FLAG.search(text), "README 仍在传入空的 CMAKE_BUILD_TYPE"
    assert not EMPTY_CLAIM.search(text), (
        "README 正文仍声称构建使用空的 CMAKE_BUILD_TYPE"
    )
