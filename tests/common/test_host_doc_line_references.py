# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""docs/zh 与 docs/en 返回值表中的源码行号引用守卫（issue #763）。"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# (文档, 源文件, 引用首行, 期望子串)：子串须出现在引用行 ±TOLERANCE 行内，
# 源码插入/删除导致引用漂移超出容差即红，提示维护者同步文档。
# 文档一侧填 zh 原文；en 镜像携带同一组行号引用，由 _mirrored_docs 自动纳入，
# 单侧漂移即红（en 侧曾长期无守卫，漂移不会被发现）。
REFERENCES = [
    (
        "docs/zh/cgetrf.md",
        "src/utils/complex_solver_host.h",
        88,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetrf.md",
        "src/utils/complex_solver_host.h",
        95,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetrf.md",
        "src/utils/complex_solver_host.h",
        116,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetri.md",
        "src/utils/complex_solver_host.h",
        88,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetri.md",
        "src/utils/complex_solver_host.h",
        116,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    ("docs/zh/cgetri.md", "src/utils/complex_solver_host.h", 141, "CompleteGetri"),
    (
        "docs/zh/cgetri_batched.md",
        "src/utils/complex_solver_host.h",
        88,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetri_batched.md",
        "src/utils/complex_solver_host.h",
        116,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cgetri_batched.md",
        "src/utils/complex_solver_host.h",
        293,
        "aclrtMemcpyAsync",
    ),
    (
        "docs/zh/cmatinv_batched.md",
        "src/utils/complex_solver_host.h",
        88,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cmatinv_batched.md",
        "src/utils/complex_solver_host.h",
        116,
        "ACLSOLVER_STATUS_INTERNAL_ERROR",
    ),
    (
        "docs/zh/cmatinv_batched.md",
        "src/utils/complex_solver_host.h",
        293,
        "aclrtMemcpyAsync",
    ),
    (
        "docs/zh/sgels.md",
        "src/sgels/arch35/sgels_host.cpp",
        163,
        "aclsolverSSgels_bufferSize: handle is",
    ),
    (
        "docs/zh/sgels.md",
        "src/sgels/arch35/sgels_host.cpp",
        294,
        "aclsolverSSgels: handle is nullptr",
    ),
    (
        "docs/zh/sgetrf.md",
        "src/sgetrf/sgetrf_host.cpp",
        86,
        "real_lu::Device(info) ? 0 : 7",
    ),
    (
        "docs/zh/sgetri.md",
        "src/sgetri/sgetri_host.cpp",
        61,
        "real_lu::Device(info) ? 0 : 7",
    ),
    (
        "docs/zh/sgetri_batched.md",
        "src/utils/real_lu_common.h",
        35,
        "batch > 0 && !Device(info)",
    ),
    (
        "docs/zh/smatinv_batched.md",
        "src/utils/real_lu_common.h",
        35,
        "batch > 0 && !Device(info)",
    ),
    ("docs/zh/sorgqr.md", "src/sorgqr/arch35/sorgqr_host.cpp", 146, "(void)handle"),
    ("docs/zh/sormqr.md", "src/sormqr/arch35/sormqr_host.cpp", 153, "(void)handle"),
    ("docs/zh/xlarft.md", "src/xlarft/arch35/xlarft_host.cpp", 125, "(void)handle"),
]
TOLERANCE = 2


def _reference_ids():
    """每条引用的用例 id：<文档名>:<行号>。"""
    ids = []
    for doc, _source, line, _expected in REFERENCES:
        ids.append(f"{Path(doc).stem}:{line}")
    return ids


def _mirrored_docs(doc):
    """zh 原文与其 en 镜像：行号引用两侧成对出现，只守卫单侧会放走另一侧的漂移。"""
    mirror = "docs/en/" + Path(doc).relative_to("docs/zh").as_posix()
    assert (ROOT / mirror).is_file(), f"{mirror} 缺失：带行号引用的文档须中英成对"
    return doc, mirror


@pytest.mark.parametrize(
    "doc, source, line, expected", REFERENCES, ids=_reference_ids()
)
def test_doc_line_reference_still_points_at_expected_code(doc, source, line, expected):
    name = Path(source).name
    for target in _mirrored_docs(doc):
        text = (ROOT / target).read_text(encoding="utf-8")
        assert name in text and f":{line}" in text, (
            f"{target} 不再引用 {name}:{line}，请同步 REFERENCES 表"
        )
    lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
    low = max(0, line - 1 - TOLERANCE)
    window = lines[low:line + TOLERANCE]  # fmt: off
    assert any(expected in candidate for candidate in window), (
        f"{doc} 引用 {name}:{line}，但该行 ±{TOLERANCE} 行内找不到「{expected}」——源码已漂移，请更新文档行号"
    )
