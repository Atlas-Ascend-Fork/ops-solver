# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check UTF-8 file lists passed to the smoke selector CLI."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_smoke_filelist_recognizes_first_operator_path(tmp_path, encoding):
    filelist = tmp_path / "changed.txt"
    filelist.write_text("src/sgetri/sgetri_host.cpp\n", encoding=encoding)
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts/ci/select_ops.py"), str(filelist)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == [
        "reason=selected",
        "ops=sgetri,sgetri_batched,smatinv_batched",
    ]
