# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""build.sh --run must drop half-generated fixtures when gen_data.py fails (#945)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPERATOR = "cgetrs"

FAKE_CMAKE = """#!/bin/bash
# build.sh only needs configure/build to succeed; provide the test binary it looks for.
mkdir -p build/test/{op}
printf '#!/bin/bash\\nexit 0\\n' > build/test/{op}/{op}_test
chmod +x build/test/{op}/{op}_test
exit 0
"""

FAILING_GEN_DATA = """import os
import sys

# 半成品分布在 input/output/golden 三个目录，模拟生成中途磁盘写满
for name in ("input", "output", "golden"):
    os.makedirs("test/{op}/data/" + name, exist_ok=True)
    with open("test/{op}/data/" + name + "/partial.bin", "wb") as handle:
        handle.write(b"\\0" * 4096)
sys.stderr.write("OSError: [Errno 28] No space left on device (simulated)\\n")
sys.exit(1)
"""


@pytest.fixture
def repository(tmp_path):
    """Minimal repository layout that build.sh accepts, with cmake replaced by a stub."""
    # build.sh is executed through its shebang and cmake is a stub, so only bash is required
    if shutil.which("bash") is None:
        pytest.skip("bash is required to drive build.sh")
    (tmp_path / "cmake").mkdir()
    (tmp_path / "include").mkdir()
    (tmp_path / "src").mkdir()
    script = tmp_path / "build.sh"
    shutil.copyfile(ROOT / "build.sh", script)
    # run the script through its own shebang instead of spawning a shell explicitly
    script.chmod(0o755)
    shutil.copyfile(ROOT / "CMakeLists.txt", tmp_path / "CMakeLists.txt")
    data = tmp_path / "test" / OPERATOR / "data"
    data.mkdir(parents=True)
    (tmp_path / "test" / OPERATOR / "CMakeLists.txt").write_text("", encoding="utf-8")
    (data / "verify_result.py").write_text("", encoding="utf-8")
    (data / "gen_data.py").write_text(
        FAILING_GEN_DATA.format(op=OPERATOR), encoding="utf-8"
    )
    shims = tmp_path / "shims"
    shims.mkdir()
    cmake = shims / "cmake"
    cmake.write_text(FAKE_CMAKE.format(op=OPERATOR), encoding="utf-8")
    cmake.chmod(0o755)
    return tmp_path, shims


def test_generation_failure_removes_partial_input(repository):
    root, shims = repository

    env = dict(os.environ, PATH=str(shims) + os.pathsep + os.environ.get("PATH", ""))
    result = subprocess.run(
        [
            str(root / "build.sh"),
            "--soc=ascend910b",
            f"--ops={OPERATOR}",
            "--run",
        ],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert f"[FAIL] {OPERATOR}_test (test data generation failed)" in result.stdout
    data = root / "test" / OPERATOR / "data"
    # 半成品目录全部被清理
    for name in ("input", "output", "golden"):
        assert not (data / name).exists(), name
    # 清理只作用于数据目录，提交在仓库里的数据脚本必须原样保留
    for name in ("gen_data.py", "verify_result.py"):
        assert (data / name).is_file(), name
