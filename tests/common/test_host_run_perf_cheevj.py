# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check cheevj performance input generation without a device."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("golden_rc", [0, 7])
def test_cheevj_generates_input_before_benchmark(tmp_path, golden_rc):
    bash = shutil.which("bash") or pytest.skip("Bash is required")
    script = tmp_path / "scripts/ci/run_perf.sh"
    golden = tmp_path / "tests/cheevj/st/golden.py"
    benchmark = tmp_path / "build/tests/cheevj/cheevj_benchmark"
    for path in (script, golden, benchmark):
        path.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/ci/run_perf.sh", script)
    golden.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "matrix = Path('tests/cheevj/assets/data/input/A_gm.bin')\n"
        "matrix.parent.mkdir(parents=True)\n"
        "matrix.write_text(' '.join(sys.argv[1:]))\n"
        f"sys.exit({golden_rc})\n",
        encoding="utf-8",
    )
    benchmark.write_bytes(
        b'#!/bin/bash\necho "$*" > benchmark.args\ncat tests/cheevj/assets/data/input/A_gm.bin\n'
    )
    benchmark.chmod(0o755)

    run = subprocess.run(
        [bash, "scripts/ci/run_perf.sh", "cheevj"],
        cwd=tmp_path,
        env=dict(os.environ, PYTHON=sys.executable, DEVICE_ID="3"),
        capture_output=True,
        text=True,
    )
    args = tmp_path / "benchmark.args"
    if golden_rc:
        assert run.returncode == 1
        assert f"rc={golden_rc}" in run.stderr
        assert not args.exists()
    else:
        assert run.returncode == 0, run.stdout + run.stderr
        assert "1024 V L 42 random_hermitian" in run.stdout
        assert args.read_text().strip() == "3 1024 V L 10 30"
