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
mkdir -p build/tests/{op}
printf '#!/bin/bash\\nexit {code}\\n' > build/tests/{op}/{op}_test
chmod +x build/tests/{op}/{op}_test
exit 0
"""

# configure/build succeed without producing the test binary (no SoC gating message)
FAKE_CMAKE_NO_BINARY = """#!/bin/bash
exit 0
"""

FAILING_GEN_DATA = """import os
import sys

# 半成品分布在 input/output/golden 三个目录，模拟生成中途磁盘写满
for name in ("input", "output", "golden"):
    os.makedirs("tests/{op}/data/" + name, exist_ok=True)
    with open("tests/{op}/data/" + name + "/partial.bin", "wb") as handle:
        handle.write(b"\\0" * 4096)
sys.stderr.write("OSError: [Errno 28] No space left on device (simulated)\\n")
sys.exit(1)
"""


def make_repository(
    tmp_path, gen_data=FAILING_GEN_DATA, verify="", test_exit=0, layout=None
):
    """Minimal repository layout that build.sh accepts, with cmake replaced by a stub.

    gen_data / verify are the data scripts' contents; test_exit is the exit code of the
    fake test binary, or None when the cmake stub builds no binary at all. layout is
    (operator, data scripts present, run_tests.sh exit code); None means cgetrs with scripts.
    """
    operator, scripts, runner_exit = layout or (OPERATOR, True, None)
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
    test_dir = tmp_path / "tests" / operator
    test_dir.mkdir(parents=True)
    (test_dir / "CMakeLists.txt").write_text("", encoding="utf-8")
    if scripts:
        data = test_dir / "data"
        data.mkdir()
        (data / "verify_result.py").write_text(verify, encoding="utf-8")
        (data / "gen_data.py").write_text(
            gen_data.format(op=operator), encoding="utf-8"
        )
    if runner_exit is not None:
        (test_dir / "run_tests.sh").write_text(
            f"exit {runner_exit}\n", encoding="utf-8"
        )
    shims = tmp_path / "shims"
    shims.mkdir()
    cmake = shims / "cmake"
    if test_exit is None:
        cmake.write_text(FAKE_CMAKE_NO_BINARY, encoding="utf-8")
    else:
        cmake.write_text(
            FAKE_CMAKE.format(op=operator, code=test_exit), encoding="utf-8"
        )
    cmake.chmod(0o755)
    return tmp_path, shims


@pytest.fixture
def repository(tmp_path):
    """gen_data.py fails half-way: the #945 scenario."""
    return make_repository(tmp_path)


def run_build(root, shims, operator=OPERATOR, soc="ascend910b"):
    """Run `build.sh --run` for one operator in the fake repository; return the completed process."""
    env = dict(
        os.environ,
        PATH=str(shims) + os.pathsep + os.environ.get("PATH", ""),
        ASCEND_HOME_PATH=str(root / "toolkit"),
    )
    return subprocess.run(
        [str(root / "build.sh"), f"--soc={soc}", f"--ops={operator}", "--run"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


@pytest.mark.parametrize(
    ("npu", "device", "expected"),
    [(None, None, "0"), (None, "2", "2"), ("1", "2", "1")],
)
def test_sgetri_basic_uses_selected_device(
    tmp_path, monkeypatch, npu, device, expected
):
    root, shims = make_repository(tmp_path, layout=("sgetri", False, None))
    for key, value in (("NPU_DEVICE_ID", npu), ("DEVICE_ID", device)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    suite = root / "tests/sgetri/st"
    suite.mkdir()
    (suite / "cases.json").write_text("{}")
    runner = root / "tests/common/solver_smoke/runner.py"
    runner.parent.mkdir(parents=True)
    runner.write_text("import sys\nsys.exit(0)\n")
    cmake = shims / "cmake"
    cmake.write_text(
        "#!/bin/bash\nmkdir -p build/tests/sgetri\n"
        "echo '#!/bin/bash' > build/tests/sgetri/sgetri_test\n"
        "echo 'echo \"$@\" > device.log' >> build/tests/sgetri/sgetri_test\n"
        "chmod +x build/tests/sgetri/sgetri_test\n"
    )
    result = run_build(root, shims, "sgetri", soc="ascend950")
    assert result.returncode == 0, result.stderr
    assert (root / "device.log").read_text().strip() == expected


def test_generation_failure_removes_partial_input(repository):
    root, shims = repository

    result = run_build(root, shims)

    assert f"[FAIL] {OPERATOR}_test (test data generation failed)" in result.stdout
    assert result.returncode == 1
    data = root / "tests" / OPERATOR / "data"
    # 半成品目录全部被清理
    for name in ("input", "output", "golden"):
        assert not (data / name).exists(), name
    # 清理只作用于数据目录，提交在仓库里的数据脚本必须原样保留
    for name in ("gen_data.py", "verify_result.py"):
        assert (data / name).is_file(), name


def test_generation_failure_preserves_existing_output(repository):
    root, shims = repository
    data = root / "tests" / OPERATOR / "data"
    output = data / "output"
    output.mkdir()
    notes = output / "notes.txt"
    notes.write_bytes(b"previous run")

    result = run_build(root, shims)

    assert result.returncode == 1
    assert notes.read_bytes() == b"previous run"
    assert not (data / "input").exists()
    assert not (data / "golden").exists()


@pytest.mark.parametrize("test_exit", [0, 3])
def test_run_preserves_existing_golden_directory(tmp_path, test_exit):
    root, shims = make_repository(
        tmp_path, gen_data="", test_exit=test_exit, layout=("cholesky", True, None)
    )
    golden = root / "tests/cholesky/data/golden"
    golden.mkdir()
    notes = golden / "notes.txt"
    notes.write_bytes(b"previous run")

    result = run_build(root, shims, "cholesky", "ascend950")

    assert result.returncode == int(test_exit != 0)
    assert notes.read_bytes() == b"previous run"


# --run 的汇总退出码：任一算子进入 FAILED_OPS 即 exit 1，全部通过为 exit 0
RUN_CASES = [
    ("binary-missing", "", "", None, "[ERROR] Test binary not found", 1),
    ("binary-fails", "", "", 3, f"[FAIL] {OPERATOR}_test", 1),
    (
        "verify-fails",
        "",
        "raise RuntimeError('residual too large')\n",
        0,
        f"[FAIL] {OPERATOR}_test",
        1,
    ),
    ("all-pass", "", "", 0, f"[PASS] {OPERATOR}_test", 0),
]


@pytest.mark.parametrize("case", RUN_CASES, ids=[case[0] for case in RUN_CASES])
def test_summary_exit_code_follows_failed_ops(tmp_path, case):
    _, gen_data, verify, test_exit, expected, exit_code = case
    root, shims = make_repository(
        tmp_path, gen_data=gen_data, verify=verify, test_exit=test_exit
    )

    result = run_build(root, shims)

    assert expected in result.stdout, result.stdout + result.stderr
    assert result.returncode == exit_code, result.stdout + result.stderr


# --run 其余判定分支：回退后失败会被记成通过或跳过。layout = (算子, 是否带数据脚本, run_tests.sh 退出码)
# in-binary-test-fails 用 sgetrf：sgetri_batched 已迁入声明式套件（st/cases.json），
# 不再走 basic 回退分支，声明分支的失败分类由 test_host_solver_smoke.py 覆盖。
BRANCH_CASES = [
    ("runner-fails", ("ccgels", False, 3), 0, "Failed: 1 - ccgels", 1),
    (
        "in-binary-test-fails",
        ("sgetrf", False, None),
        3,
        "[FAIL] sgetrf_test",
        1,
    ),
    (
        "subnormal-pivot-test-missing",
        ("sgetrf", False, None),
        0,
        "[FAIL] sgetrf_subnormal_pivot_test",
        1,
    ),
    ("data-scripts-missing", ("cgetrs", False, None), 0, "Skipped: 1 - cgetrs", 0),
]


@pytest.mark.parametrize("case", BRANCH_CASES, ids=[case[0] for case in BRANCH_CASES])
def test_run_stage_classifies_each_outcome(tmp_path, case):
    _, layout, test_exit, expected, exit_code = case

    result = run_build(
        *make_repository(tmp_path, test_exit=test_exit, layout=layout), layout[0]
    )

    assert expected in result.stdout, result.stdout + result.stderr
    assert result.returncode == exit_code, result.stdout + result.stderr
