# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""install_deps.sh installs python3-pip when pip3 is missing and fails loudly if it stays missing (#911)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER = """set +eu
source "$SCRIPT"
OS=euler; PKG_MANAGER=dnf
run_command() { echo "[run_command] $*"; case "$*" in *"install -y python3-pip"*) eval "$ON_INSTALL" ;; esac; }
PATH="$BIN"
install_python_deps
echo "exit=$?"
"""


def run_driver(tmp_path, on_install="", with_pip3=False):
    """Run install_python_deps from the real script with a PATH that has no pip3 unless requested."""
    bash = shutil.which("bash")
    if bash is None:
        # 缺少 bash 时守卫无法执行，不能以 skip 伪装成通过
        pytest.fail("bash is required to source install_deps.sh")
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir(exist_ok=True)
    for tool in ("dirname", "chmod"):  # pip3 stays absent unless with_pip3
        shutil.copy2(shutil.which(tool), binary_dir / tool)
    if with_pip3:
        pip3 = binary_dir / "pip3"
        pip3.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        pip3.chmod(0o755)
    script = tmp_path / "install_deps.sh"
    shutil.copyfile(ROOT / "install_deps.sh", script)
    shutil.copyfile(ROOT / "requirements.txt", tmp_path / "requirements.txt")
    driver = tmp_path / "driver.sh"
    driver.write_text(DRIVER, encoding="utf-8")
    # 以真实环境为基底（保留 HOME 等变量），仅把 PATH 中含 pip3 的目录剔除，
    # 这样被测函数看到的命令环境与真实安装流程一致，只是 pip3 缺失
    kept = [
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry and not (Path(entry) / "pip3").exists()
    ]
    env = dict(
        os.environ,
        SCRIPT=str(script),
        BIN=str(binary_dir),
        ON_INSTALL=on_install,
        PATH=os.pathsep.join([str(binary_dir), *kept]),
    )
    return subprocess.run(
        [bash, str(driver)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_missing_pip3_installs_python3_pip_first(tmp_path):
    create_pip3 = 'printf "#!/bin/bash\\nexit 0\\n" > "$BIN/pip3"; chmod +x "$BIN/pip3"'

    result = run_driver(tmp_path, on_install=create_pip3)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pip3 not found, installing python3-pip" in result.stdout
    assert "[run_command] sudo dnf install -y python3-pip" in result.stdout
    assert "Installing Python dependencies from" in result.stdout
    assert "exit=0" in result.stdout


def test_pip3_still_missing_after_install_fails_loudly(tmp_path):
    result = run_driver(tmp_path, on_install="true")

    output = result.stdout + result.stderr
    assert "pip3 is still missing after the installation attempt" in output
    # the script exits from inside install_python_deps, so no trailing "exit=" line is printed
    assert result.returncode == 1
    assert "exit=0" not in result.stdout


def test_existing_pip3_skips_the_install_step(tmp_path):
    result = run_driver(tmp_path, with_pip3=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pip3 not found, installing python3-pip" not in result.stdout
    assert "Installing Python dependencies from" in result.stdout
