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


# ---------------------------------------------------------------------------
# 其余安装器的守卫：pigz 的 tty 询问（#357）、openEuler 的 patch 分支（#359）、LAPACK 安装后复查、
# version_ge 的预发布版本判定。真实脚本被 source 后单独调用：command -v / ldconfig 由函数与
# PATH 桩隔离，run_command 只记录，不会调用任何包管理器。
# ---------------------------------------------------------------------------
FUNCTION_DRIVER = """set +eu
source "$SCRIPT"
OS=euler; PKG_MANAGER=dnf
command() {
    if [ "$1" = -v ] && [ -n "$TOOL" ] && [ "$2" = "$TOOL" ]; then
        [ -e "$MARKER" ] && echo "$2" || return 127
    else
        builtin command "$@"
    fi
}
if [[ -n "${FAIL_INSTALL:-}" ]]; then
    sudo() { echo "no match for pigz" >&2; return 42; }
else
    run_command() { echo "[run_command] $*"; [ -n "${KEEP_MISSING:-}" ] || : > "$MARKER"; }
fi
$FUNCTION < /dev/null
status=$?
echo "exit=$status"
echo "pigz_skipped=$PIGZ_SKIPPED"
exit "$status"
"""
# ldconfig 桩：标记文件出现（模拟包管理器安装成功）后才报告 liblapack.so
LDCONFIG_STUB = (
    "#!/bin/bash\n"
    '[ -e "$MARKER" ] && printf "\\tliblapack.so.3 (libc6,x86-64) => /usr/lib/liblapack.so.3\\n"\n'
    "exit 0\n"
)


def run_function(tmp_path, function, tool="", keep_missing=False, fail_install=False):
    """Call one installer of the real install_deps.sh; the tool named by `tool` is missing until installed."""
    shims = tmp_path / "shims"
    shims.mkdir(exist_ok=True)
    (shims / "ldconfig").write_text(LDCONFIG_STUB, encoding="utf-8")
    (shims / "ldconfig").chmod(0o755)
    if tool == "pigz":
        pigz = shims / "pigz"
        pigz.write_text('#!/bin/bash\nprintf "pigz 2.8\\n"\n', encoding="utf-8")
        pigz.chmod(0o755)
    script = tmp_path / "install_deps.sh"
    shutil.copyfile(ROOT / "install_deps.sh", script)
    driver = tmp_path / "function.sh"
    driver.write_text(FUNCTION_DRIVER, encoding="utf-8")
    return subprocess.run(
        [shutil.which("bash"), str(driver)],
        cwd=str(tmp_path),
        env=dict(
            os.environ,
            SCRIPT=str(script),
            MARKER=str(tmp_path / "installed"),
            TOOL=tool,
            FUNCTION=function,
            KEEP_MISSING="1" if keep_missing else "",
            FAIL_INSTALL="1" if fail_install else "",
            PATH=str(shims) + os.pathsep + os.environ.get("PATH", ""),
        ),
        input="",
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_pigz_prompt_is_skipped_when_stdin_is_not_a_tty(tmp_path):
    # 非交互 stdin 下 read 遇 EOF 会触发 errexit（#357）：必须跳过询问继续安装
    result = run_function(tmp_path, "install_pigz", tool="pigz")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[run_command] sudo dnf install -y pigz" in result.stdout
    assert "pigz installed successfully" in result.stdout


def test_unavailable_pigz_does_not_abort_dependency_installation(tmp_path):
    result = run_function(tmp_path, "install_pigz", tool="pigz", fail_install=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no match for pigz" in result.stdout
    assert "pigz installation failed, can be ignored" in result.stdout
    assert "pigz_skipped=true" in result.stdout


def test_patch_is_installed_on_openeuler(tmp_path):
    # openEuler/EulerOS 由 dnf 安装（#359）：缺分支时未预装 patch 的环境直接失败退出
    result = run_function(tmp_path, "install_patch", tool="patch")
    assert "[run_command] sudo dnf install -y patch" in result.stdout
    assert "patch installed successfully" in result.stdout


def test_lapack_installation_is_rechecked_after_the_package_manager_call(tmp_path):
    # 包管理器调用"成功"但 liblapack.so 仍不存在：不得报告安装成功（#373）
    failed = run_function(tmp_path, "install_lapack", keep_missing=True)
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "LAPACK installation failed" in failed.stdout
    assert "LAPACK installed successfully" not in failed.stdout

    installed = run_function(tmp_path, "install_lapack")
    assert installed.returncode == 0, installed.stdout + installed.stderr
    assert "[run_command] sudo dnf install -y lapack-devel" in installed.stdout
    assert "LAPACK installed successfully" in installed.stdout


def test_prerelease_version_does_not_satisfy_a_release_requirement(tmp_path):
    # 当前版本是 rc / alpha 预发布而要求是正式版时必须判"不满足"，否则跳过安装或升级
    for current, satisfied in (
        ("3.18.0.rc1", False),
        ("3.18.0.alpha001", False),
        ("3.18.0", True),
    ):
        result = run_function(tmp_path, f"version_ge {current} 3.18.0")
        assert (result.returncode == 0) is satisfied, (
            current + "\n" + result.stdout + result.stderr
        )
