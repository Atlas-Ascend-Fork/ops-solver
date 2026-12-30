# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression tests for installing Python dependencies with the selected interpreter."""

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


def run_driver(tmp_path, on_install="", with_pip3=False, with_pip_module=False):
    """Run the real install function with independent Python and pip3 stand-ins."""
    bash = shutil.which("bash")
    if bash is None:
        # 缺少 bash 时守卫无法执行，不能以 skip 伪装成通过
        pytest.fail("bash is required to source install_deps.sh")
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir(exist_ok=True)
    for tool in ("dirname", "chmod"):  # pip3 stays absent unless with_pip3
        shutil.copy2(shutil.which(tool), binary_dir / tool)
    python = binary_dir / "python3"
    python.write_text(
        '#!/bin/bash\n[[ "$*" == "-m pip --version" && -f "$BIN/pip-ready" ]]\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    if with_pip_module:
        (binary_dir / "pip-ready").touch()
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


def test_missing_module_bootstraps_pip_even_when_pip3_exists(tmp_path):
    result = run_driver(tmp_path, on_install=': > "$BIN/pip-ready"', with_pip3=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "pip is missing for python3, installing python3-pip" in result.stdout
    assert "[run_command] sudo dnf install -y python3-pip" in result.stdout
    assert "Installing Python dependencies from" in result.stdout
    assert "exit=0" in result.stdout


def test_pip_module_still_missing_after_install_fails_loudly(tmp_path):
    result = run_driver(tmp_path, on_install="true")

    output = result.stdout + result.stderr
    assert "pip is still missing for python3 after installation" in output
    # the script exits from inside install_python_deps, so no trailing "exit=" line is printed
    assert result.returncode == 1
    assert "exit=0" not in result.stdout


def test_existing_pip_module_skips_bootstrap_without_pip3_launcher(tmp_path):
    result = run_driver(tmp_path, with_pip_module=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "[run_command] sudo dnf install -y python3-pip" not in result.stdout
    assert "Installing Python dependencies from" in result.stdout


def test_dependencies_use_selected_python_when_pip3_is_also_in_path(tmp_path):
    result = run_driver(tmp_path, with_pip3=True, with_pip_module=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[run_command] python3 -m pip install -r" in result.stdout


# ---------------------------------------------------------------------------
# 其余安装器的守卫：pigz 的 tty 询问（#357）、openEuler 的 patch 分支（#359）、LAPACK 安装后复查、
# version_ge 的预发布版本判定。真实脚本被 source 后单独调用：command -v / cmake 由函数与
# PATH 桩隔离，run_command 只记录，不会调用任何包管理器。
# ---------------------------------------------------------------------------
FUNCTION_DRIVER = """set +eu
source "$SCRIPT"
OS=euler; PKG_MANAGER=dnf
command() {
    if [ "$1" = -v ] && [ -n "$NO_CMAKE" ] && [ "$2" = cmake ]; then
        return 127
    fi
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
# cmake 桩：标记文件出现（模拟包管理器安装成功）后 find_package(LAPACK) 才成功；
# 只关心退出码，真实 CMake 探针在 install_lapack 内调用。
CMAKE_STUB = (
    "#!/bin/bash\n"
    'if [ "$1" = --version ]; then echo "cmake version 3.20.5"; exit 0; fi\n'
    'printf "%s\\n" "$@" >> "$ARGS_FILE"\n'
    'src=""; build=""\n'
    'while [ "$#" -gt 0 ]; do\n'
    '  case "$1" in -S) src="$2"; shift ;; -B) build="$2"; shift ;; esac\n'
    "  shift\n"
    "done\n"
    'if [ "${CMAKE_MODE:-}" = "toolchain" ]; then\n'
    '  echo "No CMAKE_C_COMPILER could be found." >&2\n'
    "  exit 1\n"
    "fi\n"
    'if [ -z "$src" ] || [ -z "$build" ]; then\n'
    '  echo "cmake stub: missing -S/-B" >&2\n'
    "  exit 1\n"
    "fi\n"
    'grep -q "find_package(LAPACK REQUIRED)" "$src/CMakeLists.txt" || {\n'
    '  echo "cmake stub: probe CMakeLists missing find_package(LAPACK REQUIRED)" >&2\n'
    "  exit 1\n"
    "}\n"
    'mkdir -p "$build"\n'
    'if [ -e "$MARKER" ]; then exit 0; fi\n'
    'echo "Could NOT find BLAS (missing libblas.so)" >&2\n'
    "exit 1\n"
)


def run_function(
    tmp_path,
    function,
    tool="",
    keep_missing=False,
    fail_install=False,
    no_cmake=False,
    mktemp_fails=False,
    cmake_mode="",
):
    """Call one installer of the real install_deps.sh; the tool named by `tool` is missing until installed."""
    shims = tmp_path / "shims"
    shims.mkdir(exist_ok=True)
    (shims / "cmake").write_text(CMAKE_STUB, encoding="utf-8")
    (shims / "cmake").chmod(0o755)
    if mktemp_fails:
        (shims / "mktemp").write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
        (shims / "mktemp").chmod(0o755)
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
            NO_CMAKE="1" if no_cmake else "",
            MKTEMP_FAILS="1" if mktemp_fails else "",
            CMAKE_MODE=cmake_mode,
            ARGS_FILE=str(tmp_path / "cmake-args.txt"),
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
    # 包管理器调用"成功"但 find_package(LAPACK) 仍失败：不得报告安装成功（#373）
    failed = run_function(tmp_path, "install_lapack", keep_missing=True)
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "LAPACK installation failed" in failed.stdout
    assert "LAPACK installed successfully" not in failed.stdout
    # 探针失败时的 cmake 原始诊断必须可见，不能把真实原因吞掉（#1155 评审意见）
    assert "Could NOT find BLAS" in failed.stdout + failed.stderr

    installed = run_function(tmp_path, "install_lapack")
    assert installed.returncode == 0, installed.stdout + installed.stderr
    assert "[run_command] sudo dnf install -y lapack-devel" in installed.stdout
    assert "LAPACK installed successfully" in installed.stdout
    # 桩记录真实入参并校验探针源文件，确认 -S/-B 与 find_package(LAPACK REQUIRED) 被覆盖
    args = (tmp_path / "cmake-args.txt").read_text(encoding="utf-8").splitlines()
    assert "-S" in args and "-B" in args, args
    assert any(path.endswith("/build") for path in args), args


def test_lapack_probe_missing_cmake_is_reported_as_toolchain_error(tmp_path):
    # cmake 缺失是工具链问题，不能误报成 "LAPACK installation failed"
    result = run_function(tmp_path, "install_lapack", no_cmake=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "cmake is not available" in result.stdout + result.stderr
    assert "Cannot verify LAPACK" in result.stdout + result.stderr
    assert "LAPACK installation failed" not in result.stdout


def test_lapack_probe_config_failure_is_reported_as_toolchain_error(tmp_path):
    # 编译器缺失等 CMake 配置错误不是 LAPACK 缺失，不能调用包管理器安装
    result = run_function(tmp_path, "install_lapack", cmake_mode="toolchain")
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "Cannot verify LAPACK" in output
    assert "No CMAKE_C_COMPILER could be found." in output
    assert "LAPACK installation failed" not in result.stdout
    assert "[run_command] sudo dnf install -y lapack-devel" not in result.stdout


def test_lapack_probe_tempdir_failure_has_its_own_diagnostic(tmp_path):
    # mktemp 失败是环境问题，不能提示用户去修 CMake 工具链
    result = run_function(tmp_path, "install_lapack", mktemp_fails=True)
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "failed to create a temporary probe directory" in output
    assert "fix the CMake toolchain" not in output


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


@pytest.mark.parametrize("keep_missing", [False, True])
def test_installed_cmake_does_not_skip_missing_make(tmp_path, keep_missing):
    result = run_function(
        tmp_path, "install_cmake", tool="make", keep_missing=keep_missing
    )
    output = result.stdout + result.stderr
    assert "[run_command] sudo dnf install -y make" in output
    assert result.returncode == int(keep_missing), output
    if keep_missing:
        assert "Make installation failed" in output
    else:
        assert "CMake meets requirements" in output


def test_macos_python_uses_homebrew_prefix(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python_prefix = tmp_path / "custom Homebrew" / "opt" / "python@3.10"
    brew_bin = python_prefix / "libexec" / "bin"
    brew_bin.mkdir(parents=True)
    brew = bin_dir / "brew"
    brew.write_text(
        '#!/bin/bash\n[[ "$*" == "--prefix python@3.10" ]] || exit 7\nprintf "%s\\n" "$BREW_PREFIX"\n'
    )
    brew.chmod(0o755)
    executable = brew_bin / "python3"
    executable.write_text('#!/bin/bash\nprintf "Python 3.10.22\\n"\n')
    executable.chmod(0o755)
    # Emulate the missing/older interpreter before Homebrew installation.
    old_python = bin_dir / "python3"
    old_python.write_text('#!/bin/bash\nprintf "Python 3.6.0\\n"\n')
    old_python.chmod(0o755)

    zshrc = tmp_path / ".zshrc"
    install = 'source "$1"; OS=macos; run_command() { :; }; install_python; command -v python3'
    result = subprocess.run(
        [shutil.which("bash"), "-c", install, "bash", str(ROOT / "install_deps.sh")],
        capture_output=True,
        text=True,
        env=dict(
            os.environ,
            HOME=str(tmp_path),
            BREW_PREFIX=str(python_prefix),
            PATH=f"{bin_dir}:{os.environ['PATH']}",
        ),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == str(executable)
    assert str(brew_bin).replace(" ", "\\ ") in zshrc.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# GCC/G++ 依赖判定（#1188）：只有 gcc 没有 g++ 时不能判定依赖满足；检查与复查
# 都必须探测 CMake 实际会采用的编译器（CC/CXX 已设置时优先），否则 devtoolset、
# macOS brew gcc@11 这类「安装分支导出 CC/CXX」的场景会把成功安装误判为失败。
# ---------------------------------------------------------------------------
GCC_DRIVER = """set +eu
source "$SCRIPT"
OS=euler; PKG_MANAGER=dnf
command() {
    # 编译器在否只由桩目录决定，不依赖宿主是否装有 gcc/g++；
    # CC/CXX 等其它探测仍走真实 command
    if [ "$1" = -v ] && [ "$2" = gcc ]; then
        [ -e "$SHIMS/gcc" ] && return 0 || return 127
    fi
    if [ "$1" = -v ] && [ "$2" = g++ ]; then
        [ -e "$SHIMS/g++" ] && return 0 || return 127
    fi
    builtin command "$@"
}
run_command() {
    echo "[run_command] $*"
    if [ -n "${EXPORT_CC:-}" ]; then
        export CC="$EXPORT_CC"
        export CXX="$EXPORT_CXX"
    fi
    return 0
}
$FUNCTION < /dev/null
status=$?
echo "exit=$status"
exit "$status"
"""


def run_gcc(tmp_path, stubs, env_extra=None):
    """Run the real install_gcc with compiler stand-ins (name -> --version line)."""
    bash = shutil.which("bash")
    if bash is None:
        # 缺少 bash 时守卫无法执行，不能以 skip 伪装成通过
        pytest.fail("bash is required to source install_deps.sh")
    shims = tmp_path / "shims"
    shims.mkdir(exist_ok=True)
    for name, version_line in stubs.items():
        stub = shims / name
        stub.write_text(
            "#!/bin/bash\n"
            'if [ "$1" = --version ]; then printf "%s\\n" "'
            + version_line
            + '"; exit 0; fi\n'
            "exit 127\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)
    script = tmp_path / "install_deps.sh"
    shutil.copyfile(ROOT / "install_deps.sh", script)
    driver = tmp_path / "gcc-driver.sh"
    driver.write_text(GCC_DRIVER, encoding="utf-8")
    env = {
        key: value.format(shims=shims.as_posix()) if isinstance(value, str) else value
        for key, value in (env_extra or {}).items()
    }
    return subprocess.run(
        [bash, str(driver)],
        cwd=str(tmp_path),
        env=dict(
            os.environ,
            SCRIPT=str(script),
            FUNCTION="install_gcc",
            SHIMS=shims.as_posix(),
            PATH=os.pathsep.join([str(shims), os.environ.get("PATH", "")]),
            **env,
        ),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_gcc_only_host_falls_back_to_installing_gpp(tmp_path):
    # 只有 gcc 没有 g++：前置检查不能判定依赖满足，必须进入安装分支；
    # 复查仍缺 g++ 时以失败退出，不能把「仅 gcc」误报为就绪（#1188）
    result = run_gcc(tmp_path, {"gcc": "gcc (GCC) 9.3.0 20200312, version 9.3.0"})
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "Current GCC version: 9.3.0" in output
    assert "G++ version: missing" in output
    assert "[run_command] sudo dnf install -y gcc gcc-c++" in output
    assert "GCC/G++ installation failed" in output
    assert "installed successfully" not in output


def test_gcc_recheck_uses_compilers_exported_by_the_install_branch(tmp_path):
    # 安装分支导出 CC/CXX（devtoolset、macOS brew gcc@11）后，复查必须按导出的
    # 编译器判定：macOS 上裸 g++ 指向 Apple clang（版本探测为空），沿用裸命令名
    # 会把一次成功的安装上报为失败（!1345 检视意见）
    result = run_gcc(
        tmp_path,
        {
            "gcc": "Apple clang version 15.0.0",
            "g++": "Apple clang version 15.0.0",
            "gcc-11": "gcc-11 (Homebrew GCC 11.4.0_2) 11.4.0",
            "g++-11": "g++-11 (Homebrew GCC 11.4.0_2) 11.4.0",
        },
        env_extra={"EXPORT_CC": "{shims}/gcc-11", "EXPORT_CXX": "{shims}/g++-11"},
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[run_command] sudo dnf install -y gcc gcc-c++" in output
    assert "GCC/G++ installed successfully (11.4.0/11.4.0)" in output


def test_gcc_precheck_honors_cc_cxx_overrides(tmp_path):
    # 前置检查探测 CMake 实际会采用的编译器：CC/CXX 已设置时优先按其判定，
    # 不再重复触发安装分支
    result = run_gcc(
        tmp_path,
        {
            "gcc-11": "gcc-11 (Homebrew GCC 11.4.0_2) 11.4.0",
            "g++-11": "g++-11 (Homebrew GCC 11.4.0_2) 11.4.0",
        },
        env_extra={"CC": "{shims}/gcc-11", "CXX": "{shims}/g++-11"},
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "GCC/G++ versions meet requirements (11.4.0/11.4.0)" in output
    assert "[run_command]" not in output


@pytest.mark.parametrize(
    ("gcc_banner", "gxx_banner", "expected_ver"),
    [
        ("gcc (GCC) 4.8.5 20150623", "g++ (GCC) 4.8.5 20150623", "4.8.5"),
        (
            "gcc (GCC) 4.8.5 20150623 (Red Hat 4.8.5-44)",
            "g++ (GCC) 4.8.5 20150623 (Red Hat 4.8.5-44)",
            "4.8.5",
        ),
        (
            "gcc (Debian 6.3.0-18+deb9u1) 6.3.0 20170516",
            "g++ (Debian 6.3.0-18+deb9u1) 6.3.0 20170516",
            "6.3.0",
        ),
    ],
)
def test_gcc_banner_date_and_distro_suffix_are_not_misread_as_version(
    tmp_path, gcc_banner, gxx_banner, expected_ver
):
    # RHEL/Debian 的 GCC --version 首行常见 "4.8.5 20150623" 或 "(Red Hat 4.8.5-44)"：
    # 用 awk '$NF' 会把构建日期 20150623 当作版本号并误判满足 >= 7.3.0
    result = run_gcc(
        tmp_path,
        {
            "gcc": gcc_banner,
            "g++": gxx_banner,
        },
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert f"Current GCC version: {expected_ver}, G++ version: {expected_ver}" in output
    assert "[run_command] sudo dnf install -y gcc gcc-c++" in output
    assert f"current: {expected_ver}/{expected_ver}" in output


def test_gcc_cross_triple_banner_is_parsed(tmp_path):
    result = run_gcc(
        tmp_path,
        {
            "aarch64-linux-gnu-gcc": "aarch64-linux-gnu-gcc (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0",
            "aarch64-linux-gnu-g++": "aarch64-linux-gnu-g++ (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0",
        },
        env_extra={
            "CC": "{shims}/aarch64-linux-gnu-gcc",
            "CXX": "{shims}/aarch64-linux-gnu-g++",
        },
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "GCC/G++ versions meet requirements (11.4.0/11.4.0)" in output
    assert "[run_command]" not in output


def _run_broken_probe_under_pipefail(tmp_path, stubs, cmd_names, call):
    bash = shutil.which("bash")
    if bash is None:
        pytest.fail("bash is required to source install_deps.sh")
    shims = tmp_path / "shims"
    shims.mkdir(exist_ok=True)
    flag = tmp_path / "installed"
    for name, good in stubs.items():
        stub = shims / name
        stub.write_text(
            f"#!/bin/bash\n"
            f'if [ -f "{flag.as_posix()}" ]; then printf "%s\\n" "{good}"; exit 0; fi\n'
            f'echo "broken shim" >&2\n'
            f"exit 1\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)
    script = tmp_path / "install_deps.sh"
    shutil.copyfile(ROOT / "install_deps.sh", script)
    checks = " || ".join(f'[ "$2" = "{n}" ]' for n in cmd_names)
    driver = tmp_path / "strict-driver.sh"
    driver.write_text(
        "set -euo pipefail\n"
        'source "$SCRIPT"\n'
        "OS=euler; PKG_MANAGER=dnf; PIGZ_SKIPPED=false\n"
        "command() {\n"
        f'    if [ "$1" = -v ] && ( {checks} ); then return 0; fi\n'
        '    if [ "$1" = -v ] && [ "$2" = make ]; then return 0; fi\n'
        '    builtin command "$@"\n'
        "}\n"
        'run_command() { echo "[run_command] $*"; : > "$FLAG"; }\n'
        f"{call}\n",
        encoding="utf-8",
    )
    return subprocess.run(
        [bash, str(driver)],
        cwd=str(tmp_path),
        env=dict(
            os.environ,
            SCRIPT=str(script),
            FLAG=flag.as_posix(),
            PATH=os.pathsep.join([str(shims), os.environ.get("PATH", "")]),
        ),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize(
    ("func", "tool", "banner", "expected_msg"),
    [
        ("install_python", "python3", "Python 3.10.12", "Python installed successfully (3.10.12)"),
        ("install_cmake", "cmake", "cmake version 3.22.1", "CMake installed successfully (3.22.1)"),
        ("install_pigz", "pigz", "pigz 2.6", "pigz installed successfully"),
    ],
)
def test_broken_version_probe_does_not_abort_under_pipefail(
    tmp_path, func, tool, banner, expected_msg
):
    # install_deps.sh 全局开启 set -euo pipefail；已有二进制 --version 返回非零时，
    # 不应直接中断脚本，而应回退进入安装分支
    result = _run_broken_probe_under_pipefail(tmp_path, {tool: banner}, [tool], f"{func} < /dev/null")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[run_command]" in output
    assert expected_msg in output


def test_broken_gcc_version_probe_does_not_abort_under_pipefail(tmp_path):
    result = _run_broken_probe_under_pipefail(
        tmp_path,
        {"gcc": "gcc (GCC) 10.3.1", "g++": "g++ (GCC) 10.3.1"},
        ["gcc", "g++"],
        "install_gcc < /dev/null",
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Current GCC version: missing, G++ version: missing" in output
    assert "GCC/G++ installed successfully (10.3.1/10.3.1)" in output
