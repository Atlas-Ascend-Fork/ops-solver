# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Real CPack External and pinned makeself; the payload is an opaque Host fixture."""

import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

try:
    from cmake import CMAKE_BIN_DIR
except ImportError:  # Repo-root cmake/ shadows the package when absent.
    CMAKE_BIN_DIR = None


ROOT = Path(__file__).resolve().parents[2]

CMAKE_BINARIES_MISSING = (
    "cmake and cpack not found; install requirements.txt or add them to PATH"
)
MAKESELF_MISSING = (
    "makeself.sh not found; set SOLVER_MAKESELF_PATH to a directory containing "
    "makeself.sh"
)


def _cmake_tools_run(binaries):
    for name in ("cmake", "cpack"):
        run = subprocess.run(
            [str(binaries / name), "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        if run.returncode != 0:
            return False
    return True


def _cmake_binaries():
    candidates = []
    if CMAKE_BIN_DIR:
        candidates.append(Path(CMAKE_BIN_DIR))
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if directory:
            candidates.append(Path(directory))
    for binaries in candidates:
        if (binaries / "cmake").is_file() and (binaries / "cpack").is_file():
            if _cmake_tools_run(binaries):
                return binaries
    return None


def _makeself_directory(toolkit_roots):
    configured = os.environ.get("SOLVER_MAKESELF_PATH")
    if configured:
        makeself = Path(configured)
        assert (makeself / "makeself.sh").is_file(), (
            f"SOLVER_MAKESELF_PATH={configured} does not contain makeself.sh"
        )
        return makeself
    candidates = [ROOT / "build/third_party/makeself"]
    for root in toolkit_roots:
        for arch in ("aarch64-linux", "x86_64-linux"):
            candidates.append(
                root / arch / "tikcpp/ascendc_kernel_cmake/fwk_modules/util/makeself"
            )
        candidates.append(
            root / "tools/op_project_templates/op_project_tmpl/cmake/util/makeself"
        )
    for makeself in candidates:
        if (makeself / "makeself.sh").is_file():
            return makeself
    return None


@pytest.fixture
def cmake_binaries():
    return _cmake_binaries()


@pytest.fixture
def makeself_directory(toolkit_roots):
    return _makeself_directory(toolkit_roots)


@pytest.fixture
def packaged_run(cmake_binaries, makeself_directory, tmp_path):
    """The .run built by the real CPack External + makeself chain, with cpack's output."""
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    if makeself_directory is None:
        pytest.skip(MAKESELF_MISSING)
    binaries = cmake_binaries
    # An offline source copy may retain the contents without the executable bit.
    makeself = tmp_path / "offline"
    makeself.mkdir()
    for script in MAKESELF_SCRIPTS:
        shutil.copyfile(makeself_directory / script, makeself / script)
        (makeself / script).chmod(0o444)
    project = tmp_path / "project"
    write_host_project(project, makeself)
    # The real script needs its help/startup files present in the staging tree.
    with (project / "CMakeLists.txt").open("a") as handle:
        handle.write(
            'install(PROGRAMS "'
            + str(ROOT / "scripts/package/install.sh")
            + '" DESTINATION share/info/ops_solver)\n'
        )
        handle.write(
            'install(FILES "'
            + str(ROOT / "scripts/package/help.info")
            + '" DESTINATION share/info/ops_solver)\n'
        )
    build = project / "build"
    run_checked(
        [str(binaries / "cmake"), "-S", str(project), "-B", str(build)], project
    )
    cpack = run_checked(
        [str(binaries / "cpack"), "--config", str(build / "CPackConfig.cmake")], build
    )
    return build / "output/solver-host-fixture.run", cpack.stdout


def write_host_project(directory, makeself):
    directory.mkdir()
    (directory / "payload.txt").write_text(
        "Opaque Host packaging fixture; not a compiled Solver library.\n"
    )
    (directory / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.19)\n"
        "project(solver_host_fixture LANGUAGES NONE)\n"
        'install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/payload.txt" DESTINATION lib64)\n'
        "set(CPACK_GENERATOR External)\n"
        "set(CPACK_PACKAGE_NAME solver_host_fixture)\n"
        "set(CPACK_PACKAGE_VERSION 1.0)\n"
        "set(CPACK_PACKAGE_FILE_NAME solver-host-fixture)\n"
        'set(CPACK_PACKAGE_DIRECTORY "${CMAKE_BINARY_DIR}/output")\n'
        "set(CPACK_EXTERNAL_ENABLE_STAGING TRUE)\n"
        "set(CPACK_PACKAGE_CHECKSUM SHA256)\n"
        'set(CPACK_EXTERNAL_PACKAGE_SCRIPT "'
        + str(ROOT / "cmake/makeself.cmake")
        + '")\n'
        'set(CPACK_MAKESELF_PATH "' + str(makeself) + '")\n'
        "include(CPack)\n"
    )


def run_checked(command, directory):
    run = subprocess.run(
        command, cwd=directory, capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return run


def test_real_cpack_registers_run_and_its_checksum(packaged_run):
    archive, cpack_stdout = packaged_run
    checksum = archive.with_suffix(".run.sha256")
    assert archive.is_file()
    assert checksum.is_file(), (
        "Created run must also be registered with CPack, including its checksum"
    )
    assert (
        checksum.read_text().split()[0]
        == hashlib.sha256(archive.read_bytes()).hexdigest()
    )
    assert str(archive) + " generated." in cpack_stdout


def test_real_run_help_lists_install_instructions(packaged_run, tmp_path):
    archive, _ = packaged_run
    # --help-header is read at generation time relative to makeself's working directory: dropped,
    # the .run is still built and checksummed, but --help loses the installation instructions.
    run = subprocess.run(
        [archive, "--help"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    help_text = run.stdout + run.stderr
    assert (ROOT / "scripts/package/help.info").read_text().strip() in help_text


def test_real_run_starts_install_script(packaged_run, tmp_path):
    archive, _ = packaged_run
    # install.sh is a path inside the staging tree, and makeself only forwards the options listed
    # in the help header: the .run still passes the checksum, but --install never reaches it.
    install_path = "--install-path=" + str(tmp_path / "installed")
    run = subprocess.run(
        [archive, "--nox11", "--install", "--quiet", install_path],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    output = run.stdout + run.stderr
    assert "Start ops_solver run package." in output, output


@pytest.mark.parametrize("missing", ["makeself", "staging"])
def test_missing_real_packaging_inputs_still_fail(
    cmake_binaries, toolkit_roots, tmp_path, missing
):
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    binaries = cmake_binaries
    staging = tmp_path / "staging"
    if missing != "staging":
        staging.mkdir()
    if missing == "makeself":
        makeself = tmp_path / "missing-makeself"
    else:
        makeself = _makeself_directory(toolkit_roots)
        if makeself is None:
            pytest.skip(MAKESELF_MISSING)
    command = [
        str(binaries / "cmake"),
        "-DCPACK_MAKESELF_PATH=" + str(makeself),
        "-DCPACK_TEMPORARY_DIRECTORY=" + str(staging),
        "-DCPACK_PACKAGE_DIRECTORY=" + str(tmp_path / "output"),
        "-DCPACK_PACKAGE_FILE_NAME=fixture",
        "-P",
        str(ROOT / "cmake/makeself.cmake"),
    ]
    run = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert run.returncode != 0
    assert (
        "makeself.sh not found"
        if missing == "makeself"
        else "Staging directory not found"
    ) in run.stderr


def _cmake_snippet(marker, terminator):
    """逐字抽取 cmake/package.cmake 的一段：文件其余部分在 include 时会拉取 makeself，探针不执行。"""
    text = (ROOT / "cmake/package.cmake").read_text(encoding="utf-8")
    start = text.index(marker)
    end = text.index(terminator, start) + len(terminator)
    return text[start:end]


def _configure_probe(cmake_binaries, tmp_path, source_dir):
    run = subprocess.run(
        [
            str(cmake_binaries / "cmake"),
            "-S",
            str(source_dir),
            "-B",
            str(source_dir / "build"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    return run


def _write_pack_probe(project, soc, pre_project="", pre_pack=""):
    """写入只执行 pack("<soc>") 的探针工程：pack() 逐字取自 cmake/package.cmake，其余变量给占位值。"""
    project.mkdir()
    (project / "pack.cmake").write_text(
        _cmake_snippet("function(pack ", "\nendfunction()"), encoding="utf-8"
    )
    (project / "CMakeLists.txt").write_text(
        f"cmake_minimum_required(VERSION 3.19)\n{pre_project}"
        "project(solver_pack_probe LANGUAGES NONE)\n"
        'set(MAKESELF_PATH "/not-used-by-this-probe")\n'
        'set(OPS_SOLVER_RUN_VERSION "9.9.9")\n'
        'include("${CMAKE_CURRENT_SOURCE_DIR}/pack.cmake")\n'
        f'{pre_pack}pack("{soc}")\n',
        encoding="utf-8",
    )


def test_run_package_is_named_for_the_target_processor(cmake_binaries, tmp_path):
    """#898：run 包名取工具链设定的目标架构（CMAKE_SYSTEM_PROCESSOR），不是主机的 uname -m。"""
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    # 取与本机不同的架构：旧实现回退到 uname -m，交叉打包时会把包名标成主机架构；
    # 交叉打包时目标架构由工具链文件在 project() 之前设定，原生构建会被 CMake 重置为主机值
    target = "x86_64" if platform.machine() != "x86_64" else "aarch64"
    project = tmp_path / "pack-probe"
    _write_pack_probe(
        project,
        "ascend950",
        pre_project=(
            f'set(CMAKE_SYSTEM_NAME Linux)\nset(CMAKE_SYSTEM_PROCESSOR "{target}")\n'
        ),
    )
    run = _configure_probe(cmake_binaries, tmp_path, project)
    assert run.returncode == 0, run.stdout + run.stderr
    config = (project / "build/CPackConfig.cmake").read_text(encoding="utf-8")
    assert (
        f'set(CPACK_PACKAGE_FILE_NAME "cann-950-ops-solver_9.9.9_linux-{target}")'
        in config
    )


def test_pack_refuses_missing_target_processor(cmake_binaries, tmp_path):
    """目标架构未知时打包必须失败，而不是静默退回某个默认架构。"""
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    project = tmp_path / "pack-probe"
    _write_pack_probe(project, "ascend950", pre_pack='set(CMAKE_SYSTEM_PROCESSOR "")\n')
    run = _configure_probe(cmake_binaries, tmp_path, project)
    assert run.returncode != 0
    assert (
        "Set CMAKE_SYSTEM_PROCESSOR to the target architecture before packaging."
        in run.stdout + run.stderr
    )


@pytest.mark.parametrize(
    "soc, chip",
    [("ascend910b", "910b"), ("Ascend910_93", "A3"), ("ascend310p", "310p")],
)
def test_run_package_name_maps_each_supported_soc_version(
    cmake_binaries, tmp_path, soc, chip
):
    """SOC_VERSION（大小写不敏感）映射到各自的芯片短名，写错会把 run 包标成另一款芯片。"""
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    project = tmp_path / "pack-probe"
    _write_pack_probe(project, soc, pre_pack='set(CMAKE_SYSTEM_PROCESSOR "x86_64")\n')
    run = _configure_probe(cmake_binaries, tmp_path, project)
    assert run.returncode == 0, run.stdout + run.stderr
    config = (project / "build/CPackConfig.cmake").read_text(encoding="utf-8")
    assert (
        f'set(CPACK_PACKAGE_FILE_NAME "cann-{chip}-ops-solver_9.9.9_linux-x86_64")'
        in config
    )


@pytest.mark.parametrize("soc", ["ascend910", "Ascend960"])
def test_pack_refuses_unsupported_soc_version(cmake_binaries, tmp_path, soc):
    """#928：未知的 SOC_VERSION 必须让配置失败，不能静默按 950 给 run 包命名。"""
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    project = tmp_path / "pack-probe"
    _write_pack_probe(project, soc)
    run = _configure_probe(cmake_binaries, tmp_path, project)
    assert run.returncode != 0, run.stdout + run.stderr
    assert f"Unsupported SOC_VERSION '{soc}'" in run.stdout + run.stderr
    # 回退成静默回退 950 时配置成功，CPackConfig.cmake 里会出现标成 950 的包名
    config = project / "build/CPackConfig.cmake"
    assert not config.is_file() or "cann-950-ops-solver" not in config.read_text(
        encoding="utf-8"
    )


def test_version_info_rule_keeps_argument_boundaries(cmake_binaries, tmp_path):
    """#899：生成 version.info 的自定义目标必须启用 VERBATIM，路径含圆括号时规则仍可被 shell 解析。"""
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    if shutil.which("make") is None:
        pytest.skip("make not found; the Unix Makefiles generator is required")
    # 源码目录与构建目录都带空格与圆括号：VERBATIM 被去掉后 Makefile 生成器写出未加引号的
    # 路径，/bin/sh 解析规则即报 syntax error near unexpected token '('（退出码 2），
    # version.info 不会生成。规则逐字取自 cmake/package.cmake，脚本取自真实文件
    source = tmp_path / "sdk (candidate)"
    scripts = source / "scripts/util"
    scripts.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "scripts/util/gen_version_info.sh", scripts / "gen_version_info.sh"
    )
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.19)\n"
        "project(version_info_probe LANGUAGES NONE)\n"
        'set(ASCEND_INSTALL_DIR "/nonexistent")\n'
        'set(OPS_SOLVER_RUN_VERSION "9.9.9")\n'
        'set(OPS_SOLVER_VERSION_INFO "${CMAKE_BINARY_DIR}/version.info")\n'
        + _cmake_snippet("add_custom_target(gen_ops_solver_version_info ALL", "\n)\n"),
        encoding="utf-8",
    )
    build = source / "build (1)"
    run_checked(
        [
            str(cmake_binaries / "cmake"),
            "-S",
            str(source),
            "-B",
            str(build),
            "-G",
            "Unix Makefiles",
        ],
        tmp_path,
    )
    run_checked(
        [
            str(cmake_binaries / "cmake"),
            "--build",
            str(build),
            "--target",
            "gen_ops_solver_version_info",
        ],
        tmp_path,
    )
    assert (build / "version.info").read_text(encoding="utf-8") == "Version=9.9.9\n"


# ---- makeself-fetch.cmake 的离线源码目录（#858）：探针工程 include 仓库的 fetch 脚本，
# 默认依赖目录预置两个脚本保证不联网；覆盖 FETCHCONTENT_SOURCE_DIR_MAKESELF 生效与不完整报错 ----
FETCH_SCRIPT = ROOT / "cmake" / "third_party" / "makeself-fetch.cmake"
MAKESELF_SCRIPTS = ("makeself.sh", "makeself-header.sh")
FETCH_PROBE = """cmake_minimum_required(VERSION 3.16)
project(makeself_probe LANGUAGES NONE)
set(CANN_3RD_LIB_PATH "{default_root}")
include("{fetch}")
file(WRITE "{out}" "${{MAKESELF_PATH}}")
"""


def _write_makeself_scripts(directory):
    """放下 makeself-fetch.cmake 要找的两个脚本，保证任何实现都不会联网下载。"""
    directory.mkdir(parents=True, exist_ok=True)
    for name in MAKESELF_SCRIPTS:
        (directory / name).write_text("#!/bin/sh\n", encoding="utf-8")


def _makeself_fetch_probe(cmake_binaries, tmp_path, explicit=None):
    """配置 makeself 探针，返回运行结果与选中的 MAKESELF_PATH（未写出时为 None）。"""
    default_root = tmp_path / "default"
    _write_makeself_scripts(default_root / "makeself")
    probe = tmp_path / "probe"
    probe.mkdir()
    out = tmp_path / "makeself-path.txt"
    (probe / "CMakeLists.txt").write_text(
        FETCH_PROBE.format(
            default_root=default_root.as_posix(),
            fetch=FETCH_SCRIPT.as_posix(),
            out=out.as_posix(),
        ),
        encoding="utf-8",
    )
    command = [
        str(cmake_binaries / "cmake"),
        "-S",
        str(probe),
        "-B",
        str(probe / "build"),
    ]
    if explicit is not None:
        command.append("-DFETCHCONTENT_SOURCE_DIR_MAKESELF=" + str(explicit))
    run = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    return run, out.read_text(encoding="utf-8") if out.exists() else None


def test_offline_source_dir_is_honored(cmake_binaries, tmp_path):
    """#858：显式指定离线 makeself 源码目录时，打包脚本路径须取该目录而不是 CANN 依赖目录。"""
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    explicit = tmp_path / "offline-makeself"
    _write_makeself_scripts(explicit)

    run, path = _makeself_fetch_probe(cmake_binaries, tmp_path, explicit)

    assert run.returncode == 0, run.stdout + run.stderr
    assert path == str(explicit)


def test_relative_makeself_source_survives_cpack_directory_change(
    cmake_binaries, tmp_path
):
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    explicit = tmp_path / "offline-makeself"
    _write_makeself_scripts(explicit)

    run, path = _makeself_fetch_probe(cmake_binaries, tmp_path, "../offline-makeself")

    assert run.returncode == 0, run.stdout + run.stderr
    assert path == str(explicit)


def test_default_falls_back_to_cann_third_party_dir(cmake_binaries, tmp_path):
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    run, path = _makeself_fetch_probe(cmake_binaries, tmp_path)

    assert run.returncode == 0, run.stdout + run.stderr
    assert path == str(tmp_path / "default" / "makeself")


def test_incomplete_offline_source_dir_fails_at_configure(cmake_binaries, tmp_path):
    """#858：指定的离线目录缺少脚本时须在 configure 阶段报错，不能回落到其他目录或静默下载。"""
    if cmake_binaries is None:
        pytest.skip(CMAKE_BINARIES_MISSING)
    incomplete = tmp_path / "incomplete-makeself"
    incomplete.mkdir()
    (incomplete / "makeself.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    run, _ = _makeself_fetch_probe(cmake_binaries, tmp_path, incomplete)

    assert run.returncode != 0
    assert "Provided makeself source directory must contain" in run.stdout + run.stderr


def test_pack_rejects_mismatched_host_compiler(cmake_binaries, tmp_path):
    if cmake_binaries is None or not shutil.which("c++"):
        pytest.skip("CMake and a native C++ compiler are required")
    other = {"x86_64": "aarch64", "aarch64": "x86_64"}.get(platform.machine())
    if other is None:
        pytest.skip("requires x86_64 or aarch64")
    project = tmp_path / "mismatch"
    _write_pack_probe(
        project,
        "ascend910b",
        pre_pack=f"enable_language(CXX)\nset(CMAKE_SYSTEM_PROCESSOR {other})\n",
    )
    run = _configure_probe(cmake_binaries, tmp_path, project)
    assert run.returncode != 0
    assert "Cannot verify C++ compiler target" in run.stdout + run.stderr
