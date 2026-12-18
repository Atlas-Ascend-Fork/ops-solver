# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Non-interactive confirmation of install.sh: a closed stdin is reported instead of a silent exit."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "library": "lib64/libops_solver.so",
    "header": "include/cann_ops_solver.h",
    "metadata": "share/info/ops_solver/version.info",
}


@pytest.fixture
def package(tmp_path):
    """A run-package layout with the real installer and opaque payload files."""
    entry = tmp_path / "package/share/info/ops_solver/install.sh"
    entry.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/package/install.sh", entry)
    shutil.copyfile(ROOT / "scripts/package/help.info", entry.with_name("help.info"))
    for relative in (
        "lib64/libops_solver.so",
        "include/cann_ops_solver.h",
        "include/cann_ops_solver_common.h",
    ):
        path = tmp_path / "package" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("opaque payload\n", encoding="utf-8")
    (entry.parent / "version.info").write_text("Version=test\n", encoding="utf-8")
    return entry, tmp_path / "target"


def run(entry, target, *arguments, answer=None):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is required to run install.sh")
    command = [bash, str(entry), *arguments, "--install-path=" + str(target)]
    return subprocess.run(
        command, input=answer, text=True, capture_output=True, check=False
    )


def installed_files(target):
    return sorted(
        str(path.relative_to(target)) for path in target.rglob("*") if path.is_file()
    )


def test_install_with_closed_stdin_reports_missing_confirmation(package):
    entry, target = package

    result = run(entry, target, "--install", answer="")

    assert result.returncode == 1
    assert (
        "no confirmation received because stdin is closed"
        in result.stdout + result.stderr
    )
    assert "--quiet" in result.stdout + result.stderr
    assert installed_files(target) == []


def test_declined_confirmation_installs_nothing(package):
    entry, target = package

    result = run(entry, target, "--install", answer="n\n")

    assert result.returncode == 0
    assert "Installation cancelled" in result.stdout
    assert installed_files(target) == []


def test_uninstall_with_closed_stdin_keeps_files(package):
    entry, target = package
    assert run(entry, target, "--install", "--quiet").returncode == 0
    assert installed_files(target)

    result = run(entry, target, "--uninstall", answer="")

    assert result.returncode == 1
    assert (
        "no confirmation received because stdin is closed"
        in result.stdout + result.stderr
    )
    assert installed_files(target)


# ---------------------------------------------------------------------------
# 安装脚本的参数与拷贝契约：空 --install-path、值含 .run 的安装路径（issue #163）、未知参数、
# --install 与 --uninstall 同时给出、头文件 / 元数据拷贝、无 .so 的包。参数守卫走"真实脚本的
# main/get_opts + do_install 记录器"：解析链路原样执行但不写入任何路径——守卫回退时安装会静默
# 落到默认路径（/usr/local/Ascend 或 ~/Ascend），回归测试不能让它真的发生。
# ---------------------------------------------------------------------------
INSTALLED = sorted(
    (
        "cann/lib64/libops_solver.so",
        "cann/include/cann_ops_solver.h",
        "cann/include/cann_ops_solver_common.h",
        "cann/share/info/ops_solver/version.info",
        "cann/share/info/ops_solver/install.sh",
        "cann/share/info/ops_solver/help.info",
    )
)
ENTRY_LINE = 'main "$@"'
PARSE_DRIVER = """set +eu
source "$FUNCTIONS"
do_install() { echo "[do_install] ${TARGET_INSTALL_PATH}"; }
main "$@"
"""


def parse_arguments(entry, *arguments):
    """Run main() of the real installer with do_install replaced by a recorder (nothing is written)."""
    text = entry.read_text(encoding="utf-8").rstrip()
    assert text.endswith(ENTRY_LINE)
    functions = entry.with_name("install.functions.sh")
    functions.write_text(text.replace("\n" + ENTRY_LINE, "\n"), encoding="utf-8")
    driver = entry.with_name("parse_driver.sh")
    driver.write_text(PARSE_DRIVER, encoding="utf-8")
    # 非 root 的默认安装路径取自 HOME：指到沙盒内，断言不依赖真实主目录
    sandbox = entry.parents[4]
    return subprocess.run(
        [shutil.which("bash"), str(driver), *arguments],
        cwd=str(sandbox),
        input="",
        text=True,
        capture_output=True,
        check=False,
        env=dict(os.environ, HOME=str(sandbox / "home"), FUNCTIONS=str(functions)),
        timeout=120,
    )


def test_install_copies_headers_and_metadata(package):
    entry, target = package
    result = run(entry, target, "--install", "--quiet")
    assert result.returncode == 0, result.stdout + result.stderr
    assert installed_files(target) == INSTALLED


def test_empty_install_path_is_rejected_without_installing(package):
    # 空值经 readlink -f "" 会解析成调用方当前目录：必须按参数错误拒绝，且不进入安装
    entry, _ = package
    result = parse_arguments(entry, "--install", "--quiet", "--install-path=")
    combined = result.stdout + result.stderr
    assert result.returncode == 1, combined
    assert "cannot be empty" in combined
    assert "[do_install]" not in combined


def test_install_path_ending_in_run_is_honoured(package):
    # issue #163：值含 .run 的 --install-path 曾被当作 makeself 注入参数吞掉，安装静默回落默认路径
    entry, target = package
    path = str(target) + ".run"
    result = parse_arguments(entry, "--install", "--quiet", "--install-path=" + path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"[do_install] {path}" in result.stdout


# suffix 拼在合法路径之后：空白与 shell 元字符会在安装脚本及其转发链路里被拆开或求值（#869 同类问题）
@pytest.mark.parametrize(
    "arguments,suffix,message",
    [
        (["--instal", "--quiet"], "", "Unsupported parameter: --instal"),
        (
            ["--install", "--uninstall"],
            "",
            "Cannot use --install and --uninstall together",
        ),
        (["--install"], " with spaces", "--install-path cannot contain spaces"),
        (["--install"], "/a$b", "--install-path contains invalid characters"),
        (["--install"], "/a;b", "--install-path contains invalid characters"),
        (["--install"], "/a|b", "--install-path contains invalid characters"),
        (["--install"], "/a&b", "--install-path contains invalid characters"),
        (["--install"], "/a`b", "--install-path contains invalid characters"),
        (["--install"], "/a<b>c", "--install-path contains invalid characters"),
    ],
)
def test_invalid_invocations_are_rejected(package, arguments, suffix, message):
    entry, target = package
    result = parse_arguments(
        entry, *arguments, "--install-path=" + str(target) + suffix
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 1, combined
    assert message in combined
    assert "[do_install]" not in combined


@pytest.mark.parametrize("with_auxiliary", [False, True])
def test_package_without_solver_library_is_not_reported_installed(
    package, with_auxiliary
):
    entry, target = package
    lib_dir = entry.parents[3] / "lib64"
    (lib_dir / "libops_solver.so").unlink()
    if with_auxiliary:
        (lib_dir / "libcholesky_simt.so").write_bytes(b"auxiliary")
    result = run(entry, target, "--install", "--quiet")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Missing solver library" in result.stdout + result.stderr
    assert installed_files(target) == []


@pytest.mark.parametrize("header", ["cann_ops_solver.h", "cann_ops_solver_common.h"])
def test_install_rejects_missing_public_header(package, header):
    entry, target = package
    (entry.parents[3] / "include" / header).unlink()
    result = run(entry, target, "--install", "--quiet")
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert f"Missing solver header: {header}" in output
    assert installed_files(target) == []


@pytest.mark.parametrize("conflict", ["header", "metadata"])
def test_install_conflict_preserves_previous_library(package, conflict):
    entry, target = package
    library = target / "cann" / FILES["library"]
    library.parent.mkdir(parents=True)
    library.write_bytes(b"old")
    (target / "cann" / FILES[conflict]).mkdir(parents=True)

    result = run(entry, target, "--install", "--quiet")
    assert result.returncode == 1
    assert library.read_bytes() == b"old"


@pytest.mark.parametrize("conflict", ["directory", "nested_file", "nested_link"])
def test_metadata_tree_conflict_preserves_library(package, conflict):
    entry, target = package
    library = target / "cann" / FILES["library"]
    library.parent.mkdir(parents=True)
    library.write_bytes(b"old")
    source = entry.parent / "extra"
    source.mkdir()
    (source / ".version").write_bytes(b"new")
    destination = target / "cann/share/info/ops_solver/extra"
    destination.parent.mkdir(parents=True)
    if conflict == "directory":
        destination.write_bytes(b"file")
    elif conflict == "nested_file":
        (destination / ".version").mkdir(parents=True)
    else:
        destination.symlink_to(library.parent, target_is_directory=True)

    result = run(entry, target, "--install", "--quiet")
    assert result.returncode == 1
    assert library.read_bytes() == b"old"
    assert "destination" in result.stderr


def test_metadata_directory_merge_preserves_unrelated_files(package):
    entry, target = package
    source = entry.parent / "extra"
    source.mkdir()
    (source / ".version").write_bytes(b"new")
    destination = target / "cann/share/info/ops_solver/extra"
    destination.mkdir(parents=True)
    (destination / "keep").write_bytes(b"old")

    result = run(entry, target, "--install", "--quiet")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (destination / ".version").read_bytes() == b"new"
    assert (destination / "keep").read_bytes() == b"old"
