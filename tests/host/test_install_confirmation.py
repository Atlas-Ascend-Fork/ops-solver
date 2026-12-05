# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Non-interactive confirmation of install.sh: a closed stdin is reported instead of a silent exit."""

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
    for relative in ("lib64/libops_solver.so", "include/cann_ops_solver.h"):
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
