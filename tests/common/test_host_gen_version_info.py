# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""scripts/util/gen_version_info.sh 的 Host 回归（issue #759）。"""

import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "util" / "gen_version_info.sh"


def _bash():
    executable = shutil.which("bash")
    assert executable is not None and Path(executable).is_absolute()
    return executable


def _run(args, cwd):
    return subprocess.run(
        [_bash(), str(SCRIPT), *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def test_rejects_wrong_argument_count(tmp_path):
    for args in ([], ["a", "b"], ["a", "b", "c", "d"]):
        run = _run(args, tmp_path)
        assert run.returncode == 1, args
        assert "Usage:" in run.stderr
    assert not list(tmp_path.rglob("version.info"))


def test_rejects_empty_arguments(tmp_path):
    # $1 为空时曾静默产出缺 custom_opp_compiler_version 行的 version.info（#930）
    for args in (["a", "", "1.0"], ["a", "out", ""], ["", "out", "1.0"]):
        run = _run(args, tmp_path)
        assert run.returncode == 1, args
        assert "Usage:" in run.stderr


def test_writes_version_and_optional_compiler_version(tmp_path):
    out = tmp_path / "out"
    run = _run([str(tmp_path / "cann"), str(out), "9.9.9"], tmp_path)
    assert run.returncode == 0, run.stderr
    assert (out / "version.info").read_text() == "Version=9.9.9\n"

    compiler = tmp_path / "cann" / "compiler"
    compiler.mkdir(parents=True)
    (compiler / "version.info").write_text(
        "Version=8.0.0.alpha001\nSomething_Version=x\n"
    )
    run = _run([str(tmp_path / "cann"), str(out), "9.9.9"], tmp_path)
    assert run.returncode == 0, run.stderr
    assert (out / "version.info").read_text() == (
        "Version=9.9.9\ncustom_opp_compiler_version=8.0.0.alpha001\n"
    )


def test_mkdir_failure_exits_nonzero_without_output(tmp_path):
    # 输出目录位于普通文件之下：mkdir -p 失败，须按真实错误码退出而非 0（issue #189）
    blocker = tmp_path / "blocker"
    blocker.write_text("file")
    out = blocker / "out"
    run = _run([str(tmp_path / "cann"), str(out), "9.9.9"], tmp_path)
    assert run.returncode != 0
    assert not out.exists()


def test_write_failure_exits_nonzero_without_partial_output(tmp_path):
    # 输出目录可写但 version.info 本身不可写（预置同名目录）：echo 重定向失败须透传错误码
    # 而非像 #189 旧实现那样返回 0，让 CMake ALL 目标把缺失产物误判成功
    out = tmp_path / "out"
    (out / "version.info").mkdir(parents=True)
    run = _run([str(tmp_path / "cann"), str(out), "9.9.9"], tmp_path)
    assert run.returncode != 0
    assert (out / "version.info").is_dir()


def test_quickstart_run_package_examples_embed_current_version():
    version = re.search(
        r'OPS_SOLVER_RUN_VERSION "([^"]+)"',
        (ROOT / "cmake" / "version.cmake").read_text(),
    )
    assert version, "cmake/version.cmake 缺少 OPS_SOLVER_RUN_VERSION"
    # 中英两份 QUICKSTART 的包名示例同随版本：只核 zh 侧会放走 en 镜像的过期示例
    for quickstart in (
        ROOT / "docs" / "QUICKSTART.md",
        ROOT / "docs" / "QUICKSTART_en.md",
    ):
        text = quickstart.read_text(encoding="utf-8")
        examples = re.findall(
            r"cann-\d+-ops-solver_[0-9.]+_linux-[a-z0-9_]+\.run", text
        )
        assert examples, f"{quickstart.name} 缺少 run 包名示例"
        stale = []
        for name in examples:
            if f"_{version.group(1)}_" not in name:
                stale.append(name)
        assert not stale, (
            f"{quickstart.name} 包名示例未跟随 "
            f"OPS_SOLVER_RUN_VERSION={version.group(1)}：{stale}"
        )


def test_rejects_invalid_compiler_version_line(tmp_path):
    # 移植自原 tests/common/test_gen_version_info.sh：该脚本在全仓零引用、
    # 没有任何门禁执行它，其独有断言（编译器元数据重复键/空值/纯空白值在
    # 落盘前拒绝，且失败运行不创建、不改写 version.info）随脚本搁置而失效。
    sdk = tmp_path / "sdk"
    (sdk / "compiler").mkdir(parents=True)
    compiler_info = sdk / "compiler" / "version.info"
    compiler_info.write_text(
        "Version=8.5\nSomething_Version=ignored\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    run = _run([str(sdk), str(out), "9.0"], tmp_path)
    assert run.returncode == 0, run.stderr
    generated = "Version=9.0\ncustom_opp_compiler_version=8.5\n"
    assert (out / "version.info").read_text() == generated

    for index, content in enumerate(
        ("Version=8.5\nVersion=8.6\n", "Version=\n", "Version=   \n")
    ):
        compiler_info.write_text(content, encoding="utf-8")
        fresh = tmp_path / f"fresh{index}"
        run = _run([str(sdk), str(fresh), "9.0"], tmp_path)
        assert run.returncode != 0, content
        assert "Expected exactly one nonempty Version=" in run.stderr, content
        assert not (fresh / "version.info").exists(), content
        run = _run([str(sdk), str(out), "9.1"], tmp_path)
        assert run.returncode != 0, content
        assert (out / "version.info").read_text() == generated


def test_rejects_invalid_package_version_line(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    version = out / "version.info"
    version.write_text("Version=9.1.0\n", encoding="utf-8")
    for value in (" \t ", "9.2.0\nextra=1", "9.2.0\r"):
        result = _run(["sdk", str(out), value], tmp_path)
        assert result.returncode != 0, repr(value)
        assert "run_pkg_version" in result.stderr
        assert version.read_text(encoding="utf-8") == "Version=9.1.0\n"
