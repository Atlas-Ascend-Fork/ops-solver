# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Complete build.sh with only the external CMake process as an argv boundary."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def bash_executable():
    executable = shutil.which("bash")
    assert executable is not None and Path(executable).is_absolute()
    return executable


def cmake_executable():
    executable = shutil.which("cmake")
    assert executable is not None and Path(executable).is_absolute()
    return executable


def _write_spotrf_runner(tools):
    recorder = tools / "python3"
    recorder.write_text(
        "#!" + str(Path(sys.executable).resolve()) + "\nimport os,sys\n"
        "if '--soc' not in sys.argv: sys.exit(0)\n"
        "binary = sys.argv[sys.argv.index('--build') + 1] + '/tests/spotrf/spotrf_test'\n"
        "soc = sys.argv[sys.argv.index('--soc') + 1].lower()\n"
        "if not soc.startswith('ascend910'):\n"
        "    print('[INFO] spotrf: declared unsupported, skip.')\n"
        "    sys.exit(0)\n"
        "sys.exit(0 if os.path.isfile(binary) else 1)\n"
    )
    recorder.chmod(0o700)


def _write_cmake_recorder(tools):
    recorder = tools / "cmake"
    recorder.write_text(
        "#!" + str(Path(sys.executable).resolve()) + "\nimport json,os,sys\n"
        'with open(os.environ["ARGV_LOG"], "a") as handle: '
        'handle.write(json.dumps(sys.argv[1:])+"\\n")\n'
        'sys.exit(int(os.environ.get("BOUNDARY_FAILURE", "0")) '
        'if os.environ.get("FAIL_STAGE") in sys.argv else 0)\n'
    )
    recorder.chmod(0o700)


@pytest.fixture
def driver(tmp_path):
    def prepare(kind, failure="", operators=("sgetrf", "cgetri")):
        repo = tmp_path / ("source with spaces" if kind == "source" else "source")
        repo.mkdir()
        original = Path(__file__).resolve().parents[2]
        for filename in ["build.sh", "CMakeLists.txt"]:
            shutil.copyfile(original / filename, repo / filename)
        # cgetrf 已迁声明式框架（tests/cgetrf/st/），data 三步流水线的代表改用同族 cgetri
        for operator in operators:
            test_dir = repo / "tests" / operator
            test_dir.mkdir(parents=True)
            (test_dir / "CMakeLists.txt").touch()
        sdk = tmp_path / ("sdk with spaces" if kind in {"sdk", "prefix"} else "sdk")
        sdk.mkdir()
        prefix = sdk / "lib64/cmake"
        if kind == "prefix":
            (prefix / "ASC").mkdir(parents=True)
            (prefix / "ASC/ASCConfig.cmake").write_text(
                "# File-discovery boundary; not an SDK.\n"
            )
        if kind == "flat_prefix":
            # CANN 8.x/9.x 实际布局：asc-config.cmake 直接位于 lib64/cmake，无 ASC/ 子目录
            prefix.mkdir(parents=True)
            (prefix / "asc-config.cmake").write_text(
                "# File-discovery boundary; not an SDK.\n"
            )
        tools = tmp_path / "tools"
        tools.mkdir()
        _write_cmake_recorder(tools)
        env = dict(
            os.environ,
            PATH=str(tools) + os.pathsep + os.environ.get("PATH", ""),
            ASCEND_HOME_PATH=str(sdk),
            ASCEND_TOOLKIT_HOME="",
            CMAKE_BUILD_PARALLEL_LEVEL="",
            ASC_DIR="",
            ARGV_LOG=str(tmp_path / "argv.jsonl"),
            FAIL_STAGE=failure,
            BOUNDARY_FAILURE="17",
        )
        if kind == "asc_dir":
            env["ASC_DIR"] = str(tmp_path / "asc directory")
        return repo, sdk, prefix, env

    return prepare


def recorded_calls(env):
    path = Path(env.get("ARGV_LOG"))
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


@pytest.mark.parametrize(
    "kind", ["plain", "source", "sdk", "asc_dir", "prefix", "flat_prefix"]
)
@pytest.mark.parametrize("pack", [False, True])
def test_complete_driver_preserves_paths_and_cmake_list(driver, kind, pack):
    repo, sdk, prefix, env = driver(kind)
    command = [
        bash_executable(),
        str(repo / "build.sh"),
        "--soc=ascend950",
        "--ops=sgetrf,cgetri",
    ]
    if pack:
        command.append("--pkg")
    run = subprocess.run(
        command, cwd=repo.parent, env=env, text=True, capture_output=True, check=False
    )
    assert run.returncode == 0, run.stderr
    calls = recorded_calls(env)
    assert len(calls) == 3
    configure = calls[0]
    assert configure[:4] == ["-S", str(repo), "-B", str(repo / "build")]
    assert "-DASCEND_CANN_PACKAGE_PATH=" + str(sdk) in configure
    assert "-DTEST_NAMES=sgetrf;cgetri" in configure
    assert "-DSOLVER_OPS=sgetrf;cgetri" in configure
    assert calls[1] == ["--build", str(repo / "build"), "-j"]
    assert calls[2] == (
        ["--build", str(repo / "build"), "--target", "package"]
        if pack
        else ["--install", str(repo / "build")]
    )
    if kind == "asc_dir":
        assert "-DASC_DIR=" + env.get("ASC_DIR") in configure
    if kind in {"prefix", "flat_prefix"}:
        assert "-DCMAKE_PREFIX_PATH=" + str(prefix) in configure
    if pack:
        assert "-DCANN_3RD_LIB_PATH=" + str(repo / "build/third_party") in configure


@pytest.mark.parametrize(
    "operators", [("sgetrf", "cgetri"), ("spotrf", "dgetrf", "cgetrf")]
)
def test_run_discovers_current_test_tree(driver, operators):
    repo, _, _, env = driver("plain", "-S", operators=operators)
    (repo / "tests/common").mkdir()
    run = _run_driver(repo, env, "--run")
    # Stop at configure so the probe never needs a device or a test binary.
    assert run.returncode == 17, run.stdout + run.stderr
    (configure,) = recorded_calls(env)
    assert "-DBUILD_TEST=ON" in configure
    expected_names = ";".join(sorted(operators))
    assert f"-DTEST_NAMES={expected_names}" in configure
    assert not any(arg.startswith("-DSOLVER_OPS=") for arg in configure)


def test_multi_config_installs_the_built_variant(tmp_path):
    cmake = shutil.which("cmake")
    if not shutil.which("ninja") or cmake is None:
        pytest.skip("requires CMake and Ninja")
    if "Ninja Multi-Config" not in subprocess.check_output(
        [str(Path(cmake).absolute()), "--help"], text=True
    ):
        pytest.skip("CMake lacks the Ninja Multi-Config generator")

    shutil.copyfile(REPO_ROOT / "build.sh", tmp_path / "build.sh")
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.17)
project(config_probe NONE)
add_custom_target(probe ALL
    COMMAND ${CMAKE_COMMAND} -E touch "${CMAKE_BINARY_DIR}/built-$<CONFIG>")
install(FILES "${CMAKE_BINARY_DIR}/built-$<CONFIG>" DESTINATION "${CMAKE_SOURCE_DIR}/installed")
""",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        ASCEND_HOME_PATH=str(tmp_path),
        CMAKE_GENERATOR="Ninja Multi-Config",
        CMAKE_CONFIGURATION_TYPES="Debug;Release",
    )
    result = subprocess.run(
        [bash_executable(), "build.sh", "--soc=ascend910b"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    built = list((tmp_path / "build").glob("built-*"))
    assert len(built) == 1
    assert (tmp_path / "installed" / built[0].name).is_file()


def test_build_respects_configured_parallel_level(driver):
    repo, _, _, env = driver("plain")
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = "2"
    subprocess.run([bash_executable(), str(repo / "build.sh")], env=env, check=True)
    assert recorded_calls(env)[1] == ["--build", str(repo / "build"), "-j", "2"]


@pytest.mark.parametrize(
    "stage,expected_calls", [("-S", 1), ("--build", 2), ("--install", 3)]
)
def test_cmake_failure_still_stops_driver(driver, stage, expected_calls):
    repo, _, _, env = driver("plain", stage)
    run = subprocess.run(
        [bash_executable(), str(repo / "build.sh")],
        cwd=repo.parent,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 17
    assert len(recorded_calls(env)) == expected_calls


@pytest.mark.parametrize("ops", ["unknown_operator", "sgetrf,unknown_operator"])
def test_rejects_unknown_operator_before_cleaning_build(driver, ops):
    repo, _, _, env = driver("plain")
    build_dir = repo / "build"
    build_dir.mkdir()
    marker = build_dir / "existing-artifact"
    marker.touch()
    command = [bash_executable(), str(repo / "build.sh"), f"--ops={ops}"]
    run = subprocess.run(
        command, cwd=repo.parent, env=env, text=True, capture_output=True, check=False
    )
    assert marker.is_file()
    assert run.returncode == 1
    assert "TEST directory not found: unknown_operator" in run.stdout
    assert recorded_calls(env) == []


def _run_driver(repo, env, *arguments):
    """在夹具仓库里运行 build.sh（继承夹具给出的 CANN 环境变量），返回 CompletedProcess。"""
    command = [bash_executable(), str(repo / "build.sh"), *arguments]
    return subprocess.run(
        command, cwd=repo.parent, env=env, text=True, capture_output=True, check=False
    )


def test_rejects_unsupported_soc_before_cleaning_build(driver):
    """--soc 必须以支持列表里的芯片名开头（大小写不敏感），否则在清理 build/ 之前报错退出、不调用 cmake。"""
    repo, _, _, env = driver("plain")
    marker = (
        repo / "build" / "existing-artifact"
    )  # 已有构建产物：非法 --soc 不得触发清理
    marker.parent.mkdir()
    marker.touch()
    for soc in ("ascend910", "Ascend960", "ascend310"):
        run = _run_driver(repo, env, f"--soc={soc}")
        output = run.stdout + run.stderr
        assert run.returncode == 1, output
        assert f"Error: The soc [{soc}] is not supported." in output
        assert "Supported SOC:" in output
        assert marker.is_file(), soc
    assert recorded_calls(env) == []


@pytest.mark.parametrize(
    "soc,skipped,has_binary",
    [
        ("ascend950", True, False),
        ("ascend310p", True, False),
        ("ascend910b", False, True),
        ("ascend910b", False, False),
    ],
)
def test_spotrf_runner_obeys_declared_cases_gate(driver, soc, skipped, has_binary):
    """tests/spotrf 已迁为声明式套件：st/cases.json 存在时 build.sh 只调用公共 runner。

    ascend950/ascend310p 属 arch35/arch20，cases.json 要求 arch22：runner 输出
    ", skip."（退出码 0，计 Passed）；ascend910b 属 arch22：二进制缺失时 runner
    退出码 1，计入 Failed。
    """
    repo, _, _, env = driver("plain")
    operator = repo / "tests/spotrf"
    operator.mkdir()
    (operator / "CMakeLists.txt").touch()
    (operator / "st").mkdir()
    shutil.copyfile(
        REPO_ROOT / "tests/spotrf/st/cases.json", operator / "st" / "cases.json"
    )
    tools = Path(env["PATH"].split(os.pathsep, 1)[0])
    _write_spotrf_runner(tools)
    cmake = tools / "cmake"
    commands = ["#!/bin/bash"]
    if has_binary:
        commands.extend(
            [
                'if [[ "$1" == "--build" ]]; then',
                '  mkdir -p "$2/tests/spotrf"',
                '  touch "$2/tests/spotrf/spotrf_test"',
                "fi",
            ]
        )
    cmake.write_text("\n".join(commands) + "\n")
    run = _run_driver(repo, env, f"--soc={soc}", "--ops=spotrf", "--run")
    output = run.stdout + run.stderr
    assert run.returncode == (0 if skipped or has_binary else 1), output
    if skipped:
        assert "Passed: 1 - spotrf" in output
        assert "Failed: 1" not in output
    elif has_binary:
        assert "Passed: 1 - spotrf" in output
    else:
        assert "Failed: 1 - spotrf" in output


@pytest.mark.parametrize(
    "soc", ["Ascend910B4", "ascend910_93", "Ascend950PR", "ascend310p1"]
)
def test_supported_soc_prefix_reaches_cmake(driver, soc):
    """支持列表按前缀匹配且大小写不敏感：具体型号（如 Ascend950PR）原样传给 cmake。"""
    repo, _, _, env = driver("plain")
    run = _run_driver(repo, env, f"--soc={soc}")
    assert run.returncode == 0, run.stdout + run.stderr
    assert f"-DSOC_VERSION={soc}" in recorded_calls(env)[0]


def test_missing_soc_option_defaults_to_ascend910b_with_warning(driver):
    """未指定 --soc 时按 ascend910b 编译并打印告警；默认值被改动时这里变红。"""
    repo, _, _, env = driver("plain")
    run = _run_driver(repo, env)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "[WARNING] --soc 未指定，将按默认 ascend910b 编译" in run.stdout
    assert "-DSOC_VERSION=ascend910b" in recorded_calls(env)[0]


def _find_condition(lines, index):
    """向上回溯到上一个 endif()，返回最近的架构门控条件行，找不到返回空串。"""
    for prior in reversed(lines[:index]):
        stripped = prior.strip()
        if stripped.startswith("endif()"):
            break
        if stripped.startswith("if(") and "SOLVER_TEST_ARCH" in prior:
            return stripped
    return ""


def _soc_gate_messages():
    """收集 tests/*/CMakeLists.txt 的 SoC 门控 (目录, 条件行, 消息)，收集不完整直接报错。"""
    # build.sh 以 "<op> tests require .* skipping on <soc>" 识别 Skipped（#745）：消息偏离严格
    # 形状（丢 WARNING 级别/改占位符）或目录数低于基线都必须在收集期报错，否则参数化集会
    # 静默变空、pytest 只报 skip。
    shape = re.compile(
        r'message\(WARNING "([^"]*skipping on \$\{SOC_VERSION_LOWER\})"\)'
    )
    gates = []
    malformed = []
    for cmake in sorted((REPO_ROOT / "tests").glob("*/CMakeLists.txt")):
        lines = cmake.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            stripped = line.strip()
            if "message(" not in stripped:
                continue
            match = shape.search(stripped)
            if match:
                gates.append(
                    (cmake.parent.name, _find_condition(lines, index), match.group(1))
                )
            elif "tests require" in stripped or "skipping on" in stripped:
                malformed.append((cmake.parent.name, stripped))
    assert not malformed, f"门控消息偏离 build.sh 可识别的形状：{malformed}"
    assert len(gates) >= 28, (
        f"含门控消息的测试目录数低于基线 28：{len(gates)}，门控被删除或消息被改坏？"
    )
    return gates


def _build_sh_skip_pattern():
    """从 build.sh 提取 Skipped 识别正则模板。"""
    text = (REPO_ROOT / "build.sh").read_text(encoding="utf-8")
    match = re.search(r'grep -Eq "([^"]*tests require [^"]*skipping on [^"]*)"', text)
    assert match, "build.sh 缺少 Skipped 识别正则"
    return match.group(1)


@pytest.mark.parametrize("gate", _soc_gate_messages(), ids=lambda gate: gate[0])
def test_soc_gate_message_matches_build_sh_skip_detection(gate):
    """门控消息须被 build.sh 的 Skipped 正则识别，且门控条件与消息中的 SoC 族一致。"""
    directory, condition, message = gate
    expected = (
        rf"{re.escape(directory)} tests require .+, "
        r"skipping on \$\{SOC_VERSION_LOWER\}"
    )
    assert re.fullmatch(expected, message), (
        f"{directory}: 门控消息应以目录名开头、以 ${{SOC_VERSION_LOWER}} 结尾：{message}"
    )
    family = re.search(r"tests require (.+), skipping on", message).group(1)
    # 门控按架构标签判定（ascend910b/ascend910_93 同属 arch22，950 为 arch35），
    # 消息里的芯片族名只是给人看的标签，二者映射必须一致。
    prefix = {"Ascend950": "arch35", "Atlas A2/A3": "arch22"}[family]
    # ccgels/cungqr/cunmqr 按 #490 无条件发射 WARNING（CLI 形态测试、不 return()），不校验条件
    if directory in ("ccgels", "cungqr", "cunmqr"):
        return
    assert condition, f"{directory}: 未找到 SoC 门控条件（#742 类问题：消息在、门控丢）"
    expected_condition = (
        rf'if\(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "{prefix}"\)'
    )
    assert re.fullmatch(expected_condition, condition), (
        f"{directory}: 门控条件「{condition}」与消息「require {family}」不一致（#742 类问题）"
    )
    sample = message.replace("${SOC_VERSION_LOWER}", "ascend950")
    pattern = (
        _build_sh_skip_pattern()
        .replace("${op}", re.escape(directory))
        .replace("${soc_lower}", "ascend950")
    )
    assert re.search(pattern, sample), (
        f"{directory}: 消息「{sample}」不会被 build.sh 识别为 Skipped"
    )


@pytest.mark.parametrize(
    "ops, expected",
    [
        ("sgetrf,,sgetrf", "sgetrf"),
        ("cgetri,sgetrf,cgetri", "cgetri;sgetrf"),
        ("sgetrf,sgetrf", "sgetrf"),
    ],
    ids=["empty-item", "dedup-keeps-first-order", "duplicate"],
)
def test_ops_list_is_normalized_for_cmake(driver, ops, expected):
    """--ops 规范化：丢弃空项、按首次出现顺序去重，再以分号拼成 TEST_NAMES（#761）。"""
    repo, _, _, env = driver("plain")
    run = subprocess.run(
        [bash_executable(), str(repo / "build.sh"), "--soc=ascend950", f"--ops={ops}"],
        cwd=repo.parent,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    configure = recorded_calls(env)[0]
    assert f"-DTEST_NAMES={expected}" in configure
    assert f"-DSOLVER_OPS={expected}" in configure


@pytest.mark.parametrize(
    "ops", ["sgetrf\n,cgetrf", "sgetrf,\ncgetrf", "sgetrf\r\n,cgetrf"]
)
def test_multiline_operator_list_fails_before_cleanup(driver, ops):
    repo, _, _, env = driver("plain")
    marker = repo / "build/existing-artifact"
    marker.parent.mkdir()
    marker.touch()
    run = _run_driver(repo, env, f"--ops={ops}")
    assert run.returncode == 1
    assert "Invalid --ops" in run.stdout
    assert marker.is_file()
    assert recorded_calls(env) == []


def test_ops_list_of_only_empty_items_is_rejected_before_cleaning_build(driver):
    """--ops 全为空项时在清理 build/ 之前报错退出，且不调用 cmake（#761）。"""
    repo, _, _, env = driver("plain")
    build_dir = repo / "build"
    build_dir.mkdir()
    marker = build_dir / "existing-artifact"
    marker.touch()
    run = subprocess.run(
        [bash_executable(), str(repo / "build.sh"), "--soc=ascend950", "--ops=,,"],
        cwd=repo.parent,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 1
    assert "Invalid --ops value" in run.stdout + run.stderr
    assert marker.is_file()
    assert recorded_calls(env) == []


def _run_without_cann_environment(repo, env, *arguments):
    """去掉 CANN 环境变量后运行 build.sh：参数错误应先于环境检查暴露（#929）。"""
    for variable in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        env.pop(variable, None)
    command = [bash_executable(), str(repo / "build.sh"), *arguments]
    return subprocess.run(
        command, cwd=repo.parent, env=env, text=True, capture_output=True, check=False
    )


def test_unknown_option_is_reported_without_cann_environment(driver):
    """#929：未配置 CANN 环境时，非法参数仍应先报 Unknown option 并打印用法。"""
    repo, _, _, env = driver("plain")
    run = _run_without_cann_environment(repo, env, "--bad-arg")
    output = run.stdout + run.stderr
    assert run.returncode == 1
    assert "Unknown option: --bad-arg" in output
    assert "bash build.sh --soc=<芯片版本> --pkg" in output
    assert "Ascend/CANN environment is not configured" not in output
    assert recorded_calls(env) == []


def test_environment_check_still_guards_valid_arguments(driver):
    """合法参数仍要过环境检查：未配置 CANN 环境时在调用 cmake 之前以 1 退出。"""
    repo, _, _, env = driver("plain")
    run = _run_without_cann_environment(repo, env, "--soc=ascend950")
    output = run.stdout + run.stderr
    assert run.returncode == 1
    assert "Ascend/CANN environment is not configured" in output
    assert "source /usr/local/Ascend/cann/set_env.sh" in output
    assert "source ${HOME}/Ascend/cann/set_env.sh" in output
    assert "Unknown option" not in output
    assert recorded_calls(env) == []


REPO_ROOT = Path(__file__).resolve().parents[2]
RECORDER_BINARY = '#!/bin/bash\nprintf %s "$LD_LIBRARY_PATH" > "$0.ldpath"\n'
PATH_PRESETS = [(None, ""), ("/pre/existing", ":/pre/existing")]


def library_path_recorder(path):
    """写出把自身 $LD_LIBRARY_PATH 记到 <path>.ldpath 的 bash 脚本并赋执行权限。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(RECORDER_BINARY)
    path.chmod(0o700)
    return Path(str(path) + ".ldpath")


def cmake_recorder_creating_binary(tools, repo, operator):
    """替换 fixture 的 cmake 记录器：--build 时在 build/tests/<op>/ 下生成记录 LD_LIBRARY_PATH 的假二进制。"""
    binary = repo / "build" / "tests" / operator / (operator + "_test")
    lines = [
        "#!" + str(Path(sys.executable).resolve()),
        "import json, os, sys",
        'with open(os.environ["ARGV_LOG"], "a") as handle:',
        '    handle.write(json.dumps(sys.argv[1:]) + "\\n")',
        "if '--build' in sys.argv:",
        "    binary = " + repr(str(binary)),
        "    os.makedirs(os.path.dirname(binary), exist_ok=True)",
        "    with open(binary, 'w') as handle:",
        "        handle.write(" + repr(RECORDER_BINARY) + ")",
        "    os.chmod(binary, 0o700)",
    ]
    recorder = tools / "cmake"
    recorder.write_text("\n".join(lines) + "\n")
    recorder.chmod(0o700)
    return Path(str(binary) + ".ldpath")


def preset_library_path(env, preset):
    if preset is None:
        env.pop("LD_LIBRARY_PATH", None)
    else:
        env["LD_LIBRARY_PATH"] = preset
    return env


@pytest.mark.parametrize("preset,suffix", PATH_PRESETS)
def test_run_passes_library_path_without_trailing_empty_entry(
    driver, tmp_path, preset, suffix
):
    """--run 运行测试二进制时 LD_LIBRARY_PATH 前置 build 目录，未设置时不留尾随空项（#865）。"""
    repo, _, _, env = driver("plain")
    tools = Path(env["PATH"].split(os.pathsep)[0])
    recorded = cmake_recorder_creating_binary(tools, repo, "cgetri")
    data = repo / "tests" / "cgetri" / "data"
    data.mkdir()
    (data / "gen_data.py").write_text("pass\n")
    (data / "verify_result.py").write_text("pass\n")
    command = [
        bash_executable(),
        str(repo / "build.sh"),
        "--soc=ascend950",
        "--ops=cgetri",
        "--run",
    ]
    run = subprocess.run(
        command,
        cwd=repo.parent,
        env=preset_library_path(env, preset),
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert recorded.read_text() == str(repo / "build") + suffix


@pytest.mark.parametrize("args", [(), ("--ops=syevj",)])
def test_run_executes_syevj_without_data_scripts(driver, args):
    repo, _, _, env = driver("plain", operators=("syevj",))
    tools = Path(env["PATH"].split(os.pathsep)[0])
    recorded = cmake_recorder_creating_binary(tools, repo, "syevj")
    run = _run_driver(repo, preset_library_path(env, None), "--run", *args)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "Passed: 1 - syevj" in run.stdout
    assert recorded.read_text() == str(repo / "build")


@pytest.mark.parametrize("npu, expected", [(None, "3"), ("7", "7")])
def test_complex_qr_runners_use_selected_device(tmp_path, npu, expected):
    build = tmp_path / "build"
    runner = build / "tests/complex_qr/complex_qr_public_abi"
    runner.parent.mkdir(parents=True)
    runner.symlink_to("/bin/true")
    stub = tmp_path / "python-stub"
    stub.write_text(
        '#!/bin/bash\nwhile [ "$#" -gt 0 ]; do\n'
        '    if [ "$1" = --device ]; then echo "$2"; break; fi\n'
        "    shift\ndone\n"
    )
    stub.chmod(0o700)
    env = dict(os.environ, PYTHON=str(stub), DEVICE_ID="3", COMPLEX_QR_CASES_ROOT="")
    if npu is None:
        env.pop("NPU_DEVICE_ID", None)
    else:
        env["NPU_DEVICE_ID"] = npu
    scripts = REPO_ROOT / "tests/complex_qr"
    for entry, args in (("run_package.sh", ["cgeqrf"]), ("run_tests.sh", [])):
        result = subprocess.run(
            [bash_executable(), str(scripts / entry), *args, str(build)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        devices = [line for line in result.stdout.splitlines() if line.isdigit()]
        assert devices == [expected] * (1 if args else 5)


@pytest.mark.parametrize("preset,suffix", PATH_PRESETS)
def test_complex_qr_run_tests_exports_library_path_without_empty_entry(
    tmp_path, preset, suffix
):
    """tests/complex_qr/run_tests.sh 导出的 LD_LIBRARY_PATH 不含尾随空项（#865）。"""
    build = tmp_path / "build with spaces"
    recorded = library_path_recorder(build / "tests/complex_qr/complex_qr_public_abi")
    script = REPO_ROOT / "tests" / "complex_qr" / "run_tests.sh"
    env = preset_library_path(dict(os.environ, PYTHON="/bin/true"), preset)
    run = subprocess.run(
        [bash_executable(), str(script), str(build)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert recorded.read_text() == str(build) + suffix


@pytest.mark.parametrize("preset,suffix", PATH_PRESETS)
def test_complex_qr_run_package_exports_library_path_without_empty_entry(
    tmp_path, preset, suffix
):
    """tests/complex_qr/run_package.sh 导出的 LD_LIBRARY_PATH 不含尾随空项（#865）。"""
    build = tmp_path / "build"
    build.mkdir()
    python_stub = tmp_path / "python-stub"
    python_stub.write_text(
        '#!/bin/bash\nprintf %s "$LD_LIBRARY_PATH" > "'
        + str(tmp_path / "ldpath.txt")
        + '"\n'
    )
    python_stub.chmod(0o700)
    script = REPO_ROOT / "tests" / "complex_qr" / "run_package.sh"
    env = preset_library_path(dict(os.environ, PYTHON=str(python_stub)), preset)
    run = subprocess.run(
        [bash_executable(), str(script), "cgeqrf", str(build)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert (tmp_path / "ldpath.txt").read_text() == str(build) + suffix


@pytest.mark.parametrize("kind", ["plain", "source"])
def test_relative_invocation_is_independent_of_cdpath(driver, kind):
    """#906：从父目录以相对路径启动 build.sh 时，BASE_PATH 的解析不得受 CDPATH 影响。

    cd 命中 CDPATH 条目时会把最终目录打印到 stdout，旧实现 $(cd "$(dirname "$0")"; pwd)
    因此捕获到两行，BASE_PATH 不再是单一路径，脚本误报仓库缺少 CMakeLists.txt。
    """
    repo, _, _, env = driver(kind)
    env["CDPATH"] = "."
    run = subprocess.run(
        [bash_executable(), repo.name + "/build.sh"],
        cwd=repo.parent,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "CMakeLists.txt not found" not in run.stdout, run.stdout
    calls = recorded_calls(env)
    assert calls and calls[0][:4] == ["-S", str(repo), "-B", str(repo / "build")]


@pytest.mark.parametrize("op", ("cgeqrf", "cungqr", "cunmqr", "ccgels"))
def test_complex_qr_operator_runner_uses_shared_host_abi(tmp_path, op):
    build = tmp_path / "shared build"
    host_abi = build / "tests/complex_qr/complex_qr_arch_mismatch"
    host_abi.parent.mkdir(parents=True)
    host_abi.write_text("#!/bin/bash\necho shared-host-abi\n")
    host_abi.chmod(0o700)
    script = REPO_ROOT / "tests" / op / "run_tests.sh"
    env = dict(os.environ, PYTHON="/bin/false")
    env.pop("COMPLEX_QR_CASES_ROOT", None)
    run = subprocess.run(
        [bash_executable(), str(script), str(build)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "shared-host-abi"


@pytest.mark.parametrize(
    "script,extra",
    [
        *(
            ("tests/" + op + "/run_tests.sh", [])
            for op in ("cgeqrf", "cungqr", "cunmqr", "ccgels")
        ),
        ("tests/complex_qr/run_tests.sh", []),
        ("tests/complex_qr/run_package.sh", ["cgeqrf"]),
    ],
)
def test_relative_complex_qr_runner_ignores_cdpath(tmp_path, script, extra):
    build = tmp_path / "build"
    abi = build / "tests/complex_qr/complex_qr_public_abi"
    abi.parent.mkdir(parents=True)
    abi.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    abi.chmod(0o700)
    python_stub = tmp_path / "python-stub"
    python_stub.write_text('#!/bin/bash\ntest -f "$1"\n', encoding="utf-8")
    python_stub.chmod(0o700)
    env = dict(os.environ, CDPATH=".", PYTHON=str(python_stub))
    env.pop("COMPLEX_QR_CASES_ROOT", None)
    run = subprocess.run(
        [bash_executable(), script, *extra, str(build)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("ops", [".", "./sgetrf", "sgetrf,sgetrf/"])
def test_rejects_directory_aliases_before_build_cleanup(driver, ops):
    repo, _, _, env = driver("plain")
    (repo / "tests/CMakeLists.txt").touch()
    marker = repo / "build/existing-artifact"
    marker.parent.mkdir()
    marker.touch()
    result = _run_driver(repo, env, f"--ops={ops}")
    assert marker.is_file()
    assert result.returncode == 1
    assert "Invalid operator name" in result.stdout
    assert recorded_calls(env) == []


def test_multi_config_runs_operator(tmp_path):
    cmake = shutil.which("cmake")
    if not shutil.which("ninja") or cmake is None:
        pytest.skip("requires CMake and Ninja")
    if "Ninja Multi-Config" not in subprocess.check_output(
        [cmake_executable(), "--help"], text=True
    ):
        pytest.skip("requires Ninja Multi-Config")
    shutil.copyfile(REPO_ROOT / "build.sh", tmp_path / "build.sh")
    op = tmp_path / "tests/sgels"
    op.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "tests/CMakeLists.txt", op.parent / "CMakeLists.txt")
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.17)\nproject(probe C)\nadd_subdirectory(tests)\n"
        'install(FILES build.sh DESTINATION "${CMAKE_SOURCE_DIR}/installed")\n'
    )
    (op / "CMakeLists.txt").write_text("add_executable(sgels_test main.c)\n")
    (op / "main.c").write_text("int main(void) { return 0; }\n")
    result = subprocess.run(
        [bash_executable(), "build.sh", "--ops=sgels", "--run"],
        cwd=tmp_path,
        env=dict(
            os.environ,
            ASCEND_HOME_PATH=str(tmp_path),
            CMAKE_GENERATOR="Ninja Multi-Config",
        ),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[PASS] sgels_test" in result.stdout
