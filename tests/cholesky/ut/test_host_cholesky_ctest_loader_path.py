# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：cholesky 的 NPU CTest 必须把构建库目录前置到 LD_LIBRARY_PATH。"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CMAKE_FILE = ROOT / "tests" / "cholesky" / "CMakeLists.txt"
# 这五个用例都按路径加载 build/libops_solver.so：主库依赖同目录的 libcholesky_simt.so，
# 而主库不带 RUNPATH，加载器不会到主库所在目录解析它的依赖
NPU_TESTS = (
    "cholesky_c_api_smoke",
    "cholesky_numerical_boundaries",
    "cholesky_numerical_large",
    "cholesky_contracts",
    "cholesky_runtime_failures",
)
LOADER_VARIABLE = "CHOLESKY_TEST_LD_LIBRARY_PATH"


def environment_property(test_name):
    """Return the ENVIRONMENT property of the CTest, or None when absent."""
    text = CMAKE_FILE.read_text(encoding="utf-8")
    for call in re.findall(r"set_tests_properties\((.*?)\)\n", text, re.S):
        names = re.findall(r"\bcholesky_[a-z_]+\b", call.split("PROPERTIES")[0])
        if test_name not in names:
            continue
        match = re.search(r'ENVIRONMENT "([^"]*)"', call)
        return match.group(1) if match else None
    return None


@pytest.mark.parametrize("test_name", NPU_TESTS)
def test_npu_test_prepends_build_library_directory(test_name):
    environment = environment_property(test_name)
    assert environment is not None, test_name + " has no ENVIRONMENT property"
    prefix = "LD_LIBRARY_PATH=${" + LOADER_VARIABLE + "}"
    assert environment.startswith(prefix), environment


@pytest.mark.parametrize(
    "caller_path,expected_suffix",
    [
        (None, ""),
        ("", ""),
        ("/extra/lib", ":/extra/lib"),
    ],
)
def test_loader_path_has_no_trailing_empty_entry(
    tmp_path, caller_path, expected_suffix, cmake_binary
):
    # 对齐 build.sh --run 的做法：调用方已设置 LD_LIBRARY_PATH 时接在其前，否则只有构建库目录；
    # 尾随空项会被加载器解释为当前目录
    text = CMAKE_FILE.read_text(encoding="utf-8")
    start = text.index("if(DEFINED ENV{LD_LIBRARY_PATH}")
    end = text.index("endif()", start) + len("endif()")
    output = tmp_path / "loader_path.txt"
    probe = tmp_path / "probe.cmake"
    # 探针以脚本模式执行：先把主库目标名固定为 ops_solver，再执行被测代码块并写出结果
    probe.write_text(
        "set(OPS_SOLVER ops_solver)\n"
        + text[start:end]
        + '\nfile(WRITE "${OUTPUT_FILE}" "${%s}")\n' % LOADER_VARIABLE,
        encoding="utf-8",
    )
    env = {}
    for key, value in os.environ.items():
        if key != "LD_LIBRARY_PATH":
            env[key] = value
    if caller_path is not None:
        env["LD_LIBRARY_PATH"] = caller_path
    subprocess.run(
        [cmake_binary, "-DOUTPUT_FILE=" + str(output), "-P", str(probe)],
        check=True,
        env=env,
    )
    expected = "$<TARGET_FILE_DIR:ops_solver>" + expected_suffix
    assert output.read_text(encoding="utf-8") == expected


def test_arch_mismatch_stubs_keep_contract_on_host(
    tmp_path, acl_include, compile_and_run
):
    """非 950 构建的 cholesky_arch_mismatch CTest（#987）的 Host 版。

    桩与真机测试源码都只依赖公开头文件，不调用 ACL 运行时：在 Host 上直接编译运行，
    断言十四个入口的架构状态码与输出未被改写。需要 CANN 头文件（acl/acl.h），
    探测不到以 skip 结束。
    """
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host C++17 compiler required")
    if acl_include is None:
        pytest.skip("CANN acl/acl.h not found; set ACL_INCLUDE_PATH to run")
    output = compile_and_run(
        tmp_path / "cholesky-arch-mismatch-test",
        compiler,
        "-std=c++17",
        "-O0",
        "-I",
        str(ROOT / "include"),
        "-I",
        acl_include,
        str(ROOT / "src/cholesky/cholesky_unsupported.cpp"),
        str(ROOT / "tests/cholesky/unsupported_test.cpp"),
    )
    assert "[PASS] fourteen Cholesky symbols" in output, output


def test_cpu_ctests_keep_their_registration():
    """destroy 回归的 CTest 注册与 runtime_faults 的 LD_PRELOAD 注入不得丢失。"""
    text = CMAKE_FILE.read_text(encoding="utf-8")
    # cholesky_destroy_test 仍会被编译；删掉注册后 ctest 只是少跑这组 Host 销毁回归，Host 侧无任何报错
    expected = "add_test(NAME cholesky_destroy_ownership COMMAND cholesky_destroy_test)"
    assert expected in text
    # 不注入 cholesky_runtime_faults 时 test_runtime_failures.py 取不到 choleskyTestArm，该 CTest 启动即中断
    faults = re.search(
        r"add_test\(NAME cholesky_runtime_failures\s+COMMAND(.*?)--output", text, re.S
    )
    assert faults, "CMakeLists 缺少 cholesky_runtime_failures 的注册"
    assert 'env "LD_PRELOAD=$<TARGET_FILE:cholesky_runtime_faults>"' in faults.group(1)


def test_cholesky_and_complex_qr_share_the_npu_resource_lock():
    files = (
        CMAKE_FILE,
        ROOT / "tests/complex_qr/CMakeLists.txt",
        ROOT / "tests/complex_qr/adapter.cmake",
    )
    locks = []
    for path in files:
        lock = re.search(r"\bRESOURCE_LOCK\s+(\w+)", path.read_text(encoding="utf-8"))
        assert lock is not None, path
        locks.append(lock.group(1))
    assert len(set(locks)) == 1, locks
