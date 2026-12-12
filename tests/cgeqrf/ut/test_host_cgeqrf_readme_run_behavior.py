# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cgeqrf 测试 README 不得把精度比对成功输出承诺给 build.sh --run。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
README = ROOT / "tests" / "cgeqrf" / "README.md"
RUN_TESTS = ROOT / "tests" / "cgeqrf" / "run_tests.sh"
BUILD_SCRIPT = ROOT / "build.sh"
RUN_SKIPS_BINARY = "`--run` 不运行文件样例的 `cgeqrf_test`"


def readme_text():
    """返回 tests/cgeqrf/README.md 全文。"""
    return README.read_text(encoding="utf-8")


def test_run_no_longer_promises_accuracy_verification_passed():
    """--run 不执行 cgeqrf_test，README 不得出现其精度比对成功输出。"""
    assert "[Success] Case accuracy verification passed." not in readme_text()


def test_readme_states_run_does_not_execute_cgeqrf_test():
    """README 须写明 --run 不运行文件样例的 cgeqrf_test。"""
    assert RUN_SKIPS_BINARY in readme_text()


def test_build_script_run_prefers_run_tests():
    """README 所述 --run 行为的来源：build.sh --run 对提供 run_tests.sh 的算子只执行该脚本。"""
    script = BUILD_SCRIPT.read_text(encoding="utf-8")
    assert 'TEST_RUNNER="${BASE_PATH}/tests/${op}/run_tests.sh"' in script
    assert 'if [ -f "${TEST_RUNNER}" ]; then' in script


def test_run_tests_delegates_to_package_runner():
    """tests/cgeqrf/run_tests.sh 仍转交 complex_qr 的包运行脚本，自身不运行 cgeqrf_test。"""
    script = RUN_TESTS.read_text(encoding="utf-8")
    assert "complex_qr/run_package.sh" in script
    assert "cgeqrf_test" not in script
