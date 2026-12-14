# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cgeqrf README 与实际 --run 路由（声明式套件 + complex_qr 包运行器）保持一致。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
README = ROOT / "tests" / "cgeqrf" / "README.md"
RUN_TESTS = ROOT / "tests" / "cgeqrf" / "run_tests.sh"
BUILD_SCRIPT = ROOT / "build.sh"
SMOKE_SCRIPT = ROOT / "scripts" / "ci" / "smoke_suite.sh"


def readme_text():
    """返回 tests/cgeqrf/README.md 全文。"""
    return README.read_text(encoding="utf-8")


def test_readme_documents_declared_suite():
    """README 须写明冒烟已迁到声明式套件（st/cases.json + qr_residual 判据）。"""
    text = readme_text()
    assert "st/cases.json" in text
    assert "qr_residual" in text


def test_readme_keeps_the_complex_qr_package_runner():
    """README 的包运行器说明仍在：run_tests.sh 转交 complex_qr/run_package.sh。"""
    assert "complex_qr/run_package.sh" in readme_text()
    script = RUN_TESTS.read_text(encoding="utf-8")
    assert "complex_qr/run_package.sh" in script
    assert "cgeqrf_test" not in script


def test_build_script_runs_declared_suite_and_package_runner():
    """build.sh --run 对 cgeqrf 先跑声明式 runner，再保留 complex_qr 包运行器。"""
    script = BUILD_SCRIPT.read_text(encoding="utf-8")
    assert 'DECLARED_CASES="${BASE_PATH}/tests/${op}/st/cases.json"' in script
    assert (
        'if [ "${op}" = "cgeqrf" ] && [ -f "${BASE_PATH}/tests/${op}/run_tests.sh" ]; then'
        in script
    )


def test_smoke_suite_keeps_cgeqrf_package_runner():
    """smoke_suite.sh 的声明分支对 cgeqrf 仍二次执行 run_tests.sh。"""
    script = SMOKE_SCRIPT.read_text(encoding="utf-8")
    assert (
        'if [ "${op}" = cgeqrf ] && [ -f "tests/${op}/run_tests.sh" ]; then' in script
    )
