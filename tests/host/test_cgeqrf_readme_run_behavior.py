# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cgeqrf 测试 README 不得把精度比对成功输出承诺给 build.sh --run。"""

from pathlib import Path

README = Path(__file__).resolve().parents[2] / "test" / "cgeqrf" / "README.md"
RUN_SKIPS_BINARY = "`--run` 不运行文件样例的 `cgeqrf_test`"


def readme_text():
    """返回 test/cgeqrf/README.md 全文。"""
    return README.read_text(encoding="utf-8")


def test_run_no_longer_promises_accuracy_verification_passed():
    """--run 不执行 cgeqrf_test，README 不得出现其精度比对成功输出。"""
    assert "[Success] Case accuracy verification passed." not in readme_text()


def test_readme_states_run_does_not_execute_cgeqrf_test():
    """README 须写明 --run 不运行文件样例的 cgeqrf_test。"""
    assert RUN_SKIPS_BINARY in readme_text()
