# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Checks remain active under python -O; JSON diagnostics retain their format."""

import inspect
import logging
import os
import sys
import time
from os.path import basename

LOGGER = logging.getLogger("complex_qr_tests")
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False
if not LOGGER.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(handler)


def require(condition, message="Test condition failed"):
    if not condition:
        caller = inspect.stack()[1]
        location = "{}:{}".format(basename(caller.filename), caller.lineno)
        raise AssertionError("{}: {}".format(location, message))


def report(message):
    LOGGER.info("%s", message)


SOLVER_PERF = os.environ.get("SOLVER_PERF") == "1"


def _perf_repeats():
    """SOLVER_PERF_REPEAT：仅接受正整数，非法/缺省回退 3（避免除零）。"""
    value = os.environ.get("SOLVER_PERF_REPEAT", "3")
    if not value.isdigit():
        return 3
    repeats = int(value)
    return repeats if 1 <= repeats <= 100000 else 3


SOLVER_PERF_REPEAT = _perf_repeats()


def timed_run(label, run):
    """执行 run 并按需输出 [PERF]，返回最后一次调用的结果。"""
    result = run()
    if not SOLVER_PERF:
        return result
    repeats = max(1, SOLVER_PERF_REPEAT)
    best = float("inf")
    total = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        result = run()
        micros = (time.perf_counter() - start) * 1e6
        best = min(best, micros)
        total += micros
    avg_us = 0.0
    if repeats != 0:
        avg_us = total / repeats
    report(f"[PERF] {label} min_us={best:.1f} avg_us={avg_us:.1f} repeats={repeats}")
    return result
