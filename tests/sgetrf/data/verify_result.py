#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
import logging
import os
import sys

import numpy as np

# 日志流显式声明（issue #662）：verify_utils 不再在导入期 basicConfig，
# 本脚本的输出流为 stdout：失配明细经 getrf_verify_utils 的 logging 输出，须与 print 的
# 判定文本同流（issue #665 口径）。
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils")
)
from getrf_verify_utils import (  # noqa: E402
    format_real,
    gemm,
    report_mismatches,
    report_norm_difference,
)
from lu_verify_utils import run_cli  # noqa: E402
from verify_utils import read_binary_strict  # noqa: E402

eps = 1e-3
error_tol = 1e-4


def parse_args(argv=None):
    raw = sys.argv[1:] if argv is None else list(argv)
    if len(raw) > 2:
        raise ValueError("expected at most two matrix dimensions (m, n)")
    parser = argparse.ArgumentParser(
        description="Verify sgetrf LU reconstruction accuracy."
    )
    parser.add_argument(
        "m", nargs="?", default="32", help="number of rows (default: 32)"
    )
    parser.add_argument(
        "n", nargs="?", default="32", help="number of columns (default: 32)"
    )
    args = parser.parse_args(raw)
    try:
        m = int(args.m)
        n = int(args.n)
    except ValueError as exc:
        raise ValueError(
            f"invalid matrix dimensions (m, n): {args.m!r}, {args.n!r}"
        ) from exc
    if m <= 0 or n <= 0:
        raise ValueError(f"matrix dimensions must be positive, got m={m}, n={n}")
    return m, n


def main(argv=None):
    m, n = parse_args(argv)
    t = min(m, n)

    # 读取输入文件（尾部不完整元素直接报错，issue #202）
    a = read_binary_strict(
        "./tests/sgetrf/data/input/A_gm.bin", np.float32, m * n
    ).reshape(m, n)
    x = read_binary_strict(
        "./tests/sgetrf/data/output/A_gm.bin", np.float32, m * n
    ).reshape(m, n)
    # 主元 dtype：本脚本按 uint32 读取（1-based 正值域 [1, m] 下 uint32/int32 等价），
    # 同族 sgetrs/cgetrs verify 按 int32 读取——跨测试 dtype 差异属设计等价（issue #601）。
    w = read_binary_strict("./tests/sgetrf/data/output/W_gm.bin", np.uint32, t).reshape(
        t
    )

    if not np.isfinite(a).all() or not np.isfinite(x).all():
        print("Non-finite input or LU output cannot pass accuracy verification.")
        return False

    # 根据 pivot 数组进行行交换；内容校验对齐同族 cgetrf 的 ValueError 形态
    # （issue #459）：此前裸 assert 在 python -O 下静默跳过且无上下文。
    # 逐列交换的序列对每列相同：先在行置换上顺序交换，再一次性取行（与逐列
    # a[[i, p], j] = a[[p, i], j] 等价），去掉 O(n·t) 的 Python 循环
    permutation = np.arange(m)
    for i in range(t):
        pivot = int(w[i])
        if not (i + 1 <= pivot <= m):
            raise ValueError(
                f"invalid pivot at index {i}: {pivot}, expected [{i + 1}, {m}]"
            )
        permutation[[i, pivot - 1]] = permutation[[pivot - 1, i]]
    a = a[permutation]

    # 计算 expected 结果
    b = gemm(x)
    if not np.isfinite(b).all():
        print("Non-finite LU product cannot pass accuracy verification.")
        return False

    print("-------------------------------------------------------")
    # 失配明细与计数由 getrf_verify_utils 统一（与 cgetrf 同口径）
    cnt = report_mismatches(a, b, eps, format_real)

    print(f"Wrong Indices: {cnt}, ratio: {cnt / (m * n):.4f}")
    report_norm_difference(a, b)

    return cnt / (m * n) <= error_tol


# 数据定位保持 cwd 相对路径（host 测试以 tmp_path 为 cwd 构造数据并运行，issue #448 口径）。
if __name__ == "__main__":
    sys.exit(run_cli(main))
