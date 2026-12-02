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
    format_complex_parts,
    report_mismatches,
)
from verify_utils import read_binary_strict  # noqa: E402

eps = 1e-3
error_tol = 1e-4


def gemm(a):
    """矩阵乘法,用于验证 LU 分解结果：L（严格下三角+单位对角）@ U（上三角），交由 BLAS 计算

    逐元素三重循环与下方逐元素比对叠加为 O(n³) 的 Python 级开销，1024² 需约 150s，
    大阶数校验不可用；矩阵乘本身等价，改用分块 BLAS。
    """
    m, n = a.shape
    k = min(m, n)
    lower = np.tril(a[:, :k], -1)
    diagonal = np.arange(k)
    lower[diagonal, diagonal] = 1.0
    return lower @ np.triu(a[:k, :])


def l1norm(a):
    """计算矩阵的 L1 范数"""
    return np.max(np.sum(np.abs(a), axis=0))


def main():
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    t = min(m, n)

    # 读取输入文件（尾部不完整元素直接报错，issue #202）
    a = read_binary_strict(
        "./test/cgetrf/data/input/A_gm.bin", np.complex64, m * n
    ).reshape(m, n)
    x = read_binary_strict(
        "./test/cgetrf/data/output/A_gm.bin", np.complex64, m * n
    ).reshape(m, n)
    # 主元 dtype：本脚本按 uint32 读取（1-based 正值域 [1, m] 下 uint32/int32 等价），
    # 同族 sgetrs/cgetrs verify 按 int32 读取——跨测试 dtype 差异属设计等价（issue #601）。
    w = read_binary_strict("./test/cgetrf/data/output/W_gm.bin", np.uint32, t).reshape(
        t
    )

    if not np.isfinite(a).all() or not np.isfinite(x).all():
        print("Non-finite input or LU output cannot pass accuracy verification.")
        return False

    # 根据 pivot 数组进行行交换：各列的交换序列相同，先在行置换上顺序交换再一次性
    # 取行（与逐列 a[[i, p], j] = a[[p, i], j] 等价），去掉 O(n·t) 的 Python 循环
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

    # Finite complex64 components can have a magnitude above FLT_MAX.
    a = a.astype(np.complex128)
    b = b.astype(np.complex128)
    print("-------------------------------------------------------")
    # 失配明细与计数由 getrf_verify_utils 统一（与 sgetrf 同口径）
    cnt = report_mismatches(a, b, eps, format_complex_parts)

    print(f"Wrong Indices: {cnt}, ratio: {cnt / (m * n):.4f}")
    print(f"l1norm diff: {l1norm(a - b) / l1norm(a):.8f}")

    return cnt / (m * n) <= error_tol


# 数据定位保持 cwd 相对路径（host 测试以 tmp_path 为 cwd 构造数据并运行，issue #448 口径）。
if __name__ == "__main__":
    try:
        res = main()
        if not res:
            print("[Failed] Case accuracy verification failed.")
            sys.exit(1)
        else:
            print("[Success] Case accuracy verification passed.")
            sys.exit(0)
    except Exception as e:
        print(e)
        sys.exit(1)
