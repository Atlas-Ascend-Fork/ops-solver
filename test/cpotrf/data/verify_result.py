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
from pathlib import Path

import numpy as np

# 日志流由本脚本自身声明（stream=sys.stdout）：#662 起 verify_utils 不再做导入期
# basicConfig，输出流与导入顺序无关（历史劫持事故见 #661）。
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))
from verify_utils import read_binary_strict  # noqa: E402

TOLERANCE = 1e-4  # 相对因子最大模的误差阈值
ERROR_TOL = 1e-4


def load_complex_matrix(filepath, n):
    """从二进制文件加载复数矩阵 (实虚 float32 交错)"""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    # 大小不符即损坏（追加脏字节/截断），对齐 #202 read_binary_strict 口径直接
    # 失败（issue #465）：此前仅 warning，超量文件随后触发误导性的「数据量不足」。
    data = read_binary_strict(filepath, np.float32, n * n * 2)
    # 交错读取：每两个 float 组成一个复数
    real = data[0::2].reshape(n, n)
    imag = data[1::2].reshape(n, n)
    return real + 1j * imag


def log_failed_samples(diff, abs_diff, failed_indices, num_failed):
    logging.info("\n不合格元素示例 (最多显示10个):")
    logging.info("  行  列      实部误差        虚部误差        误差模")
    for count, (i, j) in enumerate(failed_indices):
        if count >= 10:
            break
        re_diff = diff[i, j].real
        im_diff = diff[i, j].imag
        mod = abs_diff[i, j]
        logging.info(
            f"  {i + 1:3d} {j + 1:3d}   {re_diff:12.6e}   {im_diff:12.6e}   {mod:12.6e}"
        )
    if num_failed > 10:
        logging.info(f"  ... 还有 {num_failed - 10} 个不合格元素未显示")


def factor_paths(uplo):
    """Return the generated and reference factor files for the chosen triangle."""
    names = {"U": ("U_gm.bin", "U_std.bin"), "L": ("L_gm.bin", "L_std.bin")}
    return tuple(f"test/cpotrf/data/output/{name}" for name in names.get(uplo, ()))


def require_files(paths):
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"错误: 文件 {path} 不存在")


def validate_diagonal(matrix, tolerance, uplo):
    diagonal = np.diag(matrix)
    if np.any(diagonal.real <= 0):
        logging.info("Cholesky factor has a nonpositive diagonal (uplo=%s).", uplo)
        return False
    if np.any(np.abs(diagonal.imag) > tolerance):
        logging.info("Cholesky factor has a nonreal diagonal (uplo=%s).", uplo)
        return False
    return True


def check_complex_matrix(uplo, n):
    if uplo not in ("U", "L"):
        raise ValueError(f"uplo must be 'U' or 'L', got {uplo!r}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    # 选择文件名并检查文件是否存在
    file_gm, file_std = factor_paths(uplo)
    require_files((file_gm, file_std))

    # 加载矩阵
    logging.info(f"正在加载矩阵: {file_gm} ...")
    A = load_complex_matrix(file_gm, n)
    logging.info(f"正在加载矩阵: {file_std} ...")
    B = load_complex_matrix(file_std, n)

    # 定义三角掩码
    if uplo == "U":
        mask = np.triu(np.ones((n, n), dtype=bool))
    else:
        mask = np.tril(np.ones((n, n), dtype=bool))

    # 所选三角中的非有限值不参与误差比较，也不受错配占比稀释（issue #347）
    if not (np.isfinite(A[mask]).all() and np.isfinite(B[mask]).all()):
        logging.info(
            "Non-finite output or reference cannot pass accuracy verification."
        )
        return False

    # 误差阈值跟随因子量级：固定绝对阈值在幅值远小于 1e-4 时会把 100 倍偏大的
    # 因子判过，在幅值远大于 1e-4 时又会把 1 ULP 的正确因子判失败。
    factor_scale = float(np.max(np.abs(B[mask])))
    if factor_scale == 0:
        logging.info("Cholesky reference factor is all zero (uplo=%s).", uplo)
        return False
    tolerance = TOLERANCE * factor_scale

    if not validate_diagonal(A, tolerance, uplo):
        return False

    # 只考虑三角部分的元素
    indices = np.argwhere(mask)  # (行, 列) 数组
    total = len(indices)

    # 计算误差（复数模）
    diff = np.zeros_like(A)
    np.subtract(A, B, out=diff, where=mask)
    abs_diff = np.abs(diff)

    # 判断合格
    qualified = abs_diff[mask] <= tolerance
    num_qualified = np.sum(qualified)
    num_failed = total - num_qualified

    logging.info(f"\n比较结果 (uplo={uplo}):")
    logging.info(f"三角部分元素总数: {total}")
    logging.info(f"合格元素数: {num_qualified} ({num_qualified / total * 100:.2f}%)")
    logging.info(f"不合格元素数: {num_failed} ({num_failed / total * 100:.2f}%)")

    # 打印不合格示例（最多10个）
    if num_failed > 0:
        log_failed_samples(diff, abs_diff, indices[~qualified], num_failed)
    else:
        logging.info("\n所有三角元素误差均在容忍范围内！")
    logging.info("误差阈值: %.6e (因子最大模 %.6e)", tolerance, factor_scale)
    return num_failed / total <= ERROR_TOL


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    u_success = check_complex_matrix("U", n)
    l_success = check_complex_matrix("L", n)
    return u_success and l_success


if __name__ == "__main__":
    try:
        res = main()
        if not res:
            logging.info("[Failed] Case accuracy verification failed.")
            sys.exit(1)
        else:
            logging.info("[Success] Case accuracy verification passed.")
            sys.exit(0)
    except Exception as e:
        logging.info(e)
        sys.exit(1)
