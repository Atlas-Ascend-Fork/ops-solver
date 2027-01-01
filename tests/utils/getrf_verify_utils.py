# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cgetrf/sgetrf verify 共用比对口径：零参考退化、失配明细的顺序与限流。"""

import logging
import math

import numpy as np

LOGGER = logging.getLogger(__name__)
MAX_BAD_PRINT = 32


def error_ratio(reference, actual):
    """相对误差（逐元素）；参考值为 0 时相对差无定义，退化为绝对误差（issue #703）"""
    with np.errstate(invalid="ignore", divide="ignore"):
        error = np.abs(reference - actual)
        scale = np.abs(reference)
        return np.divide(error, scale, out=error, where=scale > 0)


def first_mismatches(bad, limit):
    """Yield up to limit entries in column-major diagnostic order."""
    for j in np.flatnonzero(np.any(bad, axis=0)):
        for i in np.flatnonzero(bad[:, j])[:limit]:
            yield int(i), int(j)
            limit -= 1
        if not limit:
            break


def report_mismatches(reference, actual, eps, format_value):
    """统计失配元素并按 j 外层、i 内层的顺序输出前 MAX_BAD_PRINT 条，返回失配总数。"""
    # 失配 = 相对误差 > eps 或 actual/reference 非有限（issue #1725：reference 含 NaN/Inf 时
    # ratio 为 NaN、其余条件同时失真，非有限参考值必须显式计入失配）；format_value 把一个
    # 元素格式化为日志里的
    # 「golden/actual」文本（cgetrf 为实部、虚部两段，sgetrf 为单个实数）。输出流由
    # 调用方 verify 脚本的 basicConfig 决定（tests/utils/README 的日志流约定）
    ratio = error_ratio(reference, actual)
    bad = (ratio > eps) | ~np.isfinite(actual) | ~np.isfinite(reference)
    for i, j in first_mismatches(bad, MAX_BAD_PRINT):
        LOGGER.info(
            "index: %d, %d, golden: %s, actual: %s, ratio: %.4f",
            i,
            j,
            format_value(reference[i, j]),
            format_value(actual[i, j]),
            ratio[i, j],
        )
    return int(bad.sum())


def format_complex_parts(value):
    """复数按「实部, 虚部」两段输出，与 cgetrf verify 的既有日志格式一致。"""
    return f"{value.real:.4f}, {value.imag:.4f}"


def format_real(value):
    """实数单值输出，与 sgetrf verify 的既有日志格式一致。"""
    return f"{value:.4f}"


def gemm(a):
    """矩阵乘法,用于验证 LU 分解结果：L（严格下三角+单位对角）@ U（上三角），交由 BLAS 计算

    逐元素三重循环与下方逐元素比对叠加为 O(n³) 的 Python 级开销，1024² 需约 150s，
    大阶数校验不可用；矩阵乘本身等价，改用分块 BLAS。
    """
    a = np.asarray(a)
    storage = a.dtype
    a = a.astype(np.result_type(storage, np.float64), copy=False)
    m, n = a.shape
    k = min(m, n)
    lower = np.tril(a[:, :k], -1)
    diagonal = np.arange(k)
    lower[diagonal, diagonal] = 1.0
    upper = np.triu(a[:k, :])
    product = lower @ upper
    # Only revisit entries where rounding in the dot product can dominate the result.
    scale = np.abs(lower) @ np.abs(upper)
    bound = k * np.finfo(np.float64).eps * scale
    for i, j in zip(
        *np.nonzero((scale > 0) & np.isfinite(scale) & (np.abs(product) <= bound))
    ):
        terms = lower[i] * upper[:, j]
        value = math.fsum(terms.real)
        if np.iscomplexobj(terms):
            value = complex(value, math.fsum(terms.imag))
        product[i, j] = value
    return product.astype(storage, copy=False)


def report_norm_difference(reference, actual):
    """Print the relative matrix 1-norm error, or its absolute value at zero scale."""
    dtype = np.result_type(reference.dtype, actual.dtype, np.float64)
    reference = reference.astype(dtype, copy=False)
    actual = actual.astype(dtype, copy=False)
    scale = np.linalg.norm(reference, ord=1)
    difference = np.linalg.norm(reference - actual, ord=1)
    if scale == 0:
        LOGGER.info("l1norm diff (zero reference, absolute): %.8f", difference)
    else:
        LOGGER.info("l1norm diff: %.8f", difference / scale)
