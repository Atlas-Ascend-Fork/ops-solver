# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared input/reference builders for declared smoke suites.

这是"公共用例生成工具"的数值部分：算子 ``golden.py`` 只声明用哪种构造与参数，
矩阵生成与 CPU 参考实现集中在此，避免每个算子复制一份 numpy 代码（迁移前仓库里
有二十多份 gen_data.py 各写了一套正定矩阵构造）。

构造方式与存量脚本同族，保证迁移后样本统计性质不变：

- 实数（spotrf/sgetrf 类）：``A = X Xᵀ / n + shift·I``，X 为标准正态；
- 复数（cpotrf/cheevj 类）：``A = X Xᴴ + shift·I``，``X = (N(0,1)+iN(0,1))/sqrt(2n)``。

参考实现以 float64/complex128 计算后再降回存储 dtype；设备 kernel 是 FP32，逐元素
阈值由 compare 侧按参考因子量级给出，本模块只负责数学参考。
"""

import numpy as np

from solver_smoke import generator

# 正定构造的默认对角偏移：保证严格正定，同时避免 FP32 溢出（见 #1206）。
DEFAULT_SHIFT = 1.0


def _cast(matrix, dtype_name, owner):
    return np.ascontiguousarray(
        np.asarray(matrix, dtype=generator.numpy_dtype(dtype_name, owner))
    )


def positive_definite(
    n, seed, dtype_name="float32", shift=DEFAULT_SHIFT, owner="matrix"
):
    """Build a strictly positive-definite (Hermitian) sample matrix.

    ``shift`` 加在对角上保证非奇异；构造后强制 (Hermitian) 对称化，消除浮点误差带来
    的极小反对称分量。非有限结果（例如 FP32 溢出）直接报错而非写出脏数据。
    """
    if n < 1:
        raise ValueError(f"{owner}: n must be positive, got {n}")
    if not np.isfinite(shift) or shift <= 0:
        raise ValueError(
            f"{owner}: shift must be a positive finite number, got {shift}"
        )
    rng = np.random.default_rng(seed)
    if dtype_name.startswith("complex"):
        scale = np.sqrt(2.0 * n)
        x = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / scale
        gram = x @ x.conj().T
    else:
        x = rng.standard_normal((n, n))
        gram = (x @ x.T) / n
    matrix = gram + shift * np.eye(n, dtype=gram.dtype)
    matrix = (matrix + matrix.conj().T) * 0.5
    result = _cast(matrix, dtype_name, owner)
    if not np.isfinite(result).all():
        raise ValueError(
            f"{owner}: generated matrix contains non-finite values (n={n}, dtype={dtype_name})"
        )
    return result


def cholesky_factor(matrix, upper=False, dtype_name=None, owner="factor"):
    """CPU Cholesky factor of a Hermitian positive-definite matrix.

    ``dtype_name`` 缺省时沿用输入 dtype；返回下三角 L（``upper=True`` 时返回 U=Lᴴ），
    非选三角保留原值，由 compare 侧的三角掩码决定比较范围。
    """
    source = np.asarray(matrix)
    work = np.complex128 if np.iscomplexobj(source) else np.float64
    factor = np.linalg.cholesky(source.astype(work))
    result = factor.conj().T if upper else factor
    return _cast(result, dtype_name or str(source.dtype), owner)


def matrix_norm1(matrix):
    """Column-sum 1-norm of a (stack of) matrix, matching LAPACK ?lange('1')."""
    return float(np.max(np.sum(np.abs(matrix), axis=-2)))
