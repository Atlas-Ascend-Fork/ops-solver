# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Strict binary reader and inverse-product helper shared by solver verification code.

求逆族（sgetri/cgetri/cgetri_batched/cmatinv_batched）的存量 ``verify_inverse`` /
``verify_batched_inverse`` 判据已迁入声明式冒烟框架
（``tests/common/solver_smoke/compare.py`` 的 ``inverse_residual`` 策略，阈值同源：
rtol=5e-3、atol=5e-3、mismatch_rate=1e-4），旧 ``data/verify_result.py`` 随之删除。
本模块保留两个仍有跨套件消费者的原语：``read_binary_strict``（cholesky fixtures、
lu_verify_utils 与公共 compare 的严格读取）与 ``inverse_product``（公共 compare 的
逆乘积加宽口径）。

本模块不再在导入期 basicConfig（issue #662）：模块级日志配置是导入副作用，
会把后配置消费方的 stream 声明静默吞掉（basicConfig 在 root 已有 handler 时
为 no-op，cpotrf 13 红与 #661 均由此而来）。日志流由各消费脚本自行声明。
"""

import os

import numpy as np


def read_binary_strict(path, dtype, expected_count=None):
    """按 dtype 读取二进制文件，尾部不足一个完整元素时直接报错（issue #202）。

    numpy.fromfile 会静默丢弃末尾不组成完整元素的字节，损坏文件（截断或
    追加脏字节）会被后续 reshape/数量校验误判为成功。这里显式校验文件
    字节数必须是元素大小的整数倍。expected_count 非空时额外校验实际
    元素数等于期望值——截断文件丢失部分元素时不再依赖调用方 reshape
    报裸错（issue #598）。
    """
    dtype = np.dtype(dtype)
    with open(path, "rb") as stream:
        file_size = os.fstat(stream.fileno()).st_size
        count, remainder = divmod(file_size, dtype.itemsize)
        if remainder:
            raise ValueError(
                f"corrupted binary file {path}: size {file_size} is not a multiple "
                f"of element size {dtype.itemsize} for dtype {dtype.name}"
            )
        if expected_count is not None and count != expected_count:
            raise ValueError(
                f"corrupted binary file {path}: expected {expected_count} elements, "
                f"got {count} (truncated or extended)"
            )
        data = np.fromfile(stream, dtype=dtype, count=count)
        if data.size != count or os.fstat(stream.fileno()).st_size != file_size:
            raise ValueError(
                f"corrupted binary file {path}: size changed while reading"
            )
    return data


def inverse_product(a, inv_a):
    """Accumulate the inverse check before rounding for the output range check."""
    storage_dtype = np.result_type(a.dtype, inv_a.dtype)
    reference_dtype = np.result_type(storage_dtype, np.float64)
    product = a.astype(reference_dtype) @ inv_a.astype(reference_dtype)
    with np.errstate(over="ignore"):
        return product.astype(storage_dtype)
