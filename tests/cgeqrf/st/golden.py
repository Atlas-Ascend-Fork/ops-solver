#
# PACO GEQRF — An I/O-Efficient Parallel QR
# Factorization for Heterogeneous Architectures
#
# Copyright (c) 2026 Shina Guo <fs20091003@163.com>, Yuan Tang <yuantang@fudan.edu.cn>
# All rights reserved.
#
# This software is dual-licensed:
#   1) Community license: use, modify, and redistribute freely under the
#      GNU General Public License v3 or later (GPL-3.0-or-later);
#   2) Commercial license: for closed-source or commercial use / redistribution,
#      contact the copyright holder for a separate license.
# You may choose either. Default terms are GPL-3.0-or-later.
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This program is free software: you may redistribute it and/or modify it under
# the terms of the GPL. It is distributed "as is", without warranty.
# See COPYING-PACO (full GPL) and LICENSE-PACO (dual licensing notice) at the repo root.
# Commercial licensing contact: yuantang@fudan.edu.cn
#
# -------------------------------------------------------------------------
# 中文版 (Chinese):
#
# PACO GEQRF — An I/O-Efficient Parallel QR
# Factorization for Heterogeneous Architectures
#
# 本软件采用双重许可（dual licensing）：
#   1) 社区许可：依据 GNU 通用公共许可证第 3 版或（你选择的）更新版本
#      （GPL-3.0-or-later）自由使用、修改与再分发；
#   2) 商业许可：闭源商用 / 再分发请与版权人联系获取单独授权。
# 二者任选其一。默认条款以 GPL-3.0-or-later 为准。
#
# 本程序是自由软件，你可依 GPL 条款重新发布或修改；基于“原样”提供，无担保。
# 详情见仓库根目录 COPYING-PACO（GPL 全文）与 LICENSE-PACO（双重许可说明）。
# 商业授权联系：yuantang@fudan.edu.cn

"""CPU-side data construction for the declared cgeqrf smoke suite.

复现旧 ``data/gen_data.py`` 的输入构造：``np.random.seed(42)`` 全局流依次取
``randn(m, n)``（实部）与 ``randn(m, n)``（虚部）并回落 float32，再按 ``zero_ratio``
随机整列置零。这里用 ``np.random.RandomState(42)`` 的独立实例复现同一全局流，逐字节
一致，且不再依赖进程级 seed 状态。零列注入沿用 #854 的口径：至少保留一列非零
（``num_zero_cols = min(num_zero_cols, n - 1)``），否则 ``A ≡ 0`` 会让 DQRT01 的分母
为 0 直接判 0 比值，用例什么都不校验。

cgeqrf 是分解类算子：复数 Householder 的相位不唯一，R / Householder 向量 / tau 都无法
与 CPU 分解逐元素对齐，故判据为后向（``qr_residual`` 三判据，见 cases.json 的 accuracy
声明），本模块不需要产出 golden 参考文件。
"""

import numpy as np

STORAGE_DTYPE = "complex64"
# 旧 gen_data.py 的固定种子：设备侧行为对齐的前提，勿随意改动。
LEGACY_SEED = 42


def gen_inputs(case, rng):
    """Reproduce the legacy random complex input byte for byte.

    ``rng`` 由框架按用例 seed 构造；本算子的历史数据固定使用全局 ``seed(42)`` 流，
    故忽略入参，与 cgetrf/sgetrs 等声明式套件保持同一「复现存量构造」口径。调用次序
    （先整块实部、再整块虚部、最后零列的 ``choice``）与旧脚本逐字一致，保证 RandomState
    流的消费顺序不变。
    """
    del rng
    m = int(case["m"])
    n = int(case["n"])
    zero_ratio = float(case.get("zero_ratio", 0.0))
    state = np.random.RandomState(LEGACY_SEED)
    real_part = state.randn(m, n).astype(np.float32)
    imag_part = state.randn(m, n).astype(np.float32)
    matrix = (real_part + 1j * imag_part).astype(np.complex64)
    if zero_ratio > 0:
        num_zero_cols = int(round(n * zero_ratio))
        if num_zero_cols == 0:
            num_zero_cols = 1
        # 至少保留一列非零（#854）：全零矩阵会让 DQRT01 分母为 0 而侥幸判过。
        num_zero_cols = min(num_zero_cols, n - 1)
        matrix[:, state.choice(n, size=num_zero_cols, replace=False)] = 0.0 + 0.0j
    return {"A": np.ascontiguousarray(matrix)}


def golden(case, inputs):
    """No CPU reference: the QR verdict is backward (Q from device factors and tau)."""
    del case, inputs
    return {}
