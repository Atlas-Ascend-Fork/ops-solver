# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import sys
from pathlib import Path
import numpy as np
from scipy.linalg.lapack import cgeqrf, cungqr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common" / "complex_qr"))


# 命名避开 pytest 收集（issue #470）：本文件是 run_package.sh 以
# --library/--device 调用的 CLI 脚本，test_* 前缀会被 pytest 误收集报
# fixture 'rt' not found。
def cunmqr_case(rt, dims, mats):
    """单条用例：Cunmqr 原地更新 C，每次计时前重新上传 A/C，避免重复施加 Q。"""
    from test_support import timed_run

    order, side, trans, m, n, k = dims
    qr, tau, q, source = mats
    a = np.full((order + 8, order), 17 + 19j, dtype=np.complex64, order="F")
    a[:order] = qr
    c = np.full((m + 8, n), 17 + 19j, dtype=np.complex64, order="F")
    c[:m] = source

    def invoke():
        da = rt.upload(a)
        dt = rt.upload(tau[:k])
        dc = rt.upload(c)
        rt.run(
            "aclsolverCunmqr",
            [side, trans, m, n, k, da, order + 8, dt, dc, m + 8],
        )
        return da, dc

    da, dc = timed_run(f"op=cunmqr side={side} trans={trans} m={m} n={n} k={k}", invoke)
    got = rt.download(dc, c.shape)
    opq = q if trans == 0 else q.conj().T
    expected = opq @ source if side == 0 else source @ opq
    np.testing.assert_allclose(got[:m], expected, rtol=2e-4, atol=3e-5)
    np.testing.assert_array_equal(got[m:], c[m:])
    np.testing.assert_array_equal(rt.download(da, a.shape), a)


def check_operator(rt):
    from independent import matrix
    from test_support import require

    rng = np.random.default_rng(952)
    for order, columns, k in [(7, 5, 3), (65, 33, 17), (257, 131, 129)]:
        qr, tau, _, info = cgeqrf(matrix(rng, order, order))
        require(info == 0)
        q, _, info = cungqr(qr, tau[:k])
        require(info == 0)
        for side in (0, 1):
            for trans in (0, 2):
                m, n = (order, columns) if side == 0 else (columns, order)
                source = matrix(rng, m, n)
                cunmqr_case(rt, (order, side, trans, m, n, k), (qr, tau, q, source))
                rt.free_all()


if __name__ == "__main__":
    from independent import run

    run(check_operator)
