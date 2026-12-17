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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common" / "complex_qr"))


# 命名避开 pytest 收集（issue #470）：本文件是 run_package.sh 以
# --library/--device 调用的 CLI 脚本，test_* 前缀会被 pytest 误收集报
# fixture 'rt' not found。
def cungqr_case(rt, dims, mats):
    """单条用例：Cungqr 原地覆盖 A，每次计时前重新上传原始反射器，避免重复调用叠加 Q。"""
    from test_support import timed_run

    m, n, k = dims
    padded, tau, ref = mats

    def invoke():
        da = rt.upload(padded)
        dt = rt.upload(tau[:k]) if k else None
        rt.run("aclsolverCungqr", [m, n, k, da, m + 8, dt])
        return da

    da = timed_run(f"op=cungqr m={m} n={n} k={k}", invoke)
    got = rt.download(da, padded.shape)
    np.testing.assert_allclose(got[:m], ref, rtol=2e-4, atol=3e-5)
    np.testing.assert_array_equal(got[m:], padded[m:])


def check_operator(rt):
    from independent import matrix
    from test_support import require

    rng = np.random.default_rng(951)
    for m, n, k in [(1, 1, 1), (7, 5, 3), (65, 33, 17), (257, 131, 129), (7, 5, 0)]:
        qr, tau, _, info = cgeqrf(matrix(rng, m, max(k, 1)))
        require(info == 0)
        padded = np.full((m + 8, n), 17 + 19j, dtype=np.complex64, order="F")
        padded[:m] = 0
        padded[:m, :k] = qr[:, :k]
        ref, _, info = (
            cungqr(np.asfortranarray(padded[:m]), tau[:k])
            if k
            else (np.eye(m, n, dtype=np.complex64), None, 0)
        )
        require(info == 0)

        cungqr_case(rt, (m, n, k), (padded, tau, ref))
        rt.free_all()


if __name__ == "__main__":
    from independent import run

    run(check_operator)
