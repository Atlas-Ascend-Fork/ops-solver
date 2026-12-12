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

# 日志流显式声明（issue #662）：verify_utils 不再在导入期 basicConfig，
# 本脚本的输出流由自身决定（默认 stderr，与既有行为一致）。
logging.basicConfig(level=logging.INFO, format="%(message)s")

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils")
)
from verify_utils import verify_batched_inverse  # noqa: E402

# for float32
RELATIVE_TOL = 5e-3
ABSOLUTE_TOL = 5e-3
ERROR_TOL = 1e-4


def verify_result(input_path, inv_path, batch_size, order):
    return verify_batched_inverse(
        input_path,
        inv_path,
        batch_size,
        order,
        tolerances=(RELATIVE_TOL, ABSOLUTE_TOL, ERROR_TOL),
    )


# 数据定位保持 cwd 相对路径（host 测试以 tmp_path 为 cwd 构造数据并运行，issue #448 口径）。
if __name__ == "__main__":
    try:
        # 参数序与同目录 gen_data.py 及 cmatinv_batched_test 保持一致：(n, batchSize)
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
        batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 2

        res = verify_result(
            "./tests/cmatinv_batched/data/input/A_gm.bin",
            "./tests/cmatinv_batched/data/output/Ainv_gm.bin",
            batch_size,
            n,
        )

        if not res:
            print("[Failed] Case accuracy verification failed.")
            sys.exit(1)
        else:
            print("[Success] Case accuracy verification passed.")
            sys.exit(0)
    except Exception as e:
        print(e)
        sys.exit(1)
