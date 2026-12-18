# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: ComplexQr Divide avoids intermediate overflow on finite quotients."""

import shutil
import subprocess
from pathlib import Path

import pytest

from ascendc_stub import build_kernel_op_header

ROOT = Path(__file__).resolve().parents[3]

_KERNEL_OP_TAIL = r"""template <typename T>
inline void DataCopyPad(const LocalTensor<T>&, const GlobalTensor<T>&,
                        const DataCopyExtParams&, const DataCopyPadExtParams<T>&) {}
template <typename T>
inline void DataCopyPad(const GlobalTensor<T>&, const LocalTensor<T>&,
                        const DataCopyExtParams&) {}
inline int GetBlockIdx() { return 0; }
inline int GetBlockNum() { return 1; }
"""

KERNEL_OP_STUB = build_kernel_op_header(_KERNEL_OP_TAIL)

ASC_SIMT_STUB = r"""#pragma once
#define __simt_callee__
inline float asc_shfl_down(float v, int) { return v; }
inline float asc_shfl(float v, int) { return v; }
"""

DRIVER = r"""#include <cassert>
#include <cmath>
#include "src/utils/complex_qr/arch35/complex_qr_device_helpers.h"

static bool Near(float got, float expect, float tol = 1e-4f) {
    return std::isfinite(got) && std::fabs(got - expect) <= tol * std::fabs(expect);
}

int main() {
    {
        Complex q = Divide({1.785e38f, -1.06e37f}, {0.3049f, 0.2439f});
        assert(Near(q.r, 3.40039e38f, 1e-3f) && Near(q.i, -3.06774e38f, 1e-3f));
    }
    {
        // Subnormal cases assume IEEE-754 gradual underflow; non-FTZ follows.
        const float u = 1.40129846e-45f;
        Complex q1 = Divide({3.0e-7f, 0.0f}, {2.0f * u, u});
        assert(Near(q1.r, 8.56349e37f, 1e-3f) && Near(q1.i, -4.28174e37f, 1e-3f));
        Complex q2 = Divide({3.0e-7f, 0.0f}, {u, 2.0f * u});
        assert(Near(q2.r, 4.28174e37f, 1e-3f) && Near(q2.i, -8.56349e37f, 1e-3f));
        Complex q3 = Divide({3.0e-3f, 0.0f}, {2.0e-35f, 1.0e-35f});
        assert(Near(q3.r, 1.2e32f, 1e-3f) && Near(q3.i, -6.0e31f, 1e-3f));
    }
    {
        Complex q = Divide({7.0f, 0.0f}, {2.0e-38f, 2.0e-38f});
        assert(Near(q.r, 1.75e38f) && Near(q.i, -1.75e38f));
    }
    {
        Complex q = Divide({2.5e38f, 2.5e38f}, {1.0f, 1.0f});
        assert(Near(q.r, 2.5e38f) && std::isfinite(q.i) && std::fabs(q.i) <= 1e32f);
    }
    {
        Complex q = Divide({2.0e38f, 0.0f}, {2.0e38f, 2.0e38f});
        assert(Near(q.r, 0.5f) && Near(q.i, -0.5f));
    }
    {
        Complex q = Divide({0.2f, 0.0f}, {5.0e-40f, 5.0e-40f});
        assert(Near(q.r, 2.0e38f, 1e-2f) && Near(q.i, -2.0e38f, 1e-2f));
    }
    {
        Complex q = Divide({1.0e-30f, 2.0e-30f}, {3.0e-30f, 4.0e-30f});
        assert(Near(q.r, 0.44f) && Near(q.i, 0.08f));
    }
    {
        Complex q = Divide({1.0f, 2.0f}, {0.0f, 0.0f});
        assert(std::isnan(q.r) && std::isnan(q.i));
    }
    return 0;
}
"""


def test_complex_qr_divide_avoids_intermediate_overflow(tmp_path):
    """Ensure Divide handles large, tiny, and subnormal finite inputs safely."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for complex_qr Divide range test")
    inc = tmp_path / "inc"
    (inc / "simt_api").mkdir(parents=True)
    (inc / "kernel_operator.h").write_text(KERNEL_OP_STUB, encoding="utf-8")
    (inc / "simt_api" / "asc_simt.h").write_text(ASC_SIMT_STUB, encoding="utf-8")
    drv = tmp_path / "driver.cpp"
    drv.write_text(DRIVER, encoding="utf-8")
    exe = tmp_path / "cqr_divide_test"
    cmd = [
        compiler, "-std=c++17", "-O2", "-I" + str(inc), "-I" + str(ROOT),
        str(drv), "-o", str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
