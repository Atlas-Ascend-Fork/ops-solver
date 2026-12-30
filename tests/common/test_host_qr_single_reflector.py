# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the single-reflector device arithmetic with synchronous host shuffles."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

STUB = r"""
#include <cmath>
#include <cstdint>
#include <pthread.h>
#include <thread>
#define __gm__
#define __simt_callee__
#define __simt_vf__
#define __aicore__
#define __global__
#define LAUNCH_BOUND(n)
#define KERNEL_TASK_TYPE_DEFAULT(t)
namespace AscendC {
unsigned GetBlockIdx() { return 0; }
unsigned GetBlockNum() { return 1; }
}
struct dim3 { unsigned x, y, z; };
thread_local dim3 threadIdx;
pthread_barrier_t syncPoint;
float lanes[32];

float asc_shfl(float x, unsigned source) {
    lanes[threadIdx.x] = x;
    pthread_barrier_wait(&syncPoint);
    float result = lanes[source];
    pthread_barrier_wait(&syncPoint);
    return result;
}

float asc_shfl_down(float x, unsigned delta) {
    unsigned source = threadIdx.x + delta;
    return asc_shfl(x, source < 32 ? source : threadIdx.x);
}

template<auto F, class... Args>
void asc_vf_call(dim3 size, Args... args) {
    std::thread workers[32];
    pthread_barrier_init(&syncPoint, nullptr, size.x);
    for (unsigned i = 0; i < size.x; ++i) {
        workers[i] = std::thread([=] { threadIdx.x = i; F(args...); });
    }
    for (auto& t : workers) t.join();
    pthread_barrier_destroy(&syncPoint);
}
"""

DRIVER = r"""
#include <cassert>
#include <cmath>
#include <initializer_list>
#include "src/utils/qr_single_reflector.h"

// H = I - vv^H with v = [1, 1] or [1, i]. H v = -v exactly,
// even when the unscaled projection is larger than FLT_MAX.
template<bool Complex>
void Check(float s, bool right, bool adjoint, float tau) {
    constexpr unsigned width = Complex ? 2 : 1;
    const unsigned stride = right ? 3 : 1;
    float a[] = {-1, Complex ? 0.f : 1.f, 0, 1};
    float t[] = {tau, 0};
    float c[12] = {s};
    const unsigned last = stride * width + (Complex ? 1 : 0);
    c[last] = Complex && right ? -s : s;
    c[2 * width] = 7;  // padding
    int info = -1;
    SingleReflector::ApplyKernel<Complex>(a, t, c, 2, 3, 1, right, adjoint, &info);
    const float expected = tau == 0 ? s : -s;
    assert(info == 0 && c[0] == expected);
    assert(c[last] == (Complex && right ? -expected : expected));
    if (Complex) assert(c[1] == 0 && c[last - 1] == 0);
    assert(c[2 * width] == 7);
}

// For v = [1, i/2, 1/2], tau = 1.2 + 0.4i gives a unitary H.
// Applying H or its adjoint to e1 exposes the sign of Im(tau).
void CheckComplexTau(bool right, bool adjoint) {
    float a[] = {-1, 0, 0, 0.5f, 0.5f, 0};
    float tau[] = {1.2f, 0.4f};
    float c[18] = {1.f};
    SingleReflector::ApplyKernel<true>(a, tau, c, 3, 3, 1, right, adjoint, nullptr);
    const unsigned stride = right ? 6 : 2;
    const float imag = adjoint ? -0.4f : 0.4f;
    const float sign = right ? -1.f : 1.f;
    assert(std::fabs(c[0] + 0.2f) < 1e-6f && c[1] == -imag);
    assert(c[stride] == sign * 0.5f * imag && c[stride + 1] == -sign * 0.6f);
    assert(c[2 * stride] == -0.6f && c[2 * stride + 1] == -0.5f * imag);
}

int main() {
    for (bool right : {false, true})
        for (bool adjoint : {false, true}) CheckComplexTau(right, adjoint);
    for (float s : {1.f, 0x1p126f, 0x1p127f}) {
        for (bool right : {false, true}) {
            for (bool adjoint : {false, true}) {
                for (float tau : {0.f, 1.f}) {
                    Check<false>(s, right, adjoint, tau);
                    Check<true>(s, right, adjoint, tau);
                }
            }
        }
    }
}
"""


def test_single_reflector_finite_result(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for QR host test")
    (tmp_path / "simt_api").mkdir()
    (tmp_path / "simt_api" / "asc_simt.h").touch()
    (tmp_path / "kernel_operator.h").write_text(STUB, encoding="utf-8")
    source = tmp_path / "driver.cpp"
    source.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "qr_range"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-pthread", "-I", str(tmp_path),
         "-I", str(ROOT), str(source), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
