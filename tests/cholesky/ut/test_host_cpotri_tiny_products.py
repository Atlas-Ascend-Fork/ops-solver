# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
import subprocess
from pathlib import Path

import pytest
from common.cpp_source import compile_driver, extract_block

ROOT = Path(__file__).resolve().parents[3]
ARCH = ROOT / "src/cpotrf/arch35"

STUBS = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>
using std::isfinite;
#define __simt_callee__
#define __simt_vf__
#define __aicore__
#define __launch_bounds__(x)
#define __gm__
#define __ubuf__
struct aclsolverFloatComplex { float real, imag; };
using Complex = aclsolverFloatComplex;
constexpr int THREADS = 1, WARP_SIZE = 1;
constexpr float COLUMN_ENERGY_BOUND = 2.0f;
struct Index { int x; };
Index threadIdx{0}, blockIdx{0}, gridDim{1};
void asc_syncthreads() {}
float asc_shfl(float v, int) { return v; }
float asc_shfl_down(float v, int) { return v; }
struct float2 { float x, y; };
float2 make_float2(float x, float y) { return {x, y}; }
float2 asc_ldca(float2* p) {
    auto z = reinterpret_cast<Complex*>(p);
    return {z->real, z->imag};
}
float2 asc_ldcg(float2* p) { return asc_ldca(p); }
void asc_stcg(float2* p, float2 z) { *reinterpret_cast<Complex*>(p) = {z.x, z.y}; }
"""

DRIVER = r"""
void CheckInverse(bool upper, bool imaginary, int exponent) {
    constexpr int n = 66, lda = n + 3;
    const float d = std::ldexp(1.0f, exponent);
    const float inverseSquare = std::ldexp(1.0f, -2 * exponent);
    std::vector<Complex> factor(n*lda), rhs(n*n), saved(n*n), low(n*n);
    std::vector<int> flags(n);
    Complex shared[2]{};
    int info = 0;
    for (int i = 0; i < n; ++i) {
        WriteLower(factor.data(), lda, i, i, upper, {d, 0});
        rhs[i*n+i] = {1, 0};
        if (i < 2) continue;
        WriteLower(factor.data(), lda, i, 0, upper, {-d/16, 0});
        Complex second = imaginary ? Complex{0, -d/16} : Complex{-d/16, 0};
        WriteLower(factor.data(), lda, i, 1, upper, second);
    }
    AssessSolveVF(factor.data(), nullptr, rhs.data(), nullptr, n, n, lda, n,
                  upper, 1, saved.data(), flags.data(), nullptr, shared);
    assert(flags[0] == 0 && flags[1] == 0);
    AssessSolveVF(factor.data(), nullptr, rhs.data(), nullptr, n, n, lda, n,
                  upper, 1, saved.data(), flags.data(), &info, shared);
    assert(flags[0] && flags[1] && !flags[2]);
    // Emulate lost tiny products in the fast result. Recovery must use the saved identity.
    for (auto& z : rhs) z = {};
    AccurateSolveVF(factor.data(), nullptr, rhs.data(), nullptr, n, n, lda, n,
                    upper, 1, saved.data(), low.data(), flags.data(), &info, shared);
    assert(rhs[0].real == 1.25f * inverseSquare);
    assert(rhs[1].real == (imaginary ? 0 : inverseSquare / 4));
    assert(rhs[1].imag == (imaginary ? -inverseSquare / 4 : 0));
    assert(rhs[n].real == rhs[1].real && rhs[n].imag == -rhs[1].imag);
}
int main() {
    assert(!ColumnNeedsAccurateSolve(0, 0x1p60f, 64, true));
    assert(!ColumnNeedsAccurateSolve(0.25f, 1, 64, true));
    assert(!ColumnNeedsAccurateSolve(0x1p116f, 0x1p59f, 64, true));
    assert(ColumnNeedsAccurateSolve(3, 1, 64, false));
    for (bool upper : {false, true}) {
        // At d = 2^65 the sum of 64 squared entries (d/16)^2 overflows FP32.
        for (int exponent : {60, 65}) {
            CheckInverse(upper, false, exponent);
            CheckInverse(upper, true, exponent);
        }
    }
}
"""


def _source():
    update = (ROOT / "src/utils/cholesky/cholesky_update.h").read_text(encoding="utf-8")
    device = (ARCH / "cholesky_device.h").read_text(encoding="utf-8")
    kernels = (ARCH / "cholesky_kernels.cpp").read_text(encoding="utf-8")
    pair_start = update.index("struct FloatPair")
    pair_end = update.index("__simt_callee__ inline aclsolverFloatComplex SubProduct(", pair_start)
    arithmetic = update[pair_start:pair_end]
    read_start = device.index("__simt_callee__ inline aclsolverFloatComplex ReadLower")
    read_end = device.index("__simt_callee__ inline void AddDiagonalProduct", read_start)
    access = device[read_start:read_end]
    begin = kernels.index("__simt_callee__ inline bool ColumnNeedsAccurateSolve")
    end = kernels.index("template <bool PER_RHS = false>", begin)
    solve = extract_block(kernels[end:], "template <bool PER_RHS = false>")
    return "\n".join((STUBS, arithmetic, access, kernels[begin:end], solve, DRIVER))


@pytest.mark.parametrize("optimization", ["-O0", "-O2"])
def test_cpotri_tiny_inverse_products(tmp_path, optimization):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    source = tmp_path / "cpotri.cpp"
    binary = tmp_path / "cpotri"
    source.write_text(_source(), encoding="utf-8")
    build = compile_driver(compiler, source, binary, optimization)
    assert build.returncode == 0, build.stderr
    subprocess.run([str(binary)], check=True, timeout=30)
