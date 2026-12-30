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
KERNEL = ROOT / "src/sgetri/real_lu_blocked_inverse_kernel.cpp"

STUBS = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>
#define __aicore__
#define __gm__
using GM_ADDR = unsigned char*;
int GetBlockIdx() { return 0; }
int GetBlockNum() { return 1; }
enum class HardEvent { V_S, S_V, S_MTE3, MTE3_S, V_MTE2, MTE2_S };
constexpr int PIPE_V = 0;
template<HardEvent> void Fence() {}
template<int> void PipeBarrier() {}
template<class T> struct LocalTensor {
    T *data;
    void SetGlobalBuffer(T* address) { data = address; }
    LocalTensor operator[](int i) const { return {data+i}; }
    T GetValue(int i) const { return data[i]; }
    void SetValue(int i, T x) { data[i] = x; }
};
template<class T> using GlobalTensor = LocalTensor<T>;
using Tile = LocalTensor<float>;
int Align(int);
struct DataCopyExtParams { unsigned rows, bytes, srcGap, dstGap, reserved; };
template<class T> struct DataCopyPadExtParams { bool pad; int left, right; T value; };
void DataCopyPad(Tile dst, Tile src, DataCopyExtParams p) {
    const int count = p.bytes / sizeof(float);
    for (unsigned i=0; i<p.rows; ++i) {
        std::copy_n(src.data, count, dst.data);
        src.data += Align(count) + 8*p.srcGap;
        dst.data += count + p.dstGap/sizeof(float);
    }
}
void DataCopyPad(Tile dst, Tile src, DataCopyExtParams p, DataCopyPadExtParams<float> pad) {
    assert(p.rows==1 && !p.srcGap && !p.dstGap);
    std::copy_n(src.data, p.bytes / sizeof(float), dst.data);
    std::fill_n(dst.data+p.bytes/sizeof(float), pad.right, 0.f);
}
enum class TPosition { VECCALC };
template<TPosition> struct TBuf {
    std::vector<float> storage;
    template<class T> LocalTensor<T> Get() { return {storage.data()}; }
};
struct TPipe {
    void InitBuffer(TBuf<TPosition::VECCALC>& b, size_t size) { b.storage.resize(size/sizeof(float)); }
};
void StoreInt(LocalTensor<int> dst, LocalTensor<int>, int value) { dst.SetValue(0, value); }
void Duplicate(Tile dst, float value, int n) { std::fill_n(dst.data, n, value); }
float Flush(float x) { return std::abs(x) < 0x1p-126f ? 0.f : x; }
constexpr int IEEE_DIVIDE = 1, NORMAL_DIVIDE = 2;
int normalDivisions = 0;
template<class T, int mode> void Div(Tile dst, Tile a, Tile b, int n) {
    if (mode == NORMAL_DIVIDE) ++normalDivisions;
    for (int i=0; i<n; ++i) {
        float q = a.data[i] / b.data[i];
        dst.data[i] = mode == NORMAL_DIVIDE ? Flush(q) : q;
    }
}
void Div(Tile dst, Tile a, Tile b, int n) { Div<float, IEEE_DIVIDE>(dst, a, b, n); }
void Muls(Tile dst, Tile a, float x, int n) {
    for (int i=0; i<n; ++i) dst.data[i] = Flush(a.data[i] * Flush(x));
}
void Axpy(Tile dst, Tile a, float x, int n) {
    for (int i=0; i<n; ++i) dst.data[i] = Flush(std::fma(a.data[i], x, dst.data[i]));
}
"""

DRIVER = r"""
void CheckUnpack(int n, int ldc, int flag, const std::vector<float>& lu,
                 const std::vector<float>& result, float scale, float third) {
    constexpr int span=4096, stride=5*span+8;
    std::vector<float> workspace(2*stride), out(2*ldc*n, -99.f);
    int info[2] = {1,0};
    float* w = workspace.data()+stride;
    std::copy(lu.begin(), lu.end(), w);
    reinterpret_cast<int*>(w)[5*span] = flag;
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j) w[span+j*64+i] = result[i*64+j];
    InverseUnpackOperation op;
    assert(op.Init(reinterpret_cast<GM_ADDR>(workspace.data()), reinterpret_cast<GM_ADDR>(out.data()),
                   reinterpret_cast<GM_ADDR>(info), n, ldc, 64, stride, 2, false));
    assert(op.bulk == (ldc == n+1));
    RunInverseColumnJobs(op);
    assert(out[0] == -99);
    for (int j=0; j<n; ++j) {
        const auto* column = out.data()+(n+j)*ldc;
        assert(column[n] == -99);
        for (int i=0; i<n; ++i) {
            double expected = i == j ? 1.0 : 0.0;
            if (i < 2 && j < 2) expected = i == 0 ? 4.0/3 : (j == 0 ? 1 : 2);
            assert(std::abs(double(column[i])*(i == 2 ? third : scale) - expected) < 2e-6);
        }
    }
}

void Check(int n, int exponent, bool single, bool singular, int thirdExponent) {
    constexpr int span = 4096;
    const float scale = std::ldexp(1.f, exponent);
    std::vector<float> lu(span), inv(128), rhs(span), w(5*span), result(2*span);
    for (int i=0; i<64; ++i) lu[65*i] = i < n ? scale : 1;
    lu[0] = 1.5f*scale;
    lu[1] = -0.5f;
    lu[64] = -scale;
    lu[65] = 0.5f*scale;
    if (singular) lu[65] = 0;
    const float third = std::ldexp(1.f, thirdExponent);
    lu[130] = third;
    const auto original = lu;
    int flag = 0;
    InverseDiagonalRange range{n, single};
    int info = ReadDiagonalReciprocals({lu.data()}, {inv.data()}, {&flag}, {}, 0, 0, range);
    assert(info == (singular ? 2 : 0));
    if (singular || !single) {
        assert(!range.scaleUpper && flag == info);
        return;
    }
    assert(range.scaleUpper == (exponent == 126));
    ReciprocateInverseDiagonal({inv.data()}, range);
    StoreDiagonalInverses({w.data()}, {rhs.data()}, {lu.data()}, {inv.data()}, 64, span, 0, n, range.scaleUpper);
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j)
            for (int k=0; k<n; ++k)
                result[i*64+j] += Flush(w[4*span+i*64+k]*w[3*span+k*64+j]);
    for (int ldc : {n+1, n+16384}) CheckUnpack(n, ldc, flag, original, result, scale, third);
}

void CheckMixedPivots(float pivot) {
    std::vector<float> lu(4096), inv(128);
    for (int i=0; i<64; ++i) lu[65*i] = 1.f;
    lu[0] = -0x1p127f;
    lu[65] = pivot;
    int flag = 0;
    InverseDiagonalRange range{33, true};
    assert(ReadDiagonalReciprocals({lu.data()}, {inv.data()}, {&flag}, {}, 0, 0, range) == 0);
    ReciprocateInverseDiagonal({inv.data()}, range);
    assert(flag == SCALED_UPPER_FLAG && Flush(inv[0]) == -0x1p-123f);
    assert(inv[1] == 1.f / pivot && std::isfinite(inv[1]));
}

int main() {
    for (float pivot : {0x1p119f, 0x1p100f, 0x1p-125f}) CheckMixedPivots(pivot);
    for (int n : {33, 64}) {
        for (int e : {0, 125, 126}) Check(n, e, true, false, e);
        Check(n, 126, true, true, 126);
        for (int e : {119, 100, 0, -125}) Check(n, 126, true, false, e);
    }
    Check(64, 126, false, false, 126);
#if __NPU_ARCH__ == 3510
    assert(normalDivisions == 2);
#endif
}
"""


def _source():
    text = KERNEL.read_text(encoding="utf-8")
    utils = (ROOT / "src/utils/kernel/real_lu.hpp").read_text(encoding="utf-8")
    unpack_start = text.index("__aicore__ inline void RestoreInverseScale(")
    unpack_end = text.index("__global__ __aicore__ void real_lu_unpack_inverse_kernel", unpack_start)
    begin = text.index("constexpr float UPPER_SCALE")
    end = text.index("__global__ __aicore__ void real_lu_diagonal_inverse_kernel", begin)
    return "\n".join(
        (
            STUBS,
            extract_block(utils, "__aicore__ inline int Align("),
            extract_block(utils, "__aicore__ inline void Divide("),
            extract_block(utils, "__aicore__ inline void Load("),
            extract_block(utils, "__aicore__ inline void Store("),
            extract_block(text, "__aicore__ inline void InitializeIdentity("),
            extract_block(text, "__aicore__ inline void SolveDiagonalGeneric("),
            extract_block(text, "__aicore__ inline void SolveDiagonal("),
            text[begin:end],
            extract_block(text, "template <typename Operation>\n__aicore__ inline void RunInverseColumnJobs("),
            text[unpack_start:unpack_end],
            DRIVER,
        )
    )


@pytest.mark.parametrize("optimization", ["-O0", "-O2"])
@pytest.mark.parametrize("arch", [220, 3510])
def test_single_tile_upper_inverse_scale(tmp_path, optimization, arch):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    driver = tmp_path / "sgetri.cpp"
    binary = tmp_path / "sgetri"
    driver.write_text(f"#define __NPU_ARCH__ {arch}\n" + _source(), encoding="utf-8")
    build = compile_driver(compiler, driver, binary, optimization)
    assert build.returncode == 0, build.stderr
    subprocess.run([str(binary)], check=True, timeout=30)
