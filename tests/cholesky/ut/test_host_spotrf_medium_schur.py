# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host emulation of the arch35 Spotrf trailing block for small normal inputs."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src/cholesky/arch35/cholesky_vector.cpp"

STUB = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#define __simd_vf__
#define __aicore__
#define __ubuf__
#define __gm__
#define __global__
#define __vector__
using GM_ADDR = void*;
constexpr int EVENT_ID0 = 0, EVENT_ID1 = 1, PIPE_V = 0;
int GetBlockIdx() { return 0; }
int GetBlockNum() { return 1; }
namespace AscendC {
template<class T> struct LocalTensor {
    T* p;
    LocalTensor operator[](int i) const { return {p+i}; }
    T* GetPhyAddr() const { return p; }
    T GetValue(int i) const { return p[i]; }
    void SetValue(int i, T v) const { p[i]=v; }
    void SetGlobalBuffer(T* base) { p=base; }
    template<class U> LocalTensor<U> ReinterpretCast() const { return {reinterpret_cast<U*>(p)}; }
};
template<class T> using GlobalTensor = LocalTensor<T>;
using Buffer = LocalTensor<float>;
enum class TPosition { VECCALC };
template<TPosition> struct TBuf {
    std::vector<float> storage;
    template<class T> LocalTensor<T> Get() { return {storage.data()}; }
};
struct TPipe {
    void InitBuffer(TBuf<TPosition::VECCALC>& b, size_t bytes) { b.storage.resize(bytes/sizeof(float)); }
};
enum class HardEvent { MTE2_V, V_S, S_V, V_MTE3, S_MTE3, MTE3_MTE2 };
template<HardEvent> void SetFlag(int) {}
template<HardEvent> void WaitFlag(int) {}
template<int> void PipeBarrier() {}
struct DataCopyParams { uint16_t count, blocks, srcGap, dstGap; };
void DataCopy(LocalTensor<uint32_t> dst, LocalTensor<uint32_t> src, DataCopyParams p) {
    for (int c=0; c<p.count; ++c) {
        std::memcpy(dst.p, src.p, p.blocks*32);
        dst.p += (p.blocks+p.dstGap)*8;
        src.p += (p.blocks+p.srcGap)*8;
    }
}
struct DataCopyExtParams { uint16_t count; uint32_t size, srcGap, dstGap, reserved; };
template<class T> struct DataCopyPadExtParams { bool pad; int left, right, value; };
void DataCopyPad(Buffer dst, Buffer src, DataCopyExtParams p, DataCopyPadExtParams<float>) {
    for (int c = 0; c < p.count; ++c) {
        std::copy_n(src.p, p.size / 4, dst.p);
        src.p += (p.size + p.srcGap) / 4;
        dst.p += ((p.size + 31) / 32 + p.dstGap) * 8;
    }
}
template<class T> void DataCopyPad(LocalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams p) {
    for (int c=0; c<p.count; ++c) {
        std::memcpy(dst.p, src.p, p.size);
        src.p += ((p.size+31)/32+p.srcGap)*8;
        dst.p += (p.size+p.dstGap)/4;
    }
}
enum class CMPMODE { GE };
namespace MicroAPI {
enum class LoadDist { DIST_BRC_B32 };
enum class MemType { VEC_STORE, VEC_LOAD };
enum class ReduceType { MAX };
template<MemType, MemType> void LocalMemBar() {}
template<class T> struct RegTensor { T v[64] = {}; };
using F = RegTensor<float>;
struct MaskReg { int begin, end; };
template<class T> MaskReg UpdateMask(uint32_t& n) { return {0, int(n)}; }
void Not(MaskReg& dst, MaskReg prefix, MaskReg full) { dst = {prefix.end, full.end}; }
template<class T, CMPMODE> void Compares(MaskReg& out, RegTensor<T>, T k, MaskReg m) {
    out = {k, m.end};
}
void Arange(RegTensor<int32_t>& d, int32_t k) {
    for (int i=0; i<64; ++i) d.v[i] = k+i;
}
float Ftz(float x) { return std::fpclassify(x) == FP_SUBNORMAL ? 0.f : x; }
uint32_t Ftz(uint32_t x) { return x; }
template<class T> void Muls(RegTensor<T>& d, RegTensor<T> a, T b, MaskReg m) {
    for (int i=m.begin; i<m.end; ++i) d.v[i] = Ftz(a.v[i]*b);
}
void Abs(F& d, F a, MaskReg m) {
    for (int i=m.begin; i<m.end; ++i) d.v[i] = std::abs(a.v[i]);
}
void Gather(F& d, float *p, RegTensor<uint32_t> idx, MaskReg m) {
    for (int i=m.begin; i<m.end; ++i) d.v[i] = p[idx.v[i]];
}
template<ReduceType> void Reduce(F& d, F a, MaskReg m) {
    d.v[0] = *std::max_element(a.v+m.begin, a.v+m.end);
}
void Duplicate(F& d, float x) { std::fill_n(d.v, 64, x); }
void LoadAlign(F& d, float *p) { std::copy_n(p, 64, d.v); }
template<class T, LoadDist> void LoadAlign(F& d, T *p) { Duplicate(d, *p); }
void StoreAlign(float *p, F a, MaskReg m) {
    std::copy(a.v+m.begin, a.v+m.end, p+m.begin);
}
void Mul(F& d, F a, F b, MaskReg m) {
    for (int i=m.begin; i<m.end; ++i) d.v[i] = Ftz(a.v[i]*b.v[i]);
}
void Add(F& d, F a, F b, MaskReg m) {
    for (int i=m.begin; i<m.end; ++i) d.v[i] = Ftz(a.v[i]+b.v[i]);
}
void Sub(F& d, F a, F b, MaskReg m) {
    for (int i=m.begin; i<m.end; ++i) d.v[i] = Ftz(a.v[i]-b.v[i]);
}
}
}
"""

FACTOR = r"""
// These cases have diagonal Schur complements. Only the panel square
// root and failure reporting stand in for the device panel arithmetic.
template<bool> void PanelFactor(float* tile, int* status, int width) {
    *status=0;
    for (int c=0; c<width; ++c) {
        auto& pivot = tile[c*(VECTOR_PITCH+1)];
        if (pivot <= 0) {
            *status=c+1;
            return;
        }
        pivot=std::sqrt(pivot);
    }
}
template<bool> void PanelFactorBlock4(float* tile, int* status, int width) {
    PanelFactor<true>(tile, status, width);
}
template<bool, bool, int, int> void PanelRhsSolveColumns(float*, float*, int, int) {
    assert(false);
}
"""

DRIVER = r"""
void Check(int width, int upper, int exponent, bool fail) {
    const int n=PANEL+width, lda=n+3;
    const float s=std::ldexp(1.f, exponent);
    const float v=s/std::sqrt(2*s);
    std::vector<float> a(lda*n, 7.f);
    for (int c=0; c<PANEL; ++c) {
        for (int r=PANEL; r<n; ++r)
            a[upper ? r*lda+c : c*lda+r] = (c==0 && r==n-1) ? v : 0.f;
    }
    for (int c=PANEL; c<n; ++c)
        for (int r=c; r<n; ++r)
            a[upper ? r*lda+c : c*lda+r] = r==c ? (c==n-1 ? (fail ? -s : 2*s) : s) : 0.f;
    const auto before=a;
    constexpr int span=PANEL*PANEL;
    std::vector<float> gram(2*span, 0.f);
    // A poisoned cube result must never be subtracted in the scaled branch.
    gram[span+(width-1)*(PANEL+1)] = exponent < -97 ? 7.f : 0.5f*s;
    int info[] = {19,0};
    uint64_t matrices[] = {0,0,reinterpret_cast<uint64_t>(a.data())};
    MediumFactorVectorKernel(nullptr, matrices, 1, n, lda, upper, 2, info, 1, gram.data(), PANEL);
    assert(info[0]==19 && info[1]==(fail ? n : 0));
    for (int c=0; c<n; ++c) {
        for (int r=0; r<lda; ++r) {
            const int i=c*lda+r;
            if (r==c && c>=PANEL && !(fail && c==n-1)) {
                assert(std::abs(a[i]/std::sqrt(s)-std::sqrt(c==n-1 ? 1.5 : 1.0)) < 3.e-6);
            } else {
                assert(a[i]==before[i]);
            }
        }
    }
}

void CheckCoupledRows(int upper, bool positive) {
    constexpr int lda = PANEL + 5;
    const float s = 0x1p-126f;
    const float h = 0x1p-64f;
    std::vector<float> a(lda*(PANEL+2), 7.f);
    for (int c=0; c<PANEL; ++c) {
        for (int r=PANEL; r<PANEL+2; ++r) {
            float entry = c == 0 ? h : 0.f;
            if (c == PANEL-1 && r == PANEL+1) entry = -h;
            a[upper ? r*lda+c : c*lda+r] = entry;
        }
    }
    std::vector<float> orig(128*DENSE_PITCH, 7.f);
    std::vector<float> trans = orig;
    FactorBuffers buf{{orig.data()}, {trans.data()}, {}, {}, {}};
    float *tile = upper ? trans.data() : orig.data();
    tile[0] = 2*s;
    tile[1] = s;
    tile[DENSE_PITCH+1] = positive ? 2*s : 0.f;
    UpdateTinyTrailingBlock({a.data()}, {PANEL+2,lda,upper,1,2,2,2,0,PANEL}, buf, tile);
    // h^2 = s/4. Check both ends of L21 and an indefinite trailing block.
    const float unit = 0x1p-78f;
    assert(tile[0] == 1.75f*unit && tile[1] == 0.75f*unit);
    assert(tile[DENSE_PITCH+1] == (positive ? 1.5f : -0.5f)*unit);
    assert(tile[DENSE_PITCH] == 7.f);
}

int main() {
    for (int upper : {0, 1})
        for (bool positive : {false, true}) CheckCoupledRows(upper, positive);
    for (int width : {1, 2, 17, 63, 64})
        for (int upper : {0, 1})
            for (int e : {-126, -124, -97, 0})
                for (bool fail : {false, true}) Check(width, upper, e, fail);
}
"""


def _source():
    text = SOURCE.read_text(encoding="utf-8")
    constants = SOURCE.with_name("cholesky_internal.h").read_text(encoding="utf-8")
    transpose = SOURCE.with_name("transpose_transdata_5hd_021axis.h").read_text(encoding="utf-8")
    panel = re.search(r"constexpr int PANEL = [^;]+;", constants).group()
    layout_start = text.index("constexpr int DENSE_PITCH")
    layout_end = text.index("template <bool Reverse, bool TransposedTri", layout_start)
    layout = text[layout_start:layout_end]
    declaration = transpose.index("__aicore__ inline void TransposeHardware(")
    body = transpose.index("{", declaration)
    signature = transpose[declaration:body]
    implementation = r"""
    {
        if (!destinationPitch) destinationPitch=sourcePitch;
        for (int r=0; r<rows; ++r)
            for (int c=0; c<cols; ++c)
                destination.p[c*destinationPitch+r] = source.p[r*sourcePitch+c];
    }
    """
    begin = text.index("template <bool SubtractSource, int SourcePitch>")
    end = text.index("void MediumFactorStage(", begin)
    return "\n".join((STUB, panel, layout, signature, implementation, FACTOR, text[begin:end], DRIVER))


def test_spotrf_scaled_trailing_block(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for Spotrf host regression")
    source = tmp_path / "schur.cpp"
    source.write_text(_source(), encoding="utf-8")
    binary = tmp_path / "schur"
    subprocess.run([compiler, "-std=c++17", "-O2", str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
