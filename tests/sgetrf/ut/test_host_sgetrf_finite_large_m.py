# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: real_lu_finite_kernel chunks columns to 8192 floats."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
KERNEL_SRC = ROOT / "src" / "sgetrf" / "sgetrf_kernel.cpp"

PREAMBLE = r"""#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#define __aicore__
#define __global__
#define __gm__
#define KERNEL_TYPE_AIV_ONLY 0
#define KERNEL_TASK_TYPE_DEFAULT(x)
using GM_ADDR = uint8_t*;
inline int g_block_idx = 0;
inline int g_block_num = 1;
inline int g_max_count = 0;
inline int GetBlockIdx() { return g_block_idx; }
inline int GetBlockNum() { return g_block_num; }
enum class TPosition { VECCALC };
enum class HardEvent { S_V, V_S };
enum class CMPMODE { GT };
enum class SELMODE { VSEL_TENSOR_TENSOR_MODE };
template <HardEvent> inline void Fence() {}
template <int> inline void PipeBarrier() {}
constexpr int PIPE_V = 0;
template <typename T>
struct LocalTensor {
    T* data = nullptr;
    size_t cap = 0;
    void SetValue(int i, T v) { assert(i >= 0 && size_t(i) < cap); data[i] = v; }
    T GetValue(int i) const { assert(i >= 0 && size_t(i) < cap); return data[i]; }
};
template <typename T>
struct GlobalTensor {
    T* ptr = nullptr;
    void SetGlobalBuffer(T* p) { ptr = p; }
    T GetValue(int64_t i) const { return ptr[i]; }
    GlobalTensor operator[](int64_t off) const { return {ptr + off}; }
};
template <TPosition>
struct TBuf {
    std::vector<uint8_t> mem;
    void Init(size_t bytes) { mem.assign(bytes, 0U); }
    template <typename T>
    LocalTensor<T> Get() {
        return {reinterpret_cast<T*>(mem.data()), mem.size() / sizeof(T)};
    }
};
struct TPipe {
    template <TPosition P>
    void InitBuffer(TBuf<P>& b, size_t bytes) { b.Init(bytes); }
};
template <typename T>
inline void Load(LocalTensor<T> dst, GlobalTensor<T> src, int count) {
    assert(count > 0 && count <= 8192 && size_t(count) <= dst.cap);
    if (count > g_max_count) { g_max_count = count; }
    std::memcpy(dst.data, src.ptr, size_t(count) * sizeof(T));
}
inline void Sub(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b,
                int count) {
    assert(count > 0 && count <= 8192 && size_t(count) <= d.cap);
    for (int i = 0; i < count; ++i) { d.data[i] = a.data[i] - b.data[i]; }
}
inline void Duplicate(LocalTensor<float> d, float v, int count) {
    assert(count > 0 && count <= 8192 && size_t(count) <= d.cap);
    for (int i = 0; i < count; ++i) { d.data[i] = v; }
}
inline void CompareScalar(LocalTensor<uint8_t> m, LocalTensor<float> s, float t,
                          CMPMODE, int count) {
    assert(count > 0 && count <= 8192);
    std::memset(m.data, 0, m.cap);
    for (int i = 0; i < count; ++i) {
        if (s.data[i] > t) { m.data[i / 8] |= static_cast<uint8_t>(1U << (i % 8)); }
    }
}
inline void Select(LocalTensor<float> d, LocalTensor<uint8_t> m, LocalTensor<float> a,
                   LocalTensor<float> b, SELMODE, int count) {
    assert(count > 0 && count <= 8192);
    for (int i = 0; i < count; ++i) {
        bool pick = (m.data[i / 8] & (1U << (i % 8))) != 0U;
        d.data[i] = pick ? a.data[i] : b.data[i];
    }
}
inline void ReduceSum(LocalTensor<float> sum, LocalTensor<float> src,
                      LocalTensor<float>, int count) {
    assert(count > 0 && count <= 8192 && size_t(count) <= src.cap);
    float acc = 0.0f;
    for (int i = 0; i < count; ++i) { acc += src.data[i]; }
    sum.data[0] = acc;
}
inline void StoreInt(GlobalTensor<int> dst, LocalTensor<int>, int val) {
    dst.ptr[0] = val;
}
"""

DRIVER = r"""
static int RunKernel(std::vector<float>& mat, int m, int n, int lda) {
    int flag = -1;
    g_max_count = 0;
    real_lu_finite_kernel(reinterpret_cast<GM_ADDR>(mat.data()),
                          reinterpret_cast<GM_ADDR>(&flag), m, n, lda, 1, false);
    assert(g_max_count <= 8192);
    return flag;
}

int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    {
        std::vector<float> mat(size_t(10000) * 4, 1.0f);
        assert(RunKernel(mat, 10000, 4, 10000) == 0);
        mat[size_t(3) * 10000 + 9999] = nan;
        assert(RunKernel(mat, 10000, 4, 10000) == 1);
    }
    {
        std::vector<float> mat(size_t(16392) * 2, 0.5f);
        assert(RunKernel(mat, 16392, 2, 16392) == 0);
        mat[size_t(1) * 16392 + 16391] = inf;
        assert(RunKernel(mat, 16392, 2, 16392) == 1);
    }
    {
        std::vector<float> mat(size_t(32) * 4, 2.0f);
        for (int c = 0; c < 4; ++c) { mat[size_t(c) * 32 + 20] = nan; }
        assert(RunKernel(mat, 16, 4, 32) == 0);
    }
    return 0;
}
"""


def _extract_finite_kernel_source() -> str:
    """Slice PrepareFiniteMask through real_lu_finite_kernel from sgetrf_kernel.cpp."""
    lines = KERNEL_SRC.read_text(encoding="utf-8").splitlines()
    out = []
    capturing = False
    for line in lines:
        if line.strip() == "namespace {" and not capturing:
            capturing = True
        if capturing:
            if line.startswith('extern "C" void real_lu_finite_do('):
                break
            out.append(line)
    return "\n".join(out) + "\n"


def test_finite_kernel_chunks_large_m_columns(tmp_path):
    """Verify real_lu_finite_kernel never exceeds 8192 UB floats when m > 8192."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for sgetrf finite kernel large-m test")
    src = tmp_path / "finite_large_m.cpp"
    exe = tmp_path / "finite_large_m"
    src.write_text(
        PREAMBLE + _extract_finite_kernel_source() + DRIVER, encoding="utf-8"
    )
    cmd = [compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
