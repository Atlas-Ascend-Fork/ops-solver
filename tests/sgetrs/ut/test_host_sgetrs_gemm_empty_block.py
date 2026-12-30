# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile Sgetrs GEMM on Host and check idle and active core work."""

import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

KERNEL_OPERATOR_STUB = r"""
#include <algorithm>
#define __aicore__

namespace AscendC {
using std::min;
enum class QuePosition { A1, A2, B1, B2 };
enum class TPosition { CO1 };
struct TPipe { void InitBuffer(...) {} };

template <typename T>
struct LocalTensor {
    LocalTensor operator[](int) const { return {}; }
};
template <typename T> using GlobalTensor = LocalTensor<T>;
template <QuePosition, int>
struct TQue {
    template <typename T> LocalTensor<T> AllocTensor() { return {}; }
    template <typename T> LocalTensor<T> DeQue() { return {}; }
    void EnQue(...) {}
    void FreeTensor(...) {}
};
template <TPosition>
struct TBuf {
    template <typename T> LocalTensor<T> Get() { return {}; }
};

struct Nd2NzParams { int fields[8]; };
struct LoadData3DParamsV2Pro {
    int channelSize;
    uint64_t extConfig;
    bool enTranspose, fMatrixCtrl;
};
struct MmadParams { int m, n, k, unitFlag; bool cmatrixInitVal; };
struct FixpipeParamsV220 {
    int nSize, mSize, srcStride, dstStride, unitFlag, ndNum, srcNdStride, dstNdStride;
};
constexpr int PIPE_M = 0;
template <int> void PipeBarrier() {}
void Load3DSetFMatrixCal(...) {}
void Load3DSetFMatrixBCal(...) {}
void DataCopy(...) {}
template <typename T> void LoadData(...) {}
void Fixpipe(...) {}
int mmadCalls = 0;
void Mmad(...) { ++mmadCalls; }
}  // namespace AscendC
"""

DRIVER = r"""
#include "src/sgetrs/kernel/gemm.hpp"

int main() {
    TPipe pipe;
    MatmulCustom<float> opmm;
    opmm.Init(&pipe);
    opmm.SetMatrix({}, {}, {}, 16, 16);
    opmm.Process(0, 0, 0, 16, 0, 16, 0);
    opmm.Process(0, 0, 0, 0, 16, 16, 0);
    opmm.Process(0, 0, 0, 16, 16, 0, 0);
    opmm.Process(0, 0, 0, -1, 16, 16, 0);
    opmm.Process(0, 0, 0, 16, -1, 16, 0);
    opmm.Process(0, 0, 0, 16, 16, -1, 0);
    if (mmadCalls != 0) return 1;
    opmm.Process(0, 0, 0, 16, 16, 16, 0);
    return mmadCalls == 1 ? 0 : 2;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_sgetrs_gemm_empty_block(optimization, tmp_path, compile_and_run):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    matmul = tmp_path / "lib/matrix/matmul/matmul.h"
    matmul.parent.mkdir(parents=True)
    matmul.write_text("namespace matmul {}\n", encoding="utf-8")
    (tmp_path / "kernel_operator.h").write_text(KERNEL_OPERATOR_STUB, encoding="utf-8")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER, encoding="utf-8")
    compile_and_run(
        tmp_path / "sgetrs_gemm_test", compiler, "-std=c++17", optimization,
        f"-I{tmp_path}", f"-I{ROOT}", str(driver),
    )
