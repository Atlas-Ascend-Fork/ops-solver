# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile complete real Cheevj Host blocks; no ACL or device API stubs."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src/cheevj/cheevj_host.cpp"
HEADERS = """#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
using Complex = std::complex<float>;
using DoubleComplex = std::complex<double>;
"""


def complete_function(text, prefix):
    start = text.index(prefix)
    opening = text.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


def actual_host_blocks(text):
    thread_count = re.search(
        r"constexpr (?:int|int32_t) HOST_OMP_THREAD_NUM = (\d+);", text
    )
    assert thread_count is not None
    eigenpair_start = text.index("struct CompactEigenpair\n")
    eigenpair_end = text.index("\nvoid SolveInputTwoByTwoBlockDiagonal(")
    sections = [
        thread_count.group(0),
        complete_function(text, "int64_t CompactColumnMajorIndex("),
        complete_function(text, "Complex LoadHermitianValue("),
        complete_function(text, "void ClearInputMatrix("),
        text[eigenpair_start:eigenpair_end],
        complete_function(text, "void SolveInputTwoByTwoBlockDiagonal("),
        complete_function(text, "void SolveCompactTwoByTwoBlockDiagonal("),
    ]
    return "\n\n".join(sections)


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_real_host_vectors_and_existing_novector_paths(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("c++")
    assert compiler is not None, "a real Host C++17 compiler is required"
    cpp = tmp_path / "actual_cheevj_host.cpp"
    cpp.write_text(HEADERS + actual_host_blocks(SOURCE.read_text()) + DRIVER)
    binary = tmp_path / "probe"
    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(cpp), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    result = subprocess.run(
        [str(binary), str(tmp_path / "eigenvalues.bin")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cases=13368" in result.stdout
    assert "nonfiniteVectors=0" in result.stdout
    assert "badEigenvalues=0" in result.stdout
    assert "inputOrPaddingChanged=0" in result.stdout


DRIVER = r"""
struct ResultStats {
    int cases = 0;
    int nonfiniteVectors = 0;
    int badResidual = 0;
    int badNorm = 0;
    int badOrthogonality = 0;
    int badEigenvalues = 0;
    int inputOrPaddingChanged = 0;
    double maxResidual = 0.0;
};

bool Finite(Complex z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

void RecordVectors(const std::array<Complex, 4>& v, float d0, float d1, Complex upper,
                   const float* w, ResultStats* stats) {
    bool finite = std::all_of(v.begin(), v.end(), Finite);
    if (!finite) { ++stats->nonfiniteVectors; return; }
    DoubleComplex a(v[0]), b(v[1]), c(v[2]), d(v[3]), u(upper);
    const double scale = std::max({std::abs(static_cast<double>(d0)),
                                   std::abs(static_cast<double>(d1)), std::abs(u)});
    const double norm0 = std::norm(a) + std::norm(b);
    const double norm1 = std::norm(c) + std::norm(d);
    if (std::abs(norm0 - 1.0) > 2.0e-6 || std::abs(norm1 - 1.0) > 2.0e-6) ++stats->badNorm;
    if (std::abs(std::conj(a) * c + std::conj(b) * d) > 2.0e-6) ++stats->badOrthogonality;
    const double residual = std::max({
        std::abs(static_cast<double>(d0) * a + u * b - static_cast<double>(w[0]) * a),
        std::abs(std::conj(u) * a + static_cast<double>(d1) * b - static_cast<double>(w[0]) * b),
        std::abs(static_cast<double>(d0) * c + u * d - static_cast<double>(w[1]) * c),
        std::abs(std::conj(u) * c + static_cast<double>(d1) * d - static_cast<double>(w[1]) * d)});
    // The absolute component covers float subnormal output quantization.
    if (residual > scale * 2.0e-6 + std::numeric_limits<float>::denorm_min() * 2.0) ++stats->badResidual;
    if (scale > 0.0) stats->maxResidual = std::max(stats->maxResidual, residual / scale);
}

void RecordEigenvalues(float d0, float d1, Complex u, const float* w, ResultStats* stats) {
    // Long-double analytic Hermitian roots, independent of the production hypotenuse expression.
    const long double center = (static_cast<long double>(d0) + d1) / 2;
    const long double half = (static_cast<long double>(d0) - d1) / 2;
    const long double radius = std::sqrt(half * half + static_cast<long double>(u.real()) * u.real()
                                       + static_cast<long double>(u.imag()) * u.imag());
    const long double low = center - radius, high = center + radius;
    const long double tolerance = std::max(std::abs(low), std::abs(high)) * 2.0e-6L
                                + std::numeric_limits<float>::denorm_min() * 2.0L;
    if (!std::isfinite(w[0]) || !std::isfinite(w[1]) || w[0] > w[1]
        || std::abs(w[0] - low) > tolerance || std::abs(w[1] - high) > tolerance) ++stats->badEigenvalues;
}

void RecordInputPath(float d0, float d1, Complex u, bool lower, bool vectors,
                     ResultStats* stats, std::ofstream* eigenvalueBytes) {
    constexpr int64_t lda = 4;
    const float poison = std::numeric_limits<float>::quiet_NaN();
    std::vector<Complex> a(8, Complex(37.0f, -29.0f));
    a[0] = Complex(d0, 0); a[5] = Complex(d1, 0);
    a[1] = lower ? std::conj(u) : Complex(poison, poison);
    a[4] = lower ? Complex(poison, poison) : u;
    const std::vector<Complex> before = a;
    float w[2];
    SolveInputTwoByTwoBlockDiagonal(a.data(), lda, 2, lower, vectors, w);
    eigenvalueBytes->write(reinterpret_cast<const char*>(w), sizeof(w));
    RecordEigenvalues(d0, d1, u, w, stats);
    if (!vectors) {
        if (std::memcmp(before.data(), a.data(), sizeof(Complex) * a.size()) != 0) ++stats->inputOrPaddingChanged;
    } else {
        RecordVectors({a[0], a[1], a[4], a[5]}, d0, d1, u, w, stats);
        for (size_t index : {2u, 3u, 6u, 7u})
            if (std::memcmp(&before[index], &a[index], sizeof(Complex)) != 0) ++stats->inputOrPaddingChanged;
    }
    ++stats->cases;
}

void RecordCompactPath(float d0, float d1, Complex u, bool vectors,
                       ResultStats* stats, std::ofstream* eigenvalueBytes) {
    std::vector<Complex> a{Complex(d0, 0), std::conj(u), u, Complex(d1, 0)};
    const auto before = a;
    float w[2];
    SolveCompactTwoByTwoBlockDiagonal(&a, 2, vectors, w);
    eigenvalueBytes->write(reinterpret_cast<const char*>(w), sizeof(w));
    RecordEigenvalues(d0, d1, u, w, stats);
    if (!vectors) {
        if (std::memcmp(before.data(), a.data(), sizeof(Complex) * a.size()) != 0) ++stats->inputOrPaddingChanged;
    } else RecordVectors({a[0], a[1], a[2], a[3]}, d0, d1, u, w, stats);
    ++stats->cases;
}

void RecordCase(float d0, float d1, Complex u, ResultStats* stats, std::ofstream* eigenvalueBytes) {
    for (bool vectors : {false, true}) {
        for (bool lower : {false, true}) RecordInputPath(d0, d1, u, lower, vectors, stats, eigenvalueBytes);
        RecordCompactPath(d0, d1, u, vectors, stats, eigenvalueBytes);
    }
}

// 列主序填充 n 阶 2x2 块对角 Hermitian 矩阵；poison 为真时把未用三角（lower 决定是哪一个）填成 NaN。
void FillBlockMatrix(Complex* a, int64_t lda, int64_t n, bool lower, const float* diagonal,
                     const Complex* upper, bool poison) {
    const Complex nan(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN());
    for (int64_t column = 0; column < n; ++column)
        for (int64_t row = 0; row < n; ++row) a[row + column * lda] = Complex(0.0f, 0.0f);
    for (int64_t index = 0; index < n; ++index) a[index + index * lda] = Complex(diagonal[index], 0);
    for (int64_t first = 0; first + 1 < n; first += 2) {
        const Complex block = upper[first / 2];
        Complex upperEntry = block, lowerEntry = std::conj(block);
        if (poison && lower) upperEntry = nan;
        if (poison && !lower) lowerEntry = nan;
        a[first + (first + 1) * lda] = upperEntry;
        a[first + 1 + first * lda] = lowerEntry;
    }
}

// 多块形状（n>=3）才有区分力的守卫：1x1 块的特征向量只写一行，写向量前必须先清零（未用三角与
// 输入对角线不得留在特征基里）；各块按 (low, high) 依次压入，特征值必须整体升序。既有用例只有
// n=2：两列的四项全部被改写、单个块天然有序。输入布局（lda=6，含 padding）与压缩布局各测一遍。
void RecordBlockShape(const float* diagonal, const Complex* upper, int64_t n, ResultStats* stats) {
    constexpr int64_t lda = 6;
    long double expected[4];
    int64_t count = 0;
    for (int64_t first = 0; first < n; first += 2) {
        if (first + 1 == n) {
            expected[count++] = diagonal[first];
            continue;
        }
        const Complex block = upper[first / 2];
        const long double center = (static_cast<long double>(diagonal[first]) + diagonal[first + 1]) / 2;
        const long double half = (static_cast<long double>(diagonal[first]) - diagonal[first + 1]) / 2;
        const long double radius = std::sqrt(half * half + static_cast<long double>(block.real()) * block.real()
                                             + static_cast<long double>(block.imag()) * block.imag());
        expected[count++] = center - radius;
        expected[count++] = center + radius;
    }
    std::sort(expected, expected + count);
    // mode 0/1：输入布局 upper / lower（lda=6 含 padding，未用三角投毒）；mode 2：压缩布局（两三角齐全）
    for (int mode = 0; mode < 3; ++mode) {
        const bool lower = mode == 1;
        const bool compact = mode == 2;
        std::vector<Complex> before(static_cast<size_t>(4 * lda), Complex(37.0f, -29.0f));
        FillBlockMatrix(before.data(), lda, n, lower, diagonal, upper, true);
        int64_t leading = lda;
        if (compact) {
            before.assign(static_cast<size_t>(n * n), Complex(0.0f, 0.0f));
            FillBlockMatrix(before.data(), n, n, false, diagonal, upper, false);
            leading = n;
        }
        for (int flags = 0; flags < 2; ++flags) {
            const bool vectors = flags == 1;
            std::vector<Complex> out = before;
            float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (compact) SolveCompactTwoByTwoBlockDiagonal(&out, n, vectors, w);
            else SolveInputTwoByTwoBlockDiagonal(out.data(), lda, n, lower, vectors, w);
            for (int64_t column = 0; column < n; ++column) {
                if (std::abs(static_cast<long double>(w[column]) - expected[column]) > 2.0e-6L)
                    ++stats->badEigenvalues;
            }
            for (size_t index = 0; index < out.size(); ++index) {
                const int64_t row = static_cast<int64_t>(index) % leading;
                const int64_t column = static_cast<int64_t>(index) / leading;
                // 不求特征向量时整个缓冲区（含 padding）必须原样；求特征向量时 padding 不得被改写
                if (!vectors || row >= n || column >= n) {
                    if (std::memcmp(&before[index], &out[index], sizeof(Complex)) != 0)
                        ++stats->inputOrPaddingChanged;
                } else if (!Finite(out[index])) {
                    ++stats->nonfiniteVectors;
                }
            }
            for (int64_t column = 0; vectors && column < n; ++column) {
                for (int64_t row = 0; row < n; ++row) {
                    DoubleComplex sum(0.0, 0.0);
                    for (int64_t k = 0; k < n; ++k)
                        sum += std::conj(DoubleComplex(out[static_cast<size_t>(k + column * leading)]))
                               * DoubleComplex(out[static_cast<size_t>(k + row * leading)]);
                    DoubleComplex target(0.0, 0.0);
                    if (row == column) target = DoubleComplex(1.0, 0.0);
                    if (std::abs(sum - target) > 2.0e-6) ++stats->badOrthogonality;
                }
            }
            ++stats->cases;
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ofstream eigenvalueBytes(argv[1], std::ios::binary);
    ResultStats stats;
    for (int exponent = -149; exponent <= 127; ++exponent) {
        float scale = std::ldexp(1.0f, exponent);
        float coupling = std::ldexp(1.0f, exponent - 2);
        for (int direction : {1, -1}) {
            for (Complex phase : {Complex(1, 0), Complex(0, 1), Complex(1, 1), Complex(-1, 0.5f)})
                RecordCase(scale * direction, -scale * direction, phase * coupling, &stats, &eigenvalueBytes);
        }
    }
    for (float scale : {1.0f, 1.0e38f, std::ldexp(1.0f, 127)})
        for (int direction : {1, -1}) RecordCase(scale * direction, -scale * direction,
                                                Complex(1, 1), &stats, &eigenvalueBytes);
    // PR69 zero-diagonal complex-radius controls and the original zero-upper branch.
    for (float scale : {2.0f, 2.0e20f}) RecordCase(0, 0, Complex(scale, scale * 0.5f), &stats, &eigenvalueBytes);
    RecordCase(2, -3, Complex(0, 0), &stats, &eigenvalueBytes);
    RecordCase(-3, 2, Complex(0, 0), &stats, &eigenvalueBytes);
    // 多块形状：n=3（2x2 块 + 1x1 块，1x1 的特征值居中）与 n=4（两个 2x2 块，特征值交错）
    const float diagonal3[4] = {4.0f, 2.0f, 3.0f, 0.0f};
    const Complex upper3[2] = {Complex(1, -0.5f), Complex(0, 0)};
    RecordBlockShape(diagonal3, upper3, 3, &stats);
    const float diagonal4[4] = {4.0f, 2.0f, 3.5f, 1.5f};
    const Complex upper4[2] = {Complex(1, 0), Complex(0.5f, 0)};
    RecordBlockShape(diagonal4, upper4, 4, &stats);
    std::cout << "cases=" << stats.cases << " nonfiniteVectors=" << stats.nonfiniteVectors
              << " badResidual=" << stats.badResidual << " badNorm=" << stats.badNorm
              << " badOrthogonality=" << stats.badOrthogonality << " badEigenvalues=" << stats.badEigenvalues
              << " inputOrPaddingChanged=" << stats.inputOrPaddingChanged
              << " maxResidual=" << stats.maxResidual << '\n';
    return stats.nonfiniteVectors + stats.badResidual + stats.badNorm + stats.badOrthogonality
           + stats.badEigenvalues + stats.inputOrPaddingChanged == 0 ? 0 : 1;
}
"""
