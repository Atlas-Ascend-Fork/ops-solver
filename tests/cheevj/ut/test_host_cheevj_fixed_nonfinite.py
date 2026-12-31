# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cheevj fixed-host non-finite probe and cluster guards."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
ARCH22 = ROOT / "src/cheevj/arch22"
INC = ARCH22 / "cheevj_fixed_host.inc"
HOST_CPP = ARCH22 / "cheevj_host.cpp"


def _extract_block(text, signature):
    start = text.index(signature)
    brace_open = text.index("{", start)
    depth = 0
    for idx in range(brace_open, len(text)):
        ch = text[idx]
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return text[start:idx + 1]
    raise AssertionError(f"unterminated block for {signature}")


def _build_host_source():
    text = INC.read_text(encoding="utf-8")
    signatures = (
        "bool ProbesReconstruct(",
        "bool SubtractPreviousProjection(",
        "bool OrthonormalizeCluster(",
        "bool OrthonormalizeEigenvalueClusters(",
    )
    return "\n\n".join(_extract_block(text, sig) for sig in signatures)


DRIVER_HEAD = """
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
using Complex = std::complex<float>;
constexpr int ORTHOGONALITY_PROBE_COUNT = 2;
"""

DRIVER_TAIL = r"""
}  // namespace

static int CheckProbesReconstruct(float qnan, float inf) {
    int failures = 0;
    const std::vector<Complex> base = {{1.0f, 0.0f}, {0.0f, 1.0f}, {0.5f, -0.5f}, {-0.25f, 0.75f}};
    if (!ProbesReconstruct(base, base, 2)) {
        std::printf("FAIL exact probe rejected\n");
        ++failures;
    }
    auto perturbed = base;
    perturbed[0] = Complex(1.1f, 0.0f);
    if (ProbesReconstruct(base, perturbed, 2)) {
        std::printf("FAIL perturbed probe accepted\n");
        ++failures;
    }
    auto nanProbe = base;
    nanProbe[1] = Complex(qnan, 0.0f);
    if (ProbesReconstruct(base, nanProbe, 2)) {
        std::printf("FAIL NaN probe accepted\n");
        ++failures;
    }
    auto infProbe = base;
    infProbe[2] = Complex(inf, 0.0f);
    if (ProbesReconstruct(base, infProbe, 2)) {
        std::printf("FAIL +Inf probe accepted\n");
        ++failures;
    }
    auto negInfProbe = base;
    negInfProbe[3] = Complex(0.0f, -inf);
    if (ProbesReconstruct(base, negInfProbe, 2)) {
        std::printf("FAIL -Inf probe accepted\n");
        ++failures;
    }
    return failures;
}

static int CheckOrthonormalizeCluster(float qnan, float inf) {
    int failures = 0;
    std::vector<Complex> valid = {{3.0f, 0.0f}, {4.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}};
    if (!OrthonormalizeCluster(&valid, 2, 0, 2)) {
        std::printf("FAIL valid cluster rejected\n");
        ++failures;
    } else {
        double n0 = std::norm(valid[0]) + std::norm(valid[1]);
        double n1 = std::norm(valid[2]) + std::norm(valid[3]);
        Complex dot = std::conj(valid[0]) * valid[2] + std::conj(valid[1]) * valid[3];
        if (std::fabs(n0 - 1.0) > 1e-5 || std::fabs(n1 - 1.0) > 1e-5 || std::abs(dot) > 1e-5) {
            std::printf("FAIL valid cluster not orthonormal\n");
            ++failures;
        }
    }
    std::vector<Complex> zeroCol = {{1.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    if (OrthonormalizeCluster(&zeroCol, 2, 0, 2)) {
        std::printf("FAIL zero column accepted\n");
        ++failures;
    }
    std::vector<Complex> nanCol = {{1.0f, 0.0f}, {0.0f, 0.0f}, {qnan, 0.0f}, {1.0f, 0.0f}};
    if (OrthonormalizeCluster(&nanCol, 2, 0, 2)) {
        std::printf("FAIL NaN column accepted\n");
        ++failures;
    }
    std::vector<Complex> infCol = {{1.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {inf, 0.0f}};
    if (OrthonormalizeCluster(&infCol, 2, 0, 2)) {
        std::printf("FAIL +Inf column accepted\n");
        ++failures;
    }
    std::vector<Complex> negInfCol = {{-inf, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}};
    if (OrthonormalizeCluster(&negInfCol, 2, 0, 2)) {
        std::printf("FAIL -Inf column accepted\n");
        ++failures;
    }
    return failures;
}

static int CheckEigenvalueClusters(float qnan, float inf) {
    int failures = 0;
    std::vector<Complex> vecs = {{1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}};
    const float validEval[2] = {2.0f, 2.0f};
    if (!OrthonormalizeEigenvalueClusters(&vecs, 2, validEval)) {
        std::printf("FAIL valid clustered eigenvalues rejected\n");
        ++failures;
    }
    const float nanEval[2] = {1.0f, qnan};
    if (OrthonormalizeEigenvalueClusters(&vecs, 2, nanEval)) {
        std::printf("FAIL NaN eigenvalue accepted\n");
        ++failures;
    }
    const float infEval[2] = {inf, 1.0f};
    if (OrthonormalizeEigenvalueClusters(&vecs, 2, infEval)) {
        std::printf("FAIL Inf eigenvalue accepted\n");
        ++failures;
    }
    return failures;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    int failures = CheckProbesReconstruct(qnan, inf) +
                   CheckOrthonormalizeCluster(qnan, inf) +
                   CheckEigenvalueClusters(qnan, inf);
    return failures == 0 ? 0 : 1;
}
"""


def _compile_and_run_driver(source, binary_name, optimization, tmp_path, extra_flags=()):
    compiler = (
        (shutil.which("g++") or shutil.which("clang++") or shutil.which("c++"))
        if "-fopenmp" in extra_flags
        else (shutil.which("clang++") or shutil.which("g++") or shutil.which("c++"))
    )
    assert compiler is not None, "a C++17 host compiler is required"

    driver = tmp_path / f"{binary_name}.cpp"
    driver.write_text(source, encoding="utf-8")
    binary = tmp_path / binary_name

    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, *extra_flags, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_fixed_host_nonfinite(optimization, tmp_path):
    assert INC.is_file(), f"missing target include: {INC}"
    _compile_and_run_driver(
        DRIVER_HEAD + _build_host_source() + DRIVER_TAIL,
        "cheevj_fixed_nonfinite_test",
        optimization,
        tmp_path,
    )


COMPACT_SOLVER_HEAD = """
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
using Complex = std::complex<float>;
using DoubleComplex = std::complex<double>;
static constexpr int64_t HOST_OMP_PARALLEL_MIN_N = 256;
static constexpr int64_t HOST_OMP_PARALLEL_MIN_ACTIVE = 128;
static constexpr int HOST_OMP_THREAD_NUM = 16;
"""

COMPACT_SOLVER_TAIL = r"""
}  // namespace

static int CheckCompactSolvers(float qnan, float inf) {
    int failures = 0;
    const std::vector<Complex> valid = {
        {2.0f, 0.0f}, {0.0f, 1.0f}, {0.0f, 0.0f},
        {0.0f, -1.0f}, {2.0f, 0.0f}, {0.0f, 0.0f},
        {0.0f, 0.0f}, {0.0f, 0.0f}, {5.0f, 0.0f},
    };
    {
        auto a = valid;
        float w[3] = {0.0f, 0.0f, 0.0f};
        if (!SolveCompactHostJacobi(&a, 3, true, w) ||
            std::fabs(w[0] - 1.0f) > 1e-4f || std::fabs(w[1] - 3.0f) > 1e-4f || std::fabs(w[2] - 5.0f) > 1e-4f) {
            std::printf("FAIL Jacobi valid matrix\n");
            ++failures;
        }
    }
    {
        auto a = valid;
        float w[3] = {0.0f, 0.0f, 0.0f};
        if (!SolveCompactHostHouseholder(&a, 3, true, w) ||
            std::fabs(w[0] - 1.0f) > 1e-4f || std::fabs(w[1] - 3.0f) > 1e-4f || std::fabs(w[2] - 5.0f) > 1e-4f) {
            std::printf("FAIL Householder valid matrix\n");
            ++failures;
        }
    }
    const std::vector<Complex> badCases[] = {
        // Off-diagonal NaN with zero diagonal (used to slip past std::max and return converged=true).
        {{0.0f, 0.0f}, {qnan, 0.0f}, {0.0f, 0.0f},
         {qnan, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f},
         {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}},
        // Diagonal +Inf (used to make thresholdSquared=+Inf and return converged=true on sweep 0).
        {{inf, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f},
         {1.0f, 0.0f}, {2.0f, 0.0f}, {0.0f, 0.0f},
         {0.0f, 0.0f}, {0.0f, 0.0f}, {3.0f, 0.0f}},
        // Diagonal -Inf with imaginary off-diagonal.
        {{-inf, 0.0f}, {0.0f, 1.0f}, {0.0f, 0.0f},
         {0.0f, -1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f},
         {0.0f, 0.0f}, {0.0f, 0.0f}, {2.0f, 0.0f}},
    };
    for (int idx = 0; idx < 3; ++idx) {
        auto aj = badCases[idx];
        float wj[3] = {-7.0f, -7.0f, -7.0f};
        if (SolveCompactHostJacobi(&aj, 3, true, wj)) {
            std::printf("FAIL Jacobi accepted nonfinite case %d\n", idx);
            ++failures;
        }
        auto ah = badCases[idx];
        float wh[3] = {-7.0f, -7.0f, -7.0f};
        if (SolveCompactHostHouseholder(&ah, 3, true, wh)) {
            std::printf("FAIL Householder accepted nonfinite case %d\n", idx);
            ++failures;
        }
    }
    // Finite float matrix whose largest eigenvalue (1.5 * FLT_MAX) overflows float output w to +Inf.
    const float halfMax = 0.5f * std::numeric_limits<float>::max();
    const std::vector<Complex> overflowCase(9, Complex(halfMax, 0.0f));
    {
        auto aj = overflowCase;
        float wj[3] = {0.0f, 0.0f, 0.0f};
        if (SolveCompactHostJacobi(&aj, 3, false, wj)) {
            std::printf("FAIL Jacobi accepted float-overflow eigenvalue\n");
            ++failures;
        }
        auto ah = overflowCase;
        float wh[3] = {0.0f, 0.0f, 0.0f};
        if (SolveCompactHostHouseholder(&ah, 3, false, wh)) {
            std::printf("FAIL Householder accepted float-overflow eigenvalue\n");
            ++failures;
        }
    }
    // Exercise OpenMP parallel reduction path (n = 512 >= HOST_OMP_PARALLEL_MIN_N * 2).
    const int64_t ompN = HOST_OMP_PARALLEL_MIN_N * 2;
    std::vector<Complex> bigMatrix(static_cast<size_t>(ompN * ompN), Complex(1.0f, 0.0f));
    std::vector<DoubleComplex> bigWork(bigMatrix.size());
    if (!LoadFiniteRowMajorMatrix(bigMatrix, ompN, &bigWork)) {
        std::printf("FAIL OpenMP LoadFiniteRowMajorMatrix rejected finite n=512 matrix\n");
        ++failures;
    }
    bigMatrix.back() = Complex(qnan, 0.0f);
    if (LoadFiniteRowMajorMatrix(bigMatrix, ompN, &bigWork)) {
        std::printf("FAIL OpenMP LoadFiniteRowMajorMatrix accepted NaN in n=512 matrix\n");
        ++failures;
    }
    return failures;
}

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    return CheckCompactSolvers(qnan, inf) == 0 ? 0 : 1;
}
"""


def _build_compact_solver_source():
    text = HOST_CPP.read_text(encoding="utf-8")
    signatures = (
        "int64_t CompactColumnMajorIndex(",
        "bool IsFiniteComplex(",
        "bool AllFiniteFloats(",
        "bool AllFiniteJacobiDiagonals(",
        "void ApplyJacobiMatrixRotation(",
        "void ApplyJacobiVectorRotation(",
        "double RunJacobiSweep(",
        "std::vector<int64_t> SortJacobiEigenpairs(",
        "void WriteJacobiEigenvectors(",
        "bool LoadFiniteJacobiMatrix(",
        "bool SolveCompactHostJacobi(",
        "int64_t FindTridiagonalBlockEnd(",
        "void ApplyTridiagonalRotation(",
        "void RunTridiagonalQlIteration(",
        "bool SolveRealSymmetricTridiagonal(",
        "bool BuildHouseholderReflector(",
        "std::vector<DoubleComplex> BuildHouseholderUpdate(",
        "void ApplyHouseholderUpdate(",
        "void ReduceHermitianToTridiagonal(",
        "void BuildRealTridiagonal(",
        "std::vector<int64_t> SortRealEigenpairs(",
        "std::vector<DoubleComplex> BacktransformHouseholderVectors(",
        "void WriteHouseholderEigenvectors(",
        "bool LoadFiniteRowMajorMatrix(",
        "bool AllFiniteReals(",
        "bool SolveCompactHostHouseholder(",
    )
    return "\n\n".join(_extract_block(text, sig) for sig in signatures)


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cheevj_compact_host_solvers_reject_nonfinite(optimization, tmp_path):
    assert HOST_CPP.is_file(), f"missing target source: {HOST_CPP}"
    _compile_and_run_driver(
        COMPACT_SOLVER_HEAD + _build_compact_solver_source() + COMPACT_SOLVER_TAIL,
        "cheevj_compact_nonfinite_test",
        optimization,
        tmp_path,
        extra_flags=("-fopenmp",),
    )
