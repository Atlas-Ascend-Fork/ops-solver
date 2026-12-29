/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// CCgesv device acceptance: a file entry for the declared smoke suite and a self-check suite
// covering accuracy, dA/dB preservation, pivots, singular systems, L and U written back by an
// unconverged solve, padding, empty problems and argument guards.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <chrono>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../utils/complex_solver_test.h"
#include "solver_test/lapack_reference.h"

namespace
{
using ComplexSolverTest::Check;
using ComplexSolverTest::DeviceBuffer;
using ComplexSolverTest::Require;
using ComplexSolverTest::Session;
using Complex = aclsolverFloatComplex;
using Real = std::complex<double>;

constexpr Complex CANARY{1234.5f, -6789.25f};
constexpr int INFO_SENTINEL = -999;
// Large cases need more device memory than the normal-page pool of the device provides; huge pages come from a
// separate, much larger pool.
constexpr aclrtMemMallocPolicy kMemoryPolicy = ACL_MEM_MALLOC_HUGE_FIRST;

struct Problem
{
    int n = 0;
    int nrhs = 0;
    int lda = 0;
    int ldb = 0;
    int ldx = 0;
    std::vector<Complex> a;  // column-major with leading dimension lda, padding = CANARY
    std::vector<Complex> b;  // column-major with leading dimension ldb, padding = CANARY
};

struct Call
{
    bool nullHandle = false;             // pass a null handle
    aclsolverHandle_t handle = nullptr;  // a non-null handle replaces the session handle
    aclsolverFloatComplex* a = nullptr;
    int* pivots = nullptr;
    aclsolverFloatComplex* b = nullptr;
    aclsolverFloatComplex* x = nullptr;
    void* work = nullptr;
    size_t bytes = 0;
    int* niter = nullptr;
    int* info = nullptr;
};

struct Buffers
{
    explicit Buffers(const Problem& p)
        : a(std::max<size_t>(ABytes(p), 1), kMemoryPolicy),
          b(std::max<size_t>(BBytes(p), 1), kMemoryPolicy),
          x(std::max<size_t>(XBytes(p), 1), kMemoryPolicy),
          pivots(std::max<size_t>(static_cast<size_t>(p.n) * sizeof(int), 1), kMemoryPolicy),
          info(4, kMemoryPolicy)
    {
    }
    DeviceBuffer a, b, x, pivots, info;
    static size_t ABytes(const Problem& p) { return static_cast<size_t>(p.lda) * p.n * sizeof(Complex); }
    static size_t BBytes(const Problem& p) { return static_cast<size_t>(p.ldb) * p.nrhs * sizeof(Complex); }
    static size_t XBytes(const Problem& p) { return static_cast<size_t>(p.ldx) * p.nrhs * sizeof(Complex); }
};

struct Outcome
{
    aclsolverStatus_t status = ACLSOLVER_STATUS_UNKNOWN;
    int info = INFO_SENTINEL;
    int niter = INFO_SENTINEL;
    std::vector<Complex> a, b, x;
    std::vector<int> pivots;
};

aclsolverStatus_t Invoke(const Session& session, const Problem& p, const Call& c)
{
    return aclsolverDnCCgesv(c.nullHandle ? nullptr : (c.handle ? c.handle : session.handle), p.n, p.nrhs, c.a, p.lda,
                             c.pivots, c.b, p.ldb, c.x, p.ldx, c.work, c.bytes, c.niter, c.info);
}

bool Same(const std::vector<Complex>& left, const std::vector<Complex>& right)
{
    if (left.size() != right.size()) return false;
    for (size_t index = 0; index < left.size(); ++index)
        if (std::memcmp(&left[index], &right[index], sizeof(Complex)) != 0) return false;
    return true;
}

// The workspace holds a copy of A, so the query must use the same leading dimensions as the call.
size_t Query(const Session& session, const Problem& p)
{
    size_t bytes = 0;
    Check(aclsolverDnCCgesv_bufferSize(session.handle, p.n, p.nrhs, nullptr, p.lda, nullptr, nullptr, p.ldb, nullptr,
                                       p.ldx, nullptr, &bytes),
          "aclsolverDnCCgesv_bufferSize");
    return bytes;
}

Problem MakeProblem(int n, int nrhs, int padA, int padB, int padX)
{
    Problem p;
    p.n = n;
    p.nrhs = nrhs;
    p.lda = std::max(n, 1) + padA;
    p.ldb = std::max(n, 1) + padB;
    p.ldx = std::max(n, 1) + padX;
    p.a.assign(static_cast<size_t>(p.lda) * n, CANARY);
    p.b.assign(static_cast<size_t>(p.ldb) * nrhs, CANARY);
    return p;
}

void SetOperands(Problem& p, const std::vector<Real>& rowMajorA, const std::vector<Real>& rowMajorB)
{
    for (int column = 0; column < p.n; ++column)
        for (int row = 0; row < p.n; ++row)
            p.a[static_cast<size_t>(column) * p.lda + row] = {
                static_cast<float>(rowMajorA[static_cast<size_t>(row) * p.n + column].real()),
                static_cast<float>(rowMajorA[static_cast<size_t>(row) * p.n + column].imag())};
    for (int column = 0; column < p.nrhs; ++column)
        for (int row = 0; row < p.n; ++row)
            p.b[static_cast<size_t>(column) * p.ldb + row] = {
                static_cast<float>(rowMajorB[static_cast<size_t>(row) * p.nrhs + column].real()),
                static_cast<float>(rowMajorB[static_cast<size_t>(row) * p.nrhs + column].imag())};
}

// Runs one valid call. dX starts as CANARY so that untouched regions stay recognizable.
Outcome Run(const Session& session, const Problem& p)
{
    Buffers buffers(p);
    buffers.a.Upload(p.a.data(), Buffers::ABytes(p));
    buffers.b.Upload(p.b.data(), Buffers::BBytes(p));
    std::vector<Complex> initial(std::max<size_t>(Buffers::XBytes(p) / sizeof(Complex), 1), CANARY);
    buffers.x.Upload(initial.data(), Buffers::XBytes(p));
    const size_t bytes = p.n && p.nrhs ? Query(session, p) : 0;
    DeviceBuffer work(std::max<size_t>(bytes, 32), kMemoryPolicy);
    Outcome outcome;
    Call call;
    call.a = buffers.a.As<aclsolverFloatComplex>();
    call.pivots = buffers.pivots.As<int>();
    call.b = buffers.b.As<aclsolverFloatComplex>();
    call.x = buffers.x.As<aclsolverFloatComplex>();
    call.work = bytes ? work.As<void>() : nullptr;
    call.bytes = bytes;
    call.niter = &outcome.niter;
    call.info = buffers.info.As<int>();
    buffers.info.Upload(&outcome.info, sizeof(outcome.info));
    outcome.status = Invoke(session, p, call);
    session.Sync();
    outcome.a = p.a;
    outcome.b = p.b;
    buffers.a.Download(outcome.a.data(), Buffers::ABytes(p));
    buffers.b.Download(outcome.b.data(), Buffers::BBytes(p));
    outcome.x.assign(initial.size(), Complex{0, 0});
    buffers.x.Download(outcome.x.data(), Buffers::XBytes(p));
    outcome.pivots.assign(std::max(p.n, 1), 0);
    buffers.pivots.Download(outcome.pivots.data(), static_cast<size_t>(p.n) * sizeof(int));
    buffers.info.Download(&outcome.info, sizeof(outcome.info));
    outcome.pivots.resize(std::max(p.n, 0));
    return outcome;
}

std::vector<Real> RowMajor(const std::vector<Complex>& columnMajor, int rows, int columns, int ld)
{
    std::vector<Real> result(static_cast<size_t>(rows) * columns);
    for (int column = 0; column < columns; ++column)
        for (int row = 0; row < rows; ++row)
        {
            auto value = columnMajor[static_cast<size_t>(column) * ld + row];
            result[static_cast<size_t>(row) * columns + column] = {value.real, value.imag};
        }
    return result;
}

// Splits the rows among a bounded number of threads. The host checks of the largest cases evaluate more than
// 10^9 products, which would take minutes on one thread.
template <typename Function>
void ForEachRowBlock(int rows, Function function)
{
    const unsigned reported = std::thread::hardware_concurrency();
    const int threads = static_cast<int>(reported == 0 ? 1u : std::min(32u, reported));
    const int block = (rows + threads - 1) / threads;
    std::vector<std::thread> workers;
    for (int thread = 1; thread < threads && thread * block < rows; ++thread)
        workers.emplace_back(function, thread * block, std::min(rows, (thread + 1) * block));
    function(0, std::min(rows, block));
    for (std::thread& worker : workers) worker.join();
}

// ||B - A X||inf / (||A||inf * ||X||inf), evaluated in double precision from the device buffers.
double ResidualRatio(const Problem& p, const Outcome& outcome)
{
    const int n = p.n, nrhs = p.nrhs;
    std::vector<double> systemSums(n, 0.0), solutionSums(n, 0.0), residualSums(n, 0.0);
    ForEachRowBlock(n,
                    [&](int first, int last)
                    {
                        for (int row = first; row < last; ++row)
                        {
                            double systemNorm = 0, solutionNorm = 0, residualNorm = 0;
                            for (int column = 0; column < nrhs; ++column)
                            {
                                double real = 0, imag = 0;
                                for (int k = 0; k < n; ++k)
                                {
                                    const auto value = outcome.a[static_cast<size_t>(k) * p.lda + row];
                                    const auto solution = outcome.x[static_cast<size_t>(column) * p.ldx + k];
                                    real += static_cast<double>(value.real) * solution.real -
                                            static_cast<double>(value.imag) * solution.imag;
                                    imag += static_cast<double>(value.real) * solution.imag +
                                            static_cast<double>(value.imag) * solution.real;
                                }
                                const auto rhs = outcome.b[static_cast<size_t>(column) * p.ldb + row];
                                residualNorm += std::hypot(static_cast<double>(rhs.real) - real,
                                                           static_cast<double>(rhs.imag) - imag);
                                const auto solution = outcome.x[static_cast<size_t>(column) * p.ldx + row];
                                solutionNorm += std::hypot(solution.real, solution.imag);
                            }
                            for (int k = 0; k < n; ++k)
                            {
                                const auto value = outcome.a[static_cast<size_t>(k) * p.lda + row];
                                systemNorm += std::hypot(value.real, value.imag);
                            }
                            systemSums[static_cast<size_t>(row)] = systemNorm;
                            solutionSums[static_cast<size_t>(row)] = solutionNorm;
                            residualSums[static_cast<size_t>(row)] = residualNorm;
                        }
                    });
    auto maximum = [](const std::vector<double>& values)
    {
        double norm = 0;
        for (double value : values) norm = std::max(norm, value);
        return norm;
    };
    const double scale = maximum(systemSums) * maximum(solutionSums);
    return maximum(residualSums) / (scale > 0 ? scale : 1);
}

// The acceptance reference is the system LAPACK: zgesv solves the system in double precision.
// a is row-major n-by-n and b is row-major n-by-nrhs; on return b holds the reference solution.
// Returns false when LAPACK reports a singular matrix.
bool SolveReference(const std::vector<Real>& a, int n, std::vector<Real>& b, int nrhs)
{
    std::vector<std::complex<double>> factors(static_cast<size_t>(n) * n), rhs(static_cast<size_t>(n) * nrhs);
    for (int column = 0; column < n; ++column)
        for (int row = 0; row < n; ++row)
            factors[static_cast<size_t>(column) * n + row] = a[static_cast<size_t>(row) * n + column];
    for (int column = 0; column < nrhs; ++column)
        for (int row = 0; row < n; ++row)
            rhs[static_cast<size_t>(column) * n + row] = b[static_cast<size_t>(row) * nrhs + column];
    const solver_test::reference::SolveReference<std::complex<double>> reference =
        solver_test::reference::Gesv<std::complex<double>>(factors, n, rhs, nrhs);
    if (reference.info != 0) return false;
    for (int column = 0; column < nrhs; ++column)
        for (int row = 0; row < n; ++row)
            b[static_cast<size_t>(row) * nrhs + column] = reference.x[static_cast<size_t>(column) * n + row];
    return true;
}

std::vector<Real> RandomMatrix(std::mt19937& rng, int rows, int columns)
{
    // A 64-bit generator seeded from the caller keeps every matrix deterministic and fills more than 10^8
    // entries in seconds; the standard distribution of mt19937 needs minutes for that.
    std::uint64_t state = (static_cast<std::uint64_t>(rng()) << 32) | rng();
    auto uniform = [&state]()
    {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(static_cast<std::uint32_t>(state >> 32)) / 2147483648.0 - 1.0;
    };
    std::vector<Real> result(static_cast<size_t>(rows) * columns);
    for (Real& value : result)
    {
        const double real = uniform();
        value = Real(real, uniform());
    }
    return result;
}

void RequireSolved(const Outcome& outcome, const Problem& p, const std::string& name)
{
    const double ratio = ResidualRatio(p, outcome);
    std::cout << "  [ .. ] " << name << " status=" << outcome.status << " dinfo=" << outcome.info
              << " niter=" << outcome.niter << " ratio=" << ratio << std::endl;
    Require(outcome.status == ACLSOLVER_STATUS_SUCCESS, name + ": status " + std::to_string(outcome.status));
    Require(outcome.info == 0, name + ": dinfo=" + std::to_string(outcome.info));
    Require(outcome.niter >= 1, name + ": niter=" + std::to_string(outcome.niter));
    Require(Same(outcome.a, p.a), name + ": dA changed");
    Require(Same(outcome.b, p.b), name + ": dB changed");
    for (int row = 0; row < p.n; ++row)
        Require(outcome.pivots[row] >= row + 1 && outcome.pivots[row] <= p.n, name + ": pivot out of range");
    for (int column = 0; column < p.nrhs; ++column)
        for (int row = p.n; row < p.ldx; ++row)
            Require(std::memcmp(&outcome.x[static_cast<size_t>(column) * p.ldx + row], &CANARY, sizeof(Complex)) == 0,
                    name + ": dX padding");
    const double limit = 1e-5 * std::sqrt(static_cast<double>(p.n)) + 1e-6;
    Require(std::isfinite(ratio) && ratio <= limit,
            name + ": residual ratio " + std::to_string(ratio) + " > " + std::to_string(limit));
    std::cout << "  [PASS] " << name << " niter=" << outcome.niter << " ratio=" << ratio << std::endl;
}

// One random case of the given size, checked like the rest of the suite: "ccgesv_test --case n nrhs [device_id]".
// It is the way to run an order or right-hand-side count that the suite does not cover. The elapsed time covers
// the call and the transfers, not the host checks.
void TimeCase(const Session& session, int n, int nrhs)
{
    Problem p = MakeProblem(n, nrhs, 0, 0, 0);
    std::mt19937 rng(20261227u);
    SetOperands(p, RandomMatrix(rng, n, n), RandomMatrix(rng, n, nrhs));
    const auto start = std::chrono::steady_clock::now();
    const Outcome outcome = Run(session, p);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    RequireSolved(outcome, p, "timed_" + std::to_string(n) + "x" + std::to_string(nrhs));
    std::cout << "  elapsed_ms=" << ms << " (including upload and download, not the host checks)" << std::endl;
}

// Repeatability: the same input must give bit-identical factors' pivots and solution on every run. A kernel
// with a data race or an uninitialized read passes every single-run check and only shows up across runs.
void CheckRepeatable(const Session& session, int n, int nrhs, unsigned seed)
{
    Problem p = MakeProblem(n, nrhs, 0, 0, 0);
    std::mt19937 rng(seed);
    SetOperands(p, RandomMatrix(rng, n, n), RandomMatrix(rng, n, nrhs));
    const Outcome first = Run(session, p);
    RequireSolved(first, p, "repeat_first_" + std::to_string(n) + "x" + std::to_string(nrhs));
    for (int repeat = 2; repeat <= 3; ++repeat)
    {
        const Outcome again = Run(session, p);
        Require(again.status == first.status && again.info == first.info && again.niter == first.niter,
                "repeat: status, dinfo or niter differ between runs");
        Require(Same(again.x, first.x), "repeat: the solution differs between runs");
        Require(again.pivots == first.pivots, "repeat: the pivots differ between runs");
    }
    std::cout << "  [PASS] repeat_" << n << "x" << nrhs << " (3 identical runs)" << std::endl;
}

void CheckAgainstReference(const Session& session, int n, int nrhs)
{
    Problem p = MakeProblem(n, nrhs, 0, 0, 0);
    std::mt19937 rng(20261224u);
    const auto a = RandomMatrix(rng, n, n);
    auto b = RandomMatrix(rng, n, nrhs);
    SetOperands(p, a, b);
    const Outcome outcome = Run(session, p);
    RequireSolved(outcome, p, "reference_" + std::to_string(n) + "x" + std::to_string(nrhs));
    Require(SolveReference(a, n, b, nrhs), "reference solve is singular");
    const auto x = RowMajor(outcome.x, n, nrhs, p.ldx);
    double error = 0, scale = 0;
    for (size_t index = 0; index < x.size(); ++index)
    {
        error = std::max(error, std::abs(x[index] - b[index]));
        scale = std::max(scale, std::abs(b[index]));
    }
    Require(error <= 1e-3 * scale, "solution differs from the double precision reference");
}

void CheckPadded(const Session& session, int n, int nrhs, int pad, unsigned seed)
{
    Problem p = MakeProblem(n, nrhs, pad, pad, pad);
    std::mt19937 rng(seed);
    SetOperands(p, RandomMatrix(rng, n, n), RandomMatrix(rng, n, nrhs));
    RequireSolved(Run(session, p), p, "padded_" + std::to_string(n) + "x" + std::to_string(nrhs));
}

// Columns scaled by descending powers of ten make the system ill-conditioned while every
// entry stays a plain single-precision value.
void CheckIllConditioned(const Session& session)
{
    Problem p = MakeProblem(64, 2, 0, 0, 0);
    std::mt19937 rng(97u);
    auto left = RandomMatrix(rng, 64, 64), right = RandomMatrix(rng, 64, 64);
    std::vector<Real> a(static_cast<size_t>(64) * 64);
    for (int row = 0; row < 64; ++row)
        for (int column = 0; column < 64; ++column)
            for (int k = 0; k < 64; ++k)
                a[row * 64 + column] += left[row * 64 + k] * std::pow(10.0, -6.0 * k / 63.0) * right[k * 64 + column];
    SetOperands(p, a, RandomMatrix(rng, 64, 2));
    RequireSolved(Run(session, p), p, "ill_conditioned_64");
}

void CheckZeroRightHandSide(const Session& session)
{
    Problem p = MakeProblem(8, 2, 1, 1, 1);
    std::mt19937 rng(7u);
    SetOperands(p, RandomMatrix(rng, 8, 8), std::vector<Real>(16));
    const Outcome outcome = Run(session, p);
    RequireSolved(outcome, p, "zero_rhs");
    for (int column = 0; column < p.nrhs; ++column)
        for (int row = 0; row < p.n; ++row)
        {
            auto value = outcome.x[static_cast<size_t>(column) * p.ldx + row];
            Require(value.real == 0.0f && value.imag == 0.0f, "zero right-hand side must give a zero solution");
        }
}

void CheckSingular(const Session& session)
{
    Problem p = MakeProblem(6, 2, 1, 1, 1);
    std::mt19937 rng(11u);
    auto a = RandomMatrix(rng, 6, 6);
    for (int column = 0; column < 6; ++column) a[4 * 6 + column] = Real(0, 0);  // an exactly zero row
    SetOperands(p, a, RandomMatrix(rng, 6, 2));
    const Outcome outcome = Run(session, p);
    Require(outcome.status == ACLSOLVER_STATUS_IRS_OUT_OF_RANGE, "singular: status");
    Require(outcome.info > 0, "singular: dinfo must report the zero pivot");
    Require(outcome.niter == -3, "singular: niter must be -3");
    Require(Same(outcome.a, p.a) && Same(outcome.b, p.b), "singular: dA and dB must stay untouched");
    for (auto value : outcome.x)
        Require(value.real == CANARY.real && value.imag == CANARY.imag, "singular: dX touched");
    std::cout << "  [PASS] singular system dinfo=" << outcome.info << " niter=" << outcome.niter << std::endl;
}

// A tiny factor with a huge right-hand side overflows X, so the residual is non-finite and the
// refinement stops with niter = -5 instead of reporting convergence.
void CheckOverflow(const Session& session)
{
    Problem p = MakeProblem(4, 1, 0, 0, 0);
    std::vector<Real> a(16, Real(0, 0)), b(4);
    for (int k = 0; k < 4; ++k)
    {
        a[k * 4 + k] = Real(1e-20, 0);
        b[k] = Real(1e20, 0);
    }
    SetOperands(p, a, b);
    const Outcome outcome = Run(session, p);
    Require(outcome.status == ACLSOLVER_STATUS_IRS_OUT_OF_RANGE && outcome.info == 0, "overflow: status and dinfo");
    Require(outcome.niter == -5, "overflow: niter must be -5, got " + std::to_string(outcome.niter));
    // dA is rewritten with L and U, which coincide with this diagonal input; the pivot output proves the factorization
    // ran.
    Require(outcome.pivots[0] == 1 && outcome.pivots[3] == 4, "overflow: pivots must describe the factorization");
    Require(Same(outcome.b, p.b), "overflow: dB must stay untouched");
    std::cout << "  [PASS] overflow stops the refinement with niter=" << outcome.niter << std::endl;
}

// 未收敛时 dA 必须被写成 L、U。溢出用例用的是对角矩阵，它的 L、U 与 A 相同，分辨不出 dA 有没有被写入；
// 这里让下三角出现一个乘数，使写回的 L、U 与 A 不同。
void CheckFailureExposesFactorization(const Session& session)
{
    Problem p = MakeProblem(2, 1, 0, 0, 0);
    std::vector<Real> a(4, Real(0, 0)), b(2, Real(0, 0));
    a[0] = Real(1e-20, 0);  // a(1,1)，行主序
    a[2] = Real(1e-20, 0);  // a(2,1)：l(2,1) = a(2,1) / a(1,1) = 1
    a[3] = Real(1e-20, 0);  // a(2,2)
    b[0] = Real(1e20, 0);   // x(1) = 1e20 / 1e-20 超出单精度范围，残差非有限
    SetOperands(p, a, b);
    const Outcome outcome = Run(session, p);
    Require(outcome.status == ACLSOLVER_STATUS_IRS_OUT_OF_RANGE && outcome.info == 0, "expose: status and dinfo");
    Require(outcome.niter == -5, "expose: niter must be -5, got " + std::to_string(outcome.niter));
    Require(outcome.pivots[0] == 1 && outcome.pivots[1] == 2, "expose: pivots must keep both rows in place");
    Require(!Same(outcome.a, p.a), "expose: dA must be overwritten with L and U");
    // 列主序的 L、U：对角线及以上是 U，对角线以下是 L 的乘数。
    const Complex expected[] = {{1e-20f, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}, {1e-20f, 0.0f}};
    for (size_t index = 0; index < 4; ++index)
    {
        const double error =
            std::hypot(outcome.a[index].real - expected[index].real, outcome.a[index].imag - expected[index].imag);
        // 预期为 0 的元素按远小于 1e-20 的绝对容差检查，其余元素按相对容差检查。
        const double magnitude = std::abs(expected[index].real);
        const double tolerance = magnitude == 0.0 ? 1e-30 : 1e-6 * magnitude;
        Require(error <= tolerance, "expose: dA does not hold L and U");
    }
    Require(Same(outcome.b, p.b), "expose: dB must stay untouched");
    std::cout << "  [PASS] unconverged solve exposes L and U in dA" << std::endl;
}

void CheckEmpty(const Session& session, int n, int nrhs)
{
    Problem p = MakeProblem(n, nrhs, 1, 1, 1);
    const Outcome outcome = Run(session, p);
    Require(outcome.status == ACLSOLVER_STATUS_SUCCESS, "empty: status");
    Require(outcome.info == 0 && outcome.niter == 0, "empty: dinfo and niter must be zero");
}

void CheckNonFinite(const Session& session, bool inA)
{
    Problem p = MakeProblem(4, 1, 0, 0, 0);
    std::mt19937 rng(13u);
    auto a = RandomMatrix(rng, 4, 4);
    auto b = RandomMatrix(rng, 4, 1);
    (inA ? a[5] : b[2]) = Real(std::nanf(""), 0);
    SetOperands(p, a, b);
    const Outcome outcome = Run(session, p);
    Require(outcome.status == ACLSOLVER_STATUS_INVALID_VALUE, "non-finite input must be rejected");
    Require(outcome.info == (inA ? -3 : -6), "non-finite input must name the offending buffer");
    Require(Same(outcome.a, p.a) && Same(outcome.b, p.b), "non-finite: inputs must stay untouched");
}

struct Expectation
{
    const char* name;
    aclsolverStatus_t status;
    int info;  // INFO_SENTINEL leaves dinfo unchecked
};

// Runs one call, then compares the status and, when requested, the dinfo written by the library.
void VerifyCall(const Session& session, const Problem& p, Call& call, const DeviceBuffer& storage, int* niter,
                const Expectation& expected)
{
    int info = 0;
    storage.Upload(&info, sizeof(info));
    const auto status = Invoke(session, p, call);
    session.Sync();
    storage.Download(&info, sizeof(info));
    Require(status == expected.status, std::string(expected.name) + ": status " + std::to_string(status));
    if (expected.info != INFO_SENTINEL)
    {
        Require(info == expected.info, std::string(expected.name) + ": dinfo " + std::to_string(info) + " expected " +
                                           std::to_string(expected.info));
    }
    std::cout << "  [PASS] guard " << expected.name << std::endl;
}

// 空指针和工作区不足的检查，每个用例只改一个指针或一个长度。
void CheckNullPointerGuards(const Session& session, const Problem& p, Call& call, Buffers& buffers, int& niter)
{
    constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;
    const Expectation cases[] = {{"null_dinfo", INVALID, INFO_SENTINEL},
                                 {"null_niter", INVALID, -12},
                                 {"null_dA", INVALID, -3},
                                 {"null_dipiv", INVALID, -5},
                                 {"null_dB", INVALID, -6},
                                 {"null_dX", INVALID, -8},
                                 {"null_workspace", INVALID, -10},
                                 {"short_workspace", INVALID, -11}};
    for (const Expectation& item : cases)
    {
        Call probe = call;
        const std::string name = item.name;
        if (name == "null_dinfo") probe.info = nullptr;
        if (name == "null_niter") probe.niter = nullptr;
        if (name == "null_dA") probe.a = nullptr;
        if (name == "null_dipiv") probe.pivots = nullptr;
        if (name == "null_dB") probe.b = nullptr;
        if (name == "null_dX") probe.x = nullptr;
        if (name == "null_workspace") probe.work = nullptr;
        if (name == "short_workspace") probe.bytes = call.bytes - 32;
        VerifyCall(session, p, probe, buffers.info, &niter, item);
    }
}

// 被写入的缓冲区不得与其他缓冲区重叠。
void CheckAliasGuards(const Session& session, const Problem& p, Call& call, Buffers& buffers, int& niter)
{
    constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;
    Call probe = call;
    probe.x = call.a;
    VerifyCall(session, p, probe, buffers.info, &niter, {"x_aliases_a", INVALID, -8});
    probe = call;
    probe.x = call.b;
    VerifyCall(session, p, probe, buffers.info, &niter, {"x_aliases_b", INVALID, -8});
    probe = call;
    probe.pivots = reinterpret_cast<int*>(call.a);
    VerifyCall(session, p, probe, buffers.info, &niter, {"pivots_alias_a", INVALID, -5});
    probe = call;
    probe.pivots = reinterpret_cast<int*>(call.b);
    VerifyCall(session, p, probe, buffers.info, &niter, {"pivots_alias_b", INVALID, -5});
    probe = call;
    probe.info = call.pivots;
    VerifyCall(session, p, probe, buffers.info, &niter, {"dinfo_aliases_pivots", INVALID, INFO_SENTINEL});
}

// 句柄相关的检查：基线调用、未绑定流的句柄、空句柄，以及查询接口对无效参数的处理。
void CheckHandleGuards(const Session& session, const Problem& p, Call& call, Buffers& buffers, int& niter, size_t bytes)
{
    VerifyCall(session, p, call, buffers.info, &niter, {"valid_baseline", ACLSOLVER_STATUS_SUCCESS, 0});
    aclsolverHandle_t bare = nullptr;
    Check(aclsolverCreate(&bare), "aclsolverCreate");
    size_t queried = 0;
    Check(aclsolverDnCCgesv_bufferSize(bare, 4, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr, &queried),
          "query on an unbound handle");
    Require(queried == bytes, "unbound handle query differs");
    Require(aclsolverDnCCgesv_bufferSize(session.handle, -1, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr,
                                         &queried) == ACLSOLVER_STATUS_INVALID_VALUE,
            "query must reject a negative order");
    Require(aclsolverDnCCgesv_bufferSize(session.handle, 4, 1, nullptr, 4, nullptr, nullptr, 4, nullptr, 4, nullptr,
                                         nullptr) == ACLSOLVER_STATUS_INVALID_VALUE,
            "query must reject a null size output");
    Call probe = call;
    probe.handle = bare;
    VerifyCall(session, p, probe, buffers.info, &niter,
               {"unbound_stream", ACLSOLVER_STATUS_INVALID_VALUE, INFO_SENTINEL});
    probe = call;
    probe.nullHandle = true;
    VerifyCall(session, p, probe, buffers.info, &niter,
               {"null_handle", ACLSOLVER_STATUS_HANDLE_IS_NULLPTR, INFO_SENTINEL});
    Check(aclsolverDestroy(bare), "aclsolverDestroy");
}

// 标量参数的检查：复用基线调用的缓冲区，每次只改一个标量。
void CheckScalarGuards(const Session& session, const Problem& p, Call& call, Buffers& buffers, int& niter)
{
    constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;
    Problem q = p;
    q.n = -1;
    VerifyCall(session, q, call, buffers.info, &niter, {"negative_n", INVALID, -1});
    q = p;
    q.nrhs = -1;
    VerifyCall(session, q, call, buffers.info, &niter, {"negative_nrhs", INVALID, -2});
    q = p;
    q.lda = 3;
    VerifyCall(session, q, call, buffers.info, &niter, {"small_lda", INVALID, -4});
    q = p;
    q.ldb = 3;
    VerifyCall(session, q, call, buffers.info, &niter, {"small_ldb", INVALID, -7});
    q = p;
    q.ldx = 3;
    VerifyCall(session, q, call, buffers.info, &niter, {"small_ldx", INVALID, -9});
}

void CheckGuards(const Session& session)
{
    Problem p = MakeProblem(4, 1, 0, 0, 0);
    std::mt19937 rng(17u);
    SetOperands(p, RandomMatrix(rng, 4, 4), RandomMatrix(rng, 4, 1));
    Buffers buffers(p);
    buffers.a.Upload(p.a.data(), Buffers::ABytes(p));
    buffers.b.Upload(p.b.data(), Buffers::BBytes(p));
    const size_t bytes = Query(session, p);
    Require(bytes > 0, "workspace query returned zero bytes");
    DeviceBuffer work(bytes, kMemoryPolicy);
    int niter = 0;
    Call call;
    call.a = buffers.a.As<aclsolverFloatComplex>();
    call.pivots = buffers.pivots.As<int>();
    call.b = buffers.b.As<aclsolverFloatComplex>();
    call.x = buffers.x.As<aclsolverFloatComplex>();
    call.work = work.As<void>();
    call.bytes = bytes;
    call.niter = &niter;
    call.info = buffers.info.As<int>();
    CheckHandleGuards(session, p, call, buffers, niter, bytes);
    CheckScalarGuards(session, p, call, buffers, niter);
    CheckNullPointerGuards(session, p, call, buffers, niter);
    CheckAliasGuards(session, p, call, buffers, niter);
}

}  // namespace

namespace
{
std::vector<Real> ReadRowMajor(const std::string& path, size_t elements)
{
    std::vector<Complex> raw(elements);
    std::ifstream input(path, std::ios::binary);
    Require(bool(input), "open " + path);
    input.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(elements * sizeof(Complex)));
    Require(input.gcount() == static_cast<std::streamsize>(elements * sizeof(Complex)) &&
                input.peek() == std::char_traits<char>::eof(),
            "input size mismatch: " + path);
    std::vector<Real> result(elements);
    for (size_t index = 0; index < elements; ++index) result[index] = {raw[index].real, raw[index].imag};
    return result;
}

void WriteRowMajor(const std::string& path, const std::vector<Complex>& columnMajor, int rows, int columns, int ld)
{
    const auto values = RowMajor(columnMajor, rows, columns, ld);
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    Require(bool(output), "open " + path);
    std::vector<Complex> raw(values.size());
    for (size_t index = 0; index < values.size(); ++index)
        raw[index] = {static_cast<float>(values[index].real()), static_cast<float>(values[index].imag())};
    output.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(Complex)));
    Require(bool(output), "write " + path);
}

// Declared smoke entry: reads row-major A and B, writes row-major X and the unchanged device B.
int RunFileCase(int n, int nrhs, int device)
{
    const std::string root = "./tests/ccgesv/assets/data";
    Problem p = MakeProblem(n, nrhs, 0, 0, 0);
    SetOperands(p, ReadRowMajor(root + "/input/A_gm.bin", static_cast<size_t>(n) * n),
                ReadRowMajor(root + "/input/B_gm.bin", static_cast<size_t>(n) * nrhs));
    Session session(device);
    const Outcome outcome = Run(session, p);
    Require(outcome.status == ACLSOLVER_STATUS_SUCCESS && outcome.info == 0,
            "file case: status " + std::to_string(outcome.status) + " dinfo " + std::to_string(outcome.info));
    WriteRowMajor(root + "/output/X_gm.bin", outcome.x, n, nrhs, p.ldx);
    WriteRowMajor(root + "/output/B_gm.bin", outcome.b, n, nrhs, p.ldb);
    std::cout << "niter=" << outcome.niter << std::endl;
    return 0;
}
}  // namespace

namespace
{
// Parses "--files n nrhs [device_id]" or "--case n nrhs [device_id]"; returns false for another mode.
bool ParseCases(int argc, char** argv, const char* tag, int& n, int& nrhs, int& device, const char* usage,
                const char* dimensionError)
{
    if (argc < 4 || std::string(argv[1]) != tag)
    {
        return false;
    }
    Require(argc <= 5, usage);
    n = std::atoi(argv[2]);
    nrhs = std::atoi(argv[3]);
    Require(n > 0 && nrhs > 0 && std::to_string(n) == argv[2] && std::to_string(nrhs) == argv[3], dimensionError);
    device = argc == 5 ? std::atoi(argv[4]) : 0;
    return true;
}

// Runs the cases of the suite.
void RunSelfCheck(const Session& session)
{
    CheckAgainstReference(session, 8, 2);
    CheckAgainstReference(session, 32, 1);
    CheckAgainstReference(session, 50, 5);
    CheckPadded(session, 1, 1, 0, 1u);
    CheckPadded(session, 3, 1, 1, 2u);
    CheckPadded(session, 7, 2, 2, 3u);
    CheckPadded(session, 16, 16, 0, 4u);
    CheckPadded(session, 33, 4, 3, 5u);
    CheckPadded(session, 64, 1, 0, 6u);
    CheckPadded(session, 100, 8, 5, 7u);
    CheckPadded(session, 257, 3, 1, 8u);
    // A large order with one right-hand side, a large right-hand-side count on a quarter-order problem, and a
    // count past the former 128-column limit run in every pass of the suite.
    TimeCase(session, 16384, 1);
    TimeCase(session, 4096, 128);
    TimeCase(session, 64, 200);
    // 200 and 257 cross the row-tile boundaries of the LU updates; 2048x8 covers many tiles and columns.
    CheckRepeatable(session, 200, 3, 31u);
    CheckRepeatable(session, 257, 3, 32u);
    CheckRepeatable(session, 2048, 8, 33u);
    CheckIllConditioned(session);
    CheckZeroRightHandSide(session);
    CheckSingular(session);
    CheckOverflow(session);
    CheckFailureExposesFactorization(session);
    CheckEmpty(session, 0, 3);
    CheckEmpty(session, 5, 0);
    CheckEmpty(session, 0, 0);
    CheckNonFinite(session, true);
    CheckNonFinite(session, false);
    CheckGuards(session);
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        int n = 0, nrhs = 0, device = 0;
        if (ParseCases(argc, argv, "--files", n, nrhs, device, "usage: ccgesv_test --files n nrhs [device_id]",
                       "positive dimensions required"))
        {
            return RunFileCase(n, nrhs, device);
        }
        if (ParseCases(argc, argv, "--case", n, nrhs, device, "usage: ccgesv_test --case n nrhs [device_id]",
                       "usage: ccgesv_test --case n nrhs [device_id]"))
        {
            Session session(device);
            TimeCase(session, n, nrhs);
            return 0;
        }
        if (argc == 2)
        {
            device = std::atoi(argv[1]);
        }
        Require(argc <= 2, "usage: ccgesv_test [device_id]");
        Session session(device);
        RunSelfCheck(session);
        std::cout << "[Success] all CCgesv cases passed." << std::endl;
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
