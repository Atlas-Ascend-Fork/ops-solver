## SSgels Operator Implementation

## Overview

Solver SSgels operator implementation (`aclsolverSSgels / aclsolverSSgels_bufferSize`). Solves overdetermined/square least squares problems (the QR route).

## Supported Products

- Ascend 950PR / Ascend 950DT

## Directory Structure Introduction

```
├── sgels
│   ├── CMakeLists.txt       // Build project file
│   ├── README.md            // Description document (this file)
│   ├── sgels_test.cpp    // Operator invocation sample and self-test
│   ├── scenario.inc         // Cross-API must-test scenarios (task book §3.5)
│   ├── scenario_chain.inc    // Chained invocation must-test scenarios
│   ├── ut                   // Host regression guards (test_host_*.py)
│   └── data                 // Test data directory
│       ├── sgels_cases.txt      // 166 accuracy/performance cases (of which 108 failed by cuSolver itself, with no GPU baseline)
│       └── sgels_cases_pow2.txt // 46 cases of 2^k and 2^k-1 shapes, with nrhs rotating 1/8/32/128
```

## Operator Description

- Operator function:
    $$\min_X \lVert A X - B \rVert_F, \qquad A \in \mathbb{R}^{m \times n},\; m \ge n$$
    Implemented in three parts: `Sgeqrf(A)` → `Sormqr(LEFT, OP_T)` applying $Q^{T}$ to a copy of B → upper triangular back substitution $R X = (Q^{T}B)(1{:}n,:)$.

- Operator specification:

    | Input/Output | name | shape | data type | Description |
    |---|---|---|---|---|
    | Input | m, n, nrhs | [1] | int | m >= n >= 0, nrhs >= 0 |
    | Input/output | dA | [ldda, n] | FLOAT32 | Column-major ND; **the content is destroyed after solving** (allowed by the task book); ldda >= max(1, m) |
    | Input | dB | [lddb, nrhs] | FLOAT32 | Column-major ND, **read-only and not modified**; lddb >= max(1, m) |
    | Output | dX | [lddx, nrhs] | FLOAT32 | Column-major ND, the solution of n x nrhs; **it must not be at the same address as dB or dA** (returning info = -8 when at the same address); lddx >= max(1, n) |
    | Input | dWorkspace / lwork_bytes | - | void*/size_t | Device workspace, counted in **bytes** |
    | Output | niter | [1] | int* | **Host scalar**. This implementation is a direct QR solution without iterative refinement, always 0 |
    | Output | dinfo | [1] | INT32 | 0 for success; -i for the i-th invalid parameter |

    Kernel function name: `strsm_mix_kernel (the first two parts reuse sgeqrf_mix_kernel / sormqr_mix_kernel)`

- Operator constraints: the upper limits of m / n are 4096; m >= n is required (m < n returns info = -1); when `dX` is at the same address as `dB` or `dA`, info = -8 is returned; `dinfo` does not allow nullptr.

- Invocation implementation: the Host side performs parameter validation and workspace layout, and dispatches the kernel function using the kernel invocation syntax `<<<>>>`.

## Accuracy Criterion

The accuracy criterion is taken from task book §3.2.1-4, branching by shape:
    - Square m = n: LAPACK **SQRT16**, `resid_j = ‖B_j − A·X_j‖₁ / (max(m,n)·‖A‖₁·‖X_j‖₁·ε)` taking the maximum per column, with the threshold `max(5·ratio_cpu, 0.015)`;
    - Overdetermined m > n: LAPACK **SQRT17**, `ratio_opt = ‖RᵀA‖₁ / (‖A‖₁·‖B‖₁·max(m,n,nrhs)·ε)` (R = B − A·X), with the threshold `10·ratio_opt_cpu`.
      ⚠ The pure relative criterion loses discrimination when `ratio_opt_cpu → 0` (the least squares solution makes the normal equation residual close to 0 by nature; measured CPU-side values are as low as 1e-6~1e-8),
      so the threshold is supplemented with an **absolute floor of 1.0** (the dimension has been normalized by ε, and 1.0 means "the magnitude of 1 ulp"). This is a supplement rather than a relaxation.

## Build and Run

### 1. Prerequisites

| Dependency | Description |
|---|---|
| Hardware | Ascend 950PR (the Name of `npu-smi info` should be `Ascend950PR`) |
| CANN | 9.0.0 and later. The self-test of this operator was completed on **CANN 9.1.0** (`V100R001C11SPC001B243`) with driver **25.7.rc1.6** |
| CATLASS | The GEMM layer of the QR series is based on CATLASS (cann/catlass, fixed commit `e420328d…`), and `cmake/third_party/catlass-fetch.cmake` automatically downloads and verifies SHA256 when building for Ascend 950 series SOCs (with `SOC_VERSION` starting with `ascend950` after lowercasing, such as the `--soc=Ascend950PR_9579` used in the commands of this document), **with no manual clone needed**; in an offline environment, the archive can be placed in advance at `third_party/cache/catlass-e420328d38945dea53ac8ee56795215db20b943b.tar.gz`. Task book §2.2 explicitly allows "implementation based on AscendC/CATLASS" |

### 2. Configure Environment Variables

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 3. Build

Both methods work, with the first (the in-repo script) recommended:

```bash
# Method 1: the in-repo build.sh
bash build.sh --ops=sgels --soc=Ascend950PR_9579 --run

# Method 2: invoke cmake directly (five operators built together)
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export LINUX_INCLUDE_PATH=$ASCEND_HOME_PATH/$(uname -m)-linux/include
export EAGER_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64
cmake -S . -B build -DSOC_VERSION=Ascend950PR_9579 \
         -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST=ON \
         "-DTEST_NAMES=sgeqrf;sorgqr;sormqr;xlarft;sgels"
cmake --build build -j16
```

> Setting `CATLASS_HOME` gives its `include` directory priority when compiling but does not replace the CATLASS fetch step. For a standard offline Ascend 950 build, [cache the pinned archive](../cholesky/README_en.md#environment-and-dependencies) before configuring CMake, even if `CATLASS_HOME` points to a local checkout containing `include/catlass`.

### 4. Run

Execute the following commands from the repository root directory.

```bash
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd build/tests/sgels
./sgels_test                                     # Functions + 23 parameter validations + 3 empty problems + 14 shapes (nrhs covering 1/8/32/128)
./sgels_test scenario                            # The 15 cross-API must-test scenarios of task book §3.5 (see below)
./sgels_test sweep     data/sgels_cases.txt 0    # Full 166 accuracy cases (the 3rd parameter is extra padding)
./sgels_test perfsweep data/sgels_cases.txt      # Full performance (the 58 cases with GPU baselines are judged one by one, and the other 108 are only recorded)
./sgels_test sweep     data/sgels_cases_pow2.txt 0    # 46 cases of 2^k and 2^k-1 shapes
./sgels_test sweep     data/sgels_cases_pow2.txt 8    # The same as above, padding +8
./sgels_test sweep     data/sgels_cases_pow2.txt 32   # The same as above, padding +32
```

### Cross-API Must-Test Scenarios (`./sgels_test scenario`)

The cross-API scenarios required by task book §3.5 are placed in `scenario.inc` and `scenario_chain.inc` of this directory (the latter contains chained invocation scenarios; SSgels itself is
the combined operator of "geqrf + ormqr + back substitution", and its test has already linked all five APIs; while the in-repo `tests/<op>`
corresponds one-to-one with `src/<op>`, and one extra directory without a home would break this convention):

| Scenario | Content |
|---|---|
| 1 | `geqrf + orgqr` reconstructing Q: verify `‖I − QᵀQ‖` and `‖Q·R − A‖` |
| 2 | `geqrf + ormqr` round trip: Qᵀ then Q, returning to the original matrix |
| 3 | The T semantics of Xlarft: the block formula `I − VTVᵀ` vs applying reflectors one by one (compared in double) |
| 4 | SSgels end to end (two kinds of criteria) |
| 5 | **Five APIs dispatched consecutively with no synchronization in between**, 3 shapes × 3 rounds, bitwise identical (it was suspected early on to hang, but it did not reproduce in testing; retained as a regression guard)|
| 6 | Non-default stream, and switching to another stream midway |
| 7 | Determinism: A / tau / info **all** compared bitwise, ×3 rounds |
