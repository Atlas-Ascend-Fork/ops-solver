## Sgeqrf Operator Implementation

## Overview

Solver Sgeqrf operator implementation (`aclsolverSgeqrf / aclsolverSgeqrf_bufferSize`). Performs QR factorization (Householder form) on a single-precision real matrix.

## Supported Products

- Ascend 950PR / Ascend 950DT

## Directory Structure Introduction

```
├── sgeqrf
│   ├── CMakeLists.txt       // Build project file
│   ├── README.md            // Description document (this file)
│   ├── sgeqrf_test.cpp      // Operator invocation sample and self-test
│   ├── st                   // Declared smoke cases: cases.json + golden.py
│   ├── ut                   // Host verdict regressions
│   └── assets
│       ├── cases            // Sweep/perf shape lists (174, 50 and 30 padding cases)
│       └── data             // Generated declared inputs/outputs, not committed
```

## Operator Description

- Operator function:
    $$A = Q \cdot R$$
    where $A$ is an $m \times n$ real matrix, $Q$ is an $m \times m$ orthogonal matrix, and $R$ is an $m \times n$ upper trapezoidal matrix (upper triangular matrix when $m=n$).
    Upon return, the elements of $A$ whose row index is not greater than the column index store $R$, the area below the diagonal stores the Householder vectors, and `TAU` stores the coefficients of each reflector; when $m<n$, all columns after column $m$ belong to $R$.

- Operator specification:

    | Input/Output | name | shape | data type | Description |
    |---|---|---|---|---|
    | Input | m | [1] | int | Number of rows of A, m >= 0 |
    | Input | n | [1] | int | Number of columns of A, n >= 0 |
    | Input/output | A | [lda, n] | FLOAT32 | Column-major ND; upon return, the area where the row index is not greater than the column index is R, and the area below the diagonal is V |
    | Input | lda | [1] | int | The leading dimension of A, lda >= max(1, m) |
    | Output | TAU | [min(m,n)] | FLOAT32 | The coefficients of each Householder reflector |
    | Input | Workspace / Lwork | [Lwork] | FLOAT32 | Device workspace, in the unit of the **number of elements**, queried by _bufferSize |
    | Output | devInfo | [1] | INT32 | 0 for success; -i for the i-th invalid parameter (not counting handle) |

    Kernel function name: `sgeqrf_mix_kernel`

- Operator constraints: the m upper limit of the main entry is 8192 (the UB budget of the kernel, and `ACLSOLVER_STATUS_NOT_SUPPORTED` is returned when exceeded); n only needs to satisfy n >= 0, with no additional fixed upper limit of 8192, and the actually usable value is limited by the workspace query return value and device memory; `lda` can be greater than m (a compact layout is not required).

- Invocation implementation: the Host side performs parameter validation and workspace layout, and dispatches the kernel function using the kernel invocation syntax `<<<>>>`.

## Accuracy Criterion

The accuracy criterion is taken from task book §3.2.1-1 (LAPACK **SQRT01**) and declared as `qr_residual`: `ratio = ‖R − Qᵀ·A‖₁ / (m·‖A‖₁·ε)`, with the threshold `max(5·ratio_cpu, 0.1)` and no cap. `ratio_cpu` is measured by the CPU fp32 reference chain for the same case and formula.

| Configuration key | Default |
|---|---|
| `eps` | `2^-24` |
| `dqrt01_factor` | `5` |
| `dqrt01_floor` | `0.1` |
| `dqrt01_cap` | `null` (no upper bound) |

The real branch keeps only the SQRT01 gate and does not add the complex QR reconstruction or orthogonality gates. Non-finite compact factors or tau values are hard failures.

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
bash build.sh --ops=sgeqrf --soc=Ascend950PR_9579 --run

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

### 4. Official file sample

The declared smoke cases in `st/cases.json` and `st/golden.py` cover square, tall, wide and zero-column matrices, plus two `smoke=false` full-run cases. Both `build.sh --run` and CI generate `tests/sgeqrf/assets/data/` through the common runner, execute `--files` and apply `qr_residual`; they then retain one no-argument basic execution for empty problems, invalid parameters and tiny-shape boundaries.

Run the declared suite manually from the repository root:

```bash
python3 tests/common/solver_smoke/runner.py --op sgeqrf --build build --soc ascend950
```

File-mode command and file contract:

```bash
./build/tests/sgeqrf/sgeqrf_test --files m n [device_id]
```

| File | Shape and layout | Description |
|---|---|---|
| `assets/data/input/A_gm.bin` | `m×n`, float32 row-major | Original A, converted to packed column-major by the test program |
| `assets/data/output/R_gm.bin` | `m×n`, float32 row-major | Compact QR factors containing upper-trapezoidal R and Householder vectors |
| `assets/data/output/tau.bin` | `min(m,n)`, float32 | Reflector coefficients |

File mode accepts positive shapes only; `m=0`, `n=0` and empty tau remain covered by basic mode. `st/golden.py` generates deterministic seeded inputs and no golden reference file.

### 5. Complete self-test

Execute the following commands from the repository root directory.

```bash
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd build/tests/sgeqrf
./sgeqrf_test                                       # Functions + parameter validation + 24 shapes (including m<n)
./sgeqrf_test sweep     ../../../tests/sgeqrf/assets/cases/sgeqrf_cases.txt 48 0   # Full 174 accuracy cases
./sgeqrf_test perfsweep ../../../tests/sgeqrf/assets/cases/sgeqrf_cases.txt 0      # Full performance, 174 cases
./sgeqrf_test sweep     ../../../tests/sgeqrf/assets/cases/sgeqrf_cases_pow2.txt 48 0     # 50 cases of 2^k and 2^k-1 shapes
./sgeqrf_test sweep     ../../../tests/sgeqrf/assets/cases/sgeqrf_cases_subset.txt 48 8   # padding +8
./sgeqrf_test sweep     ../../../tests/sgeqrf/assets/cases/sgeqrf_cases_subset.txt 48 32  # padding +32
./sgeqrf_test perf 1024 1024 1024 25            # Single-shape timing
# The perf parameters are m (number of rows), n (number of columns), lda (leading dimension), and iters (number of iterations) in order
```
