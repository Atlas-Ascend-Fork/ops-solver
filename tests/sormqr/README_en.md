## Sormqr Operator Implementation

## Overview

Solver Sormqr operator implementation (`aclsolverSormqr / aclsolverSormqr_bufferSize`). Left-multiplies or right-multiplies the op(Q) obtained by Sgeqrf onto matrix C (without explicitly constructing Q).

## Supported Products

- Ascend 950PR / Ascend 950DT

## Directory Structure Introduction

```
├── sormqr
│   ├── CMakeLists.txt       // Build project file
│   ├── README.md            // Description document (this file)
│   ├── sormqr_test.cpp      // Operator invocation sample and self-test
│   ├── st                   // Declared smoke cases: cases.json + golden.py
│   ├── ut                   // Host verdict regressions
│   └── assets
│       ├── cases            // Sweep/perf shape lists (189 and 46 cases)
│       └── data             // Generated declared inputs/outputs, not committed
```

## Operator Description

- Operator function:
    $$C \leftarrow \mathrm{op}(Q) \cdot C \;(\text{side} = \mathrm{LEFT}), \qquad C \leftarrow C \cdot \mathrm{op}(Q) \;(\text{side} = \mathrm{RIGHT})$$
    When `trans = N`, $\mathrm{op}(Q) = Q$; when `trans = T` or `C`, $\mathrm{op}(Q) = Q^{T}$ (both are equivalent for real numbers).

- Operator specification:

    | Input/Output | name | shape | data type | Description |
    |---|---|---|---|---|
    | Input | side | [1] | aclsolverSideMode_t | LEFT / RIGHT |
    | Input | trans | [1] | aclsolverOperation_t | N / T / C |
    | Input | m, n | [1] | int | The numbers of rows and columns of C, both >= 0 |
    | Input | k | [1] | int | Number of reflectors, 0 <= k <= nq (nq = side==LEFT ? m : n) |
    | Input | A | [lda, k] | FLOAT32 | Column-major ND, the output of Sgeqrf; lda >= max(1, nq) |
    | Input | tau | [k] | FLOAT32 | Reflector coefficients |
    | Input/output | C | [ldc, n] | FLOAT32 | Column-major ND, updated in place; ldc >= max(1, m) |
    | Input | work / lwork | [lwork] | FLOAT32 | Device workspace, in the unit of the number of elements |
    | Output | devInfo | [1] | INT32 | 0 for success; -i for the i-th invalid parameter |

    Kernel function name: `sormqr_mix_kernel`

- Operator constraints: the upper limit of nq is 4096; when `k = 0`, op(Q) = I, and C is returned unchanged.

- Invocation implementation: the Host side performs parameter validation and workspace layout, and dispatches the kernel function using the kernel invocation syntax `<<<>>>`.

## Accuracy Criterion

The accuracy criterion is taken from task book §3.2.1-3 (LAPACK **SQRT03**) and declared as `ormqr_backward_residual`: `ratio = ‖op2 − op1‖₁ / (nq·‖C‖₁·ε)`, with the threshold `max(5·ratio_cpu, 0.1)`. Here op1 is the output of this API, and op2 is the **Device reference path** — the same `(v,tau)` generates explicit `nq×nq` Q through `aclsolverSorgqr` before matrix multiplication in the storage dtype. CPU org2r is used only for `ratio_cpu` and must not replace Device Q.

| Configuration key | Default |
|---|---|
| `eps` | `2^-24` |
| `multiply_factor` | `5` |
| `multiply_floor` | `0.1` |

Non-finite op1, tau, Householder factors or Device Q is a hard failure. `side=L/R` and `trans=N/T/C` retain the original SQRT03 semantics.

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
bash build.sh --ops=sormqr --soc=Ascend950PR_9579 --run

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

The declared smoke cases in `st/cases.json` and `st/golden.py` cover L/N, L/T, R/N, R/T and L/C, plus one `smoke=false` full-run case. Both `build.sh --run` and CI generate `tests/sormqr/assets/data/` through the common runner, execute `--files` and apply `ormqr_backward_residual`; they then retain one no-argument basic execution for empty problems, `k=0`, invalid parameters and transpose-alias boundaries.

Run the declared suite manually from the repository root:

```bash
python3 tests/common/solver_smoke/runner.py --op sormqr --build build --soc ascend950
```

File-mode command and file contract:

```bash
./build/tests/sormqr/sormqr_test --files m n k side trans [device_id]
```

`side` is `L/R`, `trans` is `N/T/C`, and `1 <= k <= nq` (`nq=m` for `side=L`, otherwise `nq=n`).

| File | Shape and layout | Description |
|---|---|---|
| `assets/data/input/A_gm.bin` | `nq×k`, float32 row-major | Compact Householder factors |
| `assets/data/input/tau.bin` | `k`, float32 | Reflector coefficients |
| `assets/data/input/C_gm.bin` | `m×n`, float32 row-major | Original matrix C |
| `assets/data/output/C_gm.bin` | `m×n`, float32 row-major | Tested op1 |
| `assets/data/output/Q_gm.bin` | `nq×nq`, float32 row-major | Explicit Q generated by Device sorgqr in the same binary, used only for op2 |
| `assets/data/output/tau.bin` | `k`, float32 | Unchanged tau read by the common runner |

File mode accepts positive shapes only; boundaries such as `k=0` remain covered by basic mode. `st/golden.py` generates seeded valid Householder factors and C, with no golden reference file.

### 5. Complete self-test

Execute the following commands from the repository root directory.

```bash
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd build/tests/sormqr
./sormqr_test                                       # Functions + parameter validation + 12 shapes x 6 (side,trans) combinations
./sormqr_test sweep     ../../../tests/sormqr/assets/cases/sormqr_cases.txt 32 0     # Full 189 accuracy cases
./sormqr_test perfsweep ../../../tests/sormqr/assets/cases/sormqr_cases.txt          # Full performance, 189 cases
./sormqr_test sweep     ../../../tests/sormqr/assets/cases/sormqr_cases_pow2.txt 32 0    # 46 cases of 2^k and 2^k-1 shapes
./sormqr_test sweep     ../../../tests/sormqr/assets/cases/sormqr_cases_pow2.txt 32 8    # The same as above, padding +8
./sormqr_test sweep     ../../../tests/sormqr/assets/cases/sormqr_cases_pow2.txt 32 32   # The same as above, padding +32
./sormqr_test floor                                 # Launch floor breakdown (empty synchronization / memsetAsync / single invocation)
./sormqr_test chain 512 512                         # Consecutive dispatch probe (no synchronization in between vs synchronization in between, bitwise comparison)
# The chain parameters are m (number of rows) and n (number of columns) in order
```
