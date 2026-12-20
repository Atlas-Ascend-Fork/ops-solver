## Sorgqr Operator Implementation

## Overview

Solver Sorgqr operator implementation (`aclsolverSorgqr / aclsolverSorgqr_bufferSize`). Generates the first n columns of the explicit orthogonal matrix Q from the Householder representation output by Sgeqrf.

## Supported Products

- Ascend 950PR / Ascend 950DT

## Directory Structure Introduction

```
├── sorgqr
│   ├── CMakeLists.txt       // Build project file
│   ├── README.md            // Description document (this file)
│   ├── sorgqr_test.cpp      // Operator invocation sample and self-test
│   ├── st                   // Declared smoke cases: cases.json + golden.py
│   ├── ut                   // Host regression guards (test_host_*.py)
│   └── assets
│       ├── cases            // Sweep/perf shape lists (165 and 44 cases)
│       └── data             // Generated declared inputs/outputs, not committed
```

## Operator Description

- Operator function:
    $$Q = H_1 H_2 \cdots H_k, \quad H_i = I - \tau_i v_i v_i^{T}$$
    Outputs the first $n$ columns of $Q$, overwriting $A$ in place.

- Operator specification:

    | Input/Output | name | shape | data type | Description |
    |---|---|---|---|---|
    | Input | m | [1] | int | Number of rows of Q, m >= 0 |
    | Input | n | [1] | int | Number of columns of Q, 0 <= n <= m |
    | Input | k | [1] | int | Number of reflectors, 0 <= k <= n |
    | Input/output | A | [lda, n] | FLOAT32 | Column-major ND; the input is the output of Sgeqrf, and is overwritten by Q upon return |
    | Input | lda | [1] | int | lda >= max(1, m) |
    | Input | tau | [k] | FLOAT32 | The reflector coefficients output by Sgeqrf |
    | Input | work / lwork | [lwork] | FLOAT32 | Device workspace, in the unit of the number of elements |
    | Output | devInfo | [1] | INT32 | 0 for success; -i for the i-th invalid parameter |

    Kernel function name: `sorgqr_mix_kernel`

- Operator constraints: the upper limit of m is 4096; **k = 0 is not an empty problem** — in that case, Q is the first n columns of the identity matrix, and must still be actually written (aligned with LAPACK dorgqr).

- Invocation implementation: the Host side performs parameter validation and workspace layout, and dispatches the kernel function using the kernel invocation syntax `<<<>>>`.

## Accuracy Criterion

The accuracy criterion is taken from task book §3.2.1-2 (LAPACK **SQRT02**) and declared as `q_unitary_residual`: `ratio = ‖I − QᵀQ‖₁ / (m·ε)`, with the threshold `max(5·ratio_cpu, 1.5)`. The denominator is fixed to the **number of rows m**, and does not change with n.

| Configuration key | Default |
|---|---|
| `eps` | `2^-24` |
| `unitary_factor` | `5` |
| `unitary_floor` | `1.5` |

`k<n` is valid: only the first k reflectors are consumed and the remaining columns are completed with identity columns by org2r. Non-finite Q or a tau length above `min(m,n)` is a hard failure.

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
bash build.sh --ops=sorgqr --soc=Ascend950PR_9579 --run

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

The declared smoke cases in `st/cases.json` and `st/golden.py` cover square, tall, full-reflector and two `k<n` shapes, plus two `smoke=false` full-run cases. Both `build.sh --run` and CI generate `tests/sorgqr/assets/data/` through the common runner, execute `--files` and apply `q_unitary_residual`; they then retain one no-argument basic execution for empty problems, `k=0`, invalid parameters and tiny shapes.

Run the declared suite manually from the repository root:

```bash
python3 tests/common/solver_smoke/runner.py --op sorgqr --build build --soc ascend950
```

File-mode command and file contract:

```bash
./build/tests/sorgqr/sorgqr_test --files m n k [device_id]
```

Arguments must satisfy `1 <= k <= n <= m`. `k=0` remains covered by basic mode and is not part of file mode.

| File | Shape and layout | Description |
|---|---|---|
| `assets/data/input/A_gm.bin` | `m×n`, float32 row-major | Compact Householder factors generated by CPU geqrf |
| `assets/data/input/tau.bin` | `k`, float32 | First k reflector coefficients |
| `assets/data/output/Q_gm.bin` | `m×n`, float32 row-major | Explicit Q generated on Device |
| `assets/data/output/tau.bin` | `k`, float32 | Unchanged tau read by the common runner |

`st/golden.py` performs seeded CPU geqrf to produce valid `(v,tau)` inputs and no golden reference file.

### 5. Complete self-test

Execute the following commands from the repository root directory.

```bash
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd build/tests/sorgqr
./sorgqr_test                                      # Functions + parameter validation + 14 shapes
./sorgqr_test sweep     ../../../tests/sorgqr/assets/cases/sorgqr_cases.txt 48 0    # Full 165 accuracy cases
./sorgqr_test perfsweep ../../../tests/sorgqr/assets/cases/sorgqr_cases.txt 0       # Full performance, 165 cases
./sorgqr_test sweep     ../../../tests/sorgqr/assets/cases/sorgqr_cases_pow2.txt 48 0   # 44 cases of 2^k and 2^k-1 shapes
./sorgqr_test sweep     ../../../tests/sorgqr/assets/cases/sorgqr_cases_pow2.txt 48 8   # The same as above, padding +8
./sorgqr_test sweep     ../../../tests/sorgqr/assets/cases/sorgqr_cases_pow2.txt 48 32  # The same as above, padding +32
```
