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
│   ├── sorgqr_test.cpp   // Operator invocation sample and self-test
│   └── data                 // Test data directory
│       ├── sorgqr_cases.txt      // 165 accuracy/performance cases (taken from the task package)
│       └── sorgqr_cases_pow2.txt // 44 cases of 2^k and 2^k-1 shapes (no GPU baseline, accuracy only)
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

The accuracy criterion is taken from task book §3.2.1-2 (LAPACK **SQRT02**): `ratio = ‖I − QᵀQ‖₁ / (m·ε)`, with the threshold `max(5·ratio_cpu, 1.5)`. The denominator is fixed to the **number of rows m**, and does not change with n.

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

> When `CATLASS_HOME` is not set, the build automatically obtains the CATLASS header files of the fixed commit (see the preceding table); only when `CATLASS_HOME` is explicitly set (it must contain `include/catlass`) will that directory be used instead.

### 4. Run

Execute the following commands from the repository root directory.

```bash
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd build/test/sorgqr
./sorgqr_test                                      # Functions + parameter validation + 14 shapes
./sorgqr_test sweep     data/sorgqr_cases.txt 48 0    # Full 165 accuracy cases (parameters: sampling column upper limit, extra padding)
./sorgqr_test perfsweep data/sorgqr_cases.txt 0       # Full performance, 165 cases
./sorgqr_test sweep     data/sorgqr_cases_pow2.txt 48 0   # 44 cases of 2^k and 2^k-1 shapes
./sorgqr_test sweep     data/sorgqr_cases_pow2.txt 48 8   # The same as above, padding +8
./sorgqr_test sweep     data/sorgqr_cases_pow2.txt 48 32  # The same as above, padding +32
```
