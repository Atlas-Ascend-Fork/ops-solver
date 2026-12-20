## Xlarft Operator Implementation

## Overview

Solver Xlarft operator implementation (`aclsolverXlarft / aclsolverXlarft_bufferSize`). Constructs the triangular factor T of a block reflector from k Householder reflectors.

## Supported Products

- Ascend 950PR / Ascend 950DT

## Directory Structure Introduction

```
├── xlarft
│   ├── CMakeLists.txt       // Build project file
│   ├── README.md            // Description document (this file)
│   ├── xlarft_test.cpp   // Operator invocation sample and self-test
│   ├── ut                   // Host regression guards (test_host_*.py)
│   └── data                 // Test data directory
│       └── README.md          // Description: the task package has no xlarft directory (no cases.json / bench_result.json),
│                             //       shapes are listed by the test itself, and performance only records absolute durations
```

## Operator Description

- Operator function:
    $$H_1 H_2 \cdots H_k = I - V T V^{T} \;(\text{direct} = \mathrm{FORWARD}),\qquad H_k \cdots H_1 = I - V T V^{T} \;(\text{BACKWARD})$$
    With FORWARD, $T$ is upper triangular, and with BACKWARD it is lower triangular; **only the referenced half of the triangle is written**, and the other half is left untouched (aligned with LAPACK slarft).

- Operator specification:

    | Input/Output | name | shape | data type | Description |
    |---|---|---|---|---|
    | Input | params | [1] | aclsolverParams_t | Must be nullptr (this implementation does not provide a params object) |
    | Input | direct | [1] | aclsolverDirectMode_t | FORWARD / BACKWARD |
    | Input | storev | [1] | aclsolverStorevMode_t | Only COLUMNWISE, and other values report an error |
    | Input | n, k | [1] | int64_t | The order of the block reflector and the number of reflectors, n >= k >= 0 |
    | Input | V | [ldv, k] | FLOAT32 | Column-major ND, with implicit diagonal 1; ldv >= max(1, n) |
    | Input | tau | [k] | FLOAT32 | Reflector coefficients |
    | Output | T | [ldt, k] | FLOAT32 | Column-major ND, the k x k triangular factor; ldt >= max(1, k) |
    | Input | dataTypeV / Tau / T / computeType | [1] | aclsolverDataType_t | All four must be `ACLSOLVER_R_32F`, otherwise `ACLSOLVER_STATUS_NOT_SUPPORTED` is returned |
    | Input | bufferOnDevice / Host + byte counts | - | void*/size_t | The workspace is counted in **bytes**, with two query values for device and host; the host side is always 0 |

    Kernel function name: `xlarft_mix_kernel`

- Operator constraints: the upper limit of n is 4096, and the upper limit of k is 256 (`k ∈ [1, min(n,256)]` of task book §2.6); **this API has no devInfo**, and parameter errors are reported only through the return code.

- Invocation implementation: the Host side performs parameter validation and workspace layout, and dispatches the kernel function using the kernel invocation syntax `<<<>>>`.

## Accuracy Criterion

⚠ Task book §3.2.1 **does not provide the accuracy criterion for Xlarft**, and the criterion of this test is self-defined, with the convention written at the head of `xlarft_test.cpp`: compare element by element against an equivalent float64 implementation of LAPACK slarft, `ratio = err / (k·max(1, max|T_ref|)·ε)`, with the threshold `max(5·ratio_cpu, 1.0)`; two structural requirements also enter the criterion — the referenced triangle must be fully written, and the other half must be left untouched (T is poisoned with −7 beforehand for checking).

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
bash build.sh --ops=xlarft --soc=Ascend950PR_9579 --run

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
cd build/tests/xlarft
./xlarft_test        # 1 aggregated parameter validation (containing 23 checks) + 3 empty problems + 33 shapes x FORWARD/BACKWARD (70 cases in total)
./xlarft_test perf   # Absolute durations (the task book provides no GPU baseline, **no compliance verdict**), including the two P-08 / P-09 cases
```
