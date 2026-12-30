## CmatinvBatched Operator Implementation

## Overview

Solver CmatinvBatched operator implementation.

## Supported Products

- Ascend 950PR / Ascend 950DT

This test drives the new `aclsolverStatus_t` API through `tests/utils/complex_solver_test.h`, and is registered in the build only on ascend950. For the API contract, see [CmatinvBatched](../../docs/en/cmatinv_batched.md).

## Directory Structure Introduction

```
├── cmatinv_batched
│   ├── CMakeLists.txt      // Build project file
│   ├── README.md           // Description document
│   ├── cmatinv_batched_test.cpp       // Operator invocation sample
│   ├── st                  // Declared smoke suite (tests/common/solver_smoke)
│   │   ├── cases.json      // Case and accuracy verdict declarations
│   │   └── golden.py       // CPU-side data construction (reproduces the legacy gen_data)
│   └── ut                  // Host-side pure-logic unit tests
│       └── test_host_cmatinv_batched_pivot.py // NormalizePivot extreme pivot anti-NaN regression UT
```

## Operator Description

- Operator function:
    The CmatinvBatched operator computes the inverse matrices of batched complex matrices, and the corresponding mathematical expression is:
    $$A^{-1}A = I$$
    where $A$ is a non-singular complex square matrix of order $n \times n$, and $I$ is the identity matrix of order $n$.


- Operator specification:
    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">CmatinvBatched</td>
    </tr>
    <tr>
        <td rowspan="7" align="center">Operator Input</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="left">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Number of rows of a single matrix A</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[batchSize, n, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">The matrix A in the formula, column-major order (Device memory)</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The offset between two adjacent elements in the same column of A (leading dimension), which must satisfy lda &gt;= max(1, n), with padding supported</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">lda_inv</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The offset between two adjacent elements in the same column of the output inverse matrix (leading dimension), which must satisfy lda_inv &gt;= max(1, n)</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[batchSize, 1]</td>
        <td align="center">INT32</td>
        <td align="left">The inversion result information of each batch matrix</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">batchSize</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The number of matrices in the complex matrix inversion</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">Operator Output</td>
        <td align="center">Ainv</td>
        <td align="center">[batchSize, n, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">The output inverse matrices</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">Kernel Function Name</td>
        <td colspan="5" align="center">cmatinv_batched_kernel</td>
    </tr>
    </table>


- Operator constraints:
  - The valid range of the input n is [0, 32], and the valid range of batchSize is [0, 10000000] (the current convention of docs/en/cmatinv_batched.md and the InvalidShape of src/cmatinv_batched/cmatinv_batched_host.cpp).
  - lda >= max(1, n) and lda_inv >= max(1, n), both with valid padding supported (a contiguous layout is not required).
  - A/Ainv/info are all Device memory: both the outer pointer array and each matrix are on the Device.
  - info writes the status per batch (not "not enabled"): 0 indicates success, a negative value indicates an invalid parameter, and a positive value indicates that the matrix is singular.
  - n > 32 no longer forwards to aclsolverCgetriBatched (the current implementation supports only n <= 32); for larger scales, use aclsolverCgetriBatched to invert after factorization by aclsolverCgetrf.

- Invocation implementation
    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Build and Run

Execute the following steps in the root directory of this sample to compile and execute the operator.
- Configure environment variables
  Select the corresponding command for configuring environment variables based on the installation method of the CANN development kit package in the current environment.
  - Default path, CANN package installed by the root user
    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    ```

  - Default path, CANN package installed by a non-root user
    ```bash
    source $HOME/Ascend/cann/set_env.sh
    ```

  - Specified path install_path, CANN package installed
    ```bash
    source ${install_path}/cann/set_env.sh
    ```

- Sample execution
  ```bash
  bash build.sh --soc=ascend950 --ops=cmatinv_batched --run # --ops=<operator name>, --run is an optional parameter and executes the test sample
  ```
  > **How it runs**: the smoke cases have moved into the declared framework (`st/cases.json` + `st/golden.py`); `build.sh --run` now generates the data (`tests/cmatinv_batched/assets/data/`), executes and verifies through `tests/common/solver_smoke/runner.py`. Manual invocation:
  >
  > ```bash
  > python3 tests/common/solver_smoke/runner.py --op cmatinv_batched --build build --soc ascend950
  > ```
  >
  > The test binary reads and writes data through repository-root-relative paths such as `./tests/cmatinv_batched/assets/data/...`, so running it directly must happen in the **repository root directory**.

> **Accuracy verdict convention**: `st/cases.json` declares the backward gate `strategy: inverse_residual` — per batch the Device inverse is multiplied with the original input (accumulated in a widened dtype then cast back to complex64 so overflow still fails), compared elementwise against the identity matrix with `np.isclose(rtol=atol=5e-3)`, and the out-of-tolerance proportion of **each batch matrix** must stay within `mismatch_rate = 1e-4` (0.01%, one in ten thousand) to pass (the budget applies per matrix independently so a single wrong matrix cannot be diluted below the budget in large batches, #1245); a batch exceeding the budget fails the whole gate with the failing batch index reported. An all-zero inverse block in any batch, or non-finite inputs, outputs or products, fails outright and never counts against the mismatch budget. The verdict lives in `tests/common/solver_smoke/compare.py`.

> **Determinism**: `st/golden.py` fixes `np.random.RandomState(42)` and reproduces the batched diagonally-dominant construction of the legacy `gen_data.py` byte for byte (the seed-42 randn(batch, n, n) draws and the b/i nested rand() loop consume the stream in the same order); when changing the generation logic keep the seed stable or update the verification baseline together.

The execution result is as follows, indicating the accuracy comparison succeeds (one JSONL record per declared case, `"passed": true`).
  ```bash
  {"op": "cmatinv_batched", "case": "cmatinv_batched_3_2", "passed": true, ...}
  ```
