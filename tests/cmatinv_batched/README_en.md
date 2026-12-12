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
│   └── data                // Test data directory
│       ├── gen_data.py     // Test data generation script
│       └── verify_result.py // Result verification script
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
  > **Determinism**: `gen_data.py` fixes `np.random.seed(42)` — the artifacts are byte-by-byte reproducible.

The execution result is as follows, indicating the accuracy comparison succeeds.
  ```bash


[Success] Case accuracy verification passed.
  ```

> **Running prerequisite**: running the test binary directly must be executed in the **repository root directory** (the binary reads data with relative paths such as `./test/<op>/data/...`).

> **Accuracy verdict convention**: `verify_result.py` uses `error_tol = 1e-4` as the criterion (A·A⁻¹ is compared element by element with the identity matrix, and a proportion of erroneous elements ≤ 0.01% is judged as passing (that is, error_tol = 1e-4, one in ten thousand)). It is judged as failed directly when the inverse matrix of any batch is all zero.

Before running directly, the data needs to be regenerated (parameters consistent with the test):
```bash
python3 tests/cmatinv_batched/data/gen_data.py 3 2   # Parameters: n, batchSize
./build/test/cmatinv_batched/cmatinv_batched_test 0 3 2
python3 tests/cmatinv_batched/data/verify_result.py 3 2
```
