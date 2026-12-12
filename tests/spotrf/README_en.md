## Spotrf Operator Implementation

## Overview

Solver Spotrf operator implementation.

## Supported Products

- Atlas A3 training products/Atlas A3 inference products
- Atlas A2 training products/Atlas A2 inference products

## Directory Structure Introduction

```
├── spotrf
│   ├── CMakeLists.txt      // Build project file
│   ├── README.md           // Description document
│   ├── spotrf_test.cpp     // Operator invocation sample
│   └── data                // Test data directory
│       ├── gen_data.py     // Test data generation script
│       └── verify_result.py // Result verification script
```

## Operator Description

- Operator function:
    The Spotrf operator performs Cholesky factorization on a real matrix, and the corresponding mathematical expression is:
    $$A = L \cdot L^T$$
    where $A$ is a real symmetric positive definite matrix of order $n \times n$, $L$ is a lower triangular matrix with positive diagonal elements, and $L^T$ is an upper triangular matrix.
    When `uplo='L'`, the factorization result $L$ is stored in the lower triangle of A; when `uplo='U'`, the factorization is per $A = U^T \cdot U$ ($U = L^T$), and the factorization result $U$ is stored in the upper triangle of A.

- Operator specification:
    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">Spotrf</td>
    </tr>
    <tr>
        <td rowspan="5" align="center">Operator Input</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="left">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">The numbers of columns and rows of matrix A</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">FLOAT32</td>
        <td align="left">Input matrix A, row-major order</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">The memory address offset between left-right adjacent elements of A (the current constraint is N)</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">Operator Output</td>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">FLOAT32</td>
        <td align="left">Outputs the factorization result: when uplo='L', it is the lower triangular matrix L stored in the lower triangle of A; when uplo='U', it is the upper triangular matrix U (that is, $L^T$) stored in the upper triangle of A</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Factorization result information</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">Kernel Function Name</td>
        <td colspan="5" align="center">spotrf_kernel</td>
    </tr>
    </table>


- Operator constraints:
    - The input matrix A must be a symmetric positive definite (SPD) square matrix, and currently only the FLOAT32 data type is supported; m == n (Cholesky requires a square matrix, and m≠n returns ACL_ERROR_INVALID_PARAM).
    - The value range of n is [1, 8192].
    - uplo supports only 'U' (A = UᵀU) and 'L' (A = LLᵀ), and other values return ACL_ERROR_INVALID_PARAM.
    - lda >= n and lda <= 16384 (the kernel carries the row gap with a uint16_t byte count); only the triangle specified by uplo is read and written, and the other triangle and padding remain unchanged.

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
  bash build.sh --soc=ascend910b --ops=spotrf --run # Replace --soc by the actual device model: ascend910b for Atlas A2, and ascend910_93 for Atlas A3; --run is optional and executes the test sample
  ```
  To manually test other square matrix sizes or the upper triangle mode, specify the same size during generation and verification, and make the verification mode consistent with the `uplo` parameter of the program. For example:
  ```bash
  python3 tests/spotrf/data/gen_data.py --n 7
  ./build/test/spotrf/spotrf_test 0 7 7 U
  python3 tests/spotrf/data/verify_result.py --n 7 --uplo U
  ```
  > **Running prerequisite**: the test binary reads and writes data files with relative paths such as `./test/<op>/data/...`, so it must be executed in the **repository root directory** (both `gen_data.py` and `verify_result.py` locate data based on the script directory; what needs to be executed in the repository root directory is the test binary).

> **Accuracy verdict convention**: `verify_result.py` uses the reconstruction residual 1-norm normalized by `n·‖A‖₁·eps32` as the criterion (`‖L·Lᵀ − A‖₁ / (n·‖A‖₁·eps32) ≤ 16`, the backward error bound of LAPACK potrf; with additional positive diagonal and finite value triple checks).

> **Determinism**: `gen_data.py` fixes `np.random.RandomState(42)` — the artifacts are byte-by-byte reproducible.

The execution result is as follows, indicating the accuracy comparison succeeds.
  ```bash
  [Success] Cholesky reconstruction matches the input
  ```
