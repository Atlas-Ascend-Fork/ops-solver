## CgetriBatched Operator Implementation

## Overview

Solver CgetriBatched operator implementation.

## Supported Products

- Ascend 950PR / Ascend 950DT

This test drives the new `aclsolverStatus_t` API through `tests/utils/complex_solver_test.h`, and is registered in the build only on ascend950. For the API contract, see [CgetriBatched](../../docs/en/cgetri_batched.md).

## Directory Structure Introduction

```
├── cgetri_batched
│   ├── CMakeLists.txt      // Build project file
│   ├── README.md           // Description document
│   ├── cgetri_batched_test.cpp       // Operator invocation sample
│   └── data                // Test data directory
│       ├── gen_data.py     // Test data generation script
│       └── verify_result.py // Result verification script
```

## Operator Description

- Operator function:
    The CgetriBatched operator computes the inverse matrices of batched complex matrices, and the corresponding mathematical expression is:
    $$A^{-1}A = I$$
    where $A$ is a non-singular complex square matrix of order $n \times n$, and $I$ is the identity matrix of order $n$.


- Operator specification:
    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">CgetriBatched</td>
    </tr>
    <tr>
        <td rowspan="6" align="center">Operator Input</td>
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
        <td align="left">Host scalar, the matrix order, with the value range [0, 4096]</td>
        <td align="center">Host scalar</td>
    </tr>
    <tr>
        <td align="center">Aarray</td>
        <td align="center">[batchSize]</td>
        <td align="center">COMPLEX64*</td>
        <td align="left">Device pointer array; each element points to a column-major LU matrix, with the matrix column stride lda</td>
        <td align="center">Device pointer array</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Host scalar, the column stride of the input matrices, satisfying lda &gt;= max(1, n), with valid padding allowed</td>
        <td align="center">Host scalar</td>
    </tr>
    <tr>
        <td align="center">PivotArray</td>
        <td align="center">[batchSize * n]</td>
        <td align="center">INT32</td>
        <td align="left">A contiguous Device pivot array; the b-th matrix starts from PivotArray[b * n], and pivots are 1-based; nullptr indicates that all matrices are LU without pivoting</td>
        <td align="center">Device</td>
    </tr>
    <tr>
        <td align="center">batchSize</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Host scalar, the number of matrices, with the value range [0, 1000000]</td>
        <td align="center">Host scalar</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">Operator Output</td>
        <td align="center">Carray</td>
        <td align="center">[batchSize]</td>
        <td align="center">COMPLEX64*</td>
        <td align="left">Device pointer array; each element points to an independent column-major output matrix, with the matrix column stride ldc</td>
        <td align="center">Device pointer array</td>
    </tr>
    <tr>
        <td align="center">ldc</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Host scalar, the column stride of the output matrices, satisfying ldc &gt;= max(1, n), with valid padding allowed</td>
        <td align="center">Host scalar</td>
    </tr>
    <tr>
        <td align="center">infoArray</td>
        <td align="center">[batchSize]</td>
        <td align="center">INT32</td>
        <td align="left">Device status array: 0 indicates success, a positive value indicates the first exactly zero pivot position, and a negative value indicates an invalid parameter</td>
        <td align="center">Device</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">Kernel Function Name</td>
        <td colspan="5" align="center">cgetri_batched_kernel</td>
    </tr>
    </table>

- Operator constraints:
  - The valid range of the input n is [0, 4096], and the valid range of batchSize is [0, 1000000] (the current convention of docs/en/cgetri_batched.md and the InvalidShape of src/cgetri_batched/cgetri_batched_host.cpp).
  - When n=0 and batchSize>0, nullptr can be passed for Aarray, PivotArray, and Carray; the operator still requires a valid Device infoArray (at least batchSize INT32 values) and sets all slots to 0, and lda and ldc must still be at least 1.
  - lda >= max(1, n) and ldc >= max(1, n), both with valid padding supported (a contiguous layout is not required).
  - Aarray/PivotArray/Carray/infoArray are all Device memory: both the outer pointer array and each matrix are on the Device.
  - infoArray writes the status per batch (not "not enabled"): 0 indicates success, a negative value indicates an invalid parameter, and a positive value indicates the first exactly zero pivot position of that matrix.
  - Passing nullptr for PivotArray indicates that all matrices are LU without pivoting.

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
  bash build.sh --soc=ascend950 --ops=cgetri_batched --run # --ops=<operator name>, --run is an optional parameter and executes the test sample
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
python3 tests/cgetri_batched/data/gen_data.py 48 2   # Parameters: n, batchSize
./build/test/cgetri_batched/cgetri_batched_test 0 48 2
python3 tests/cgetri_batched/data/verify_result.py 48 2
```
