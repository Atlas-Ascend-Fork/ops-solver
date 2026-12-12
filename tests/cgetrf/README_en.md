## Cgetrf Operator Implementation

## Overview

Solver Cgetrf operator implementation.

## Supported Products

- Ascend 950PR / Ascend 950DT

This test drives the new `aclsolverStatus_t` API (including the `aclsolverCgetrf_bufferSize` workspace query) through `tests/utils/complex_solver_test.h`, and is registered in the build only on ascend950. For the API contract, see [Cgetrf](../../docs/en/cgetrf.md).

## Directory Structure Introduction

```
├── cgetrf
│   ├── CMakeLists.txt      // Build project file
│   ├── README.md           // Description document
│   ├── cgetrf_test.cpp     // Operator invocation sample
│   └── data                // Test data directory
│       ├── gen_data.py     // Test data generation script
│       └── verify_result.py // Result verification script
```

## Operator Description

- Operator function:
    The Cgetrf operator performs LU factorization on a complex matrix, and the corresponding mathematical expression is:
    $$P \cdot A = L \cdot U$$
    where $A$ is a complex matrix of order $m \times n$, $P$ is a permutation matrix, $L$ is a unit lower triangular matrix, and $U$ is an upper triangular matrix.

- Operator specification:
    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">Cgetrf</td>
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
        <td align="center">m</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Number of rows of matrix A</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Number of columns of matrix A</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[m, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">Input matrix A, column-major order (Device memory)</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The offset between two adjacent elements in the same column of A (leading dimension), which must satisfy lda &gt;= max(1, m), with column-tail padding supported</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">Operator Output</td>
        <td align="center">A</td>
        <td align="center">[m, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">The output L and U matrices, with L and U stored merged in A</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">ipiv</td>
        <td align="center">[min(m,n)]</td>
        <td align="center">INT32</td>
        <td align="left">Pivot information of the permutation matrix</td>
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
        <td colspan="5" align="center">cgetrf_kernel</td>
    </tr>
    </table>


- Operator constraints:
  - The valid range of m is [0, 4096], and the valid range of n is [0, 8192] (consistent with the current convention of docs/en/cgetrf.md and the InvalidShape of src/cgetrf/cgetrf_host.cpp); empty problems with m=0 or n=0 return successfully and write devInfo=0.
  - lda >= max(1, m), with valid padding supported (the leading-dimension gap is retained, and a contiguous layout is not required).
  - A, Workspace, devIpiv, and devInfo are all Device memory; devIpiv can be nullptr (no pivoting), and when non-null, min(m, n) 1-based row swap indices are returned.
  - devInfo of 0 indicates success, -i indicates that the i-th parameter other than handle is invalid, and a positive value indicates the first exactly zero pivot position (1-based).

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
  bash build.sh --soc=ascend950 --ops=cgetrf --run # --ops=<operator name>, --run is an optional parameter and executes the test sample
  ```
  > **Accuracy verdict convention**: `verify_result.py` uses `error_tol = 1e-4` as the criterion (after LU reconstruction, elements are compared element by element with the reference; elements with relative error `ratio = |a−b|/|a| > eps (eps = 1e-3)` are counted as out of tolerance, and a proportion ≤ 0.01% is judged as passing (that is, error_tol = 1e-4, one in ten thousand); non-finite values are rejected directly).

> **Path resolution asymmetry note**: `gen_data.py` produces data based on the script directory (`__file__` relative), and `verify_result.py` reads based on cwd relative paths — `build.sh --run` executes from the repository root, so both ends locate correctly; when running `verify_result.py` in a single step, the repository root directory must be the cwd (the same prerequisite as the test binary).

> **Determinism**: `gen_data.py` fixes `np.random.seed(149)` — the artifacts are byte-by-byte reproducible (a prerequisite for CI stability and troubleshooting comparison); when modifying the generation logic, keep the seed unchanged or update the verification baseline in sync.

The execution result is as follows, indicating the accuracy comparison succeeds.
  ```bash
  [Success] Case accuracy verification passed.
  ```

> **Running prerequisite**: running the test binary directly must be executed in the **repository root directory** (the binary reads data with relative paths such as `./test/<op>/data/...`).

Before running directly, the data needs to be regenerated (parameters consistent with the test):

```bash
python3 tests/cgetrf/data/gen_data.py 32 32
./build/test/cgetrf/cgetrf_test 0 32 32
python3 tests/cgetrf/data/verify_result.py 32 32
```
