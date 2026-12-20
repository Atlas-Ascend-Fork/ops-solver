## Cgetri Operator Implementation

## Overview

Solver Cgetri operator implementation.

## Supported Products

- Ascend 950PR / Ascend 950DT

This test drives the new `aclsolverStatus_t` API through `tests/utils/complex_solver_test.h`, and is registered in the build only on ascend950. For the API contract, see [Cgetri](../../docs/en/cgetri.md).

## Directory Structure Introduction

```
├── cgetri
│   ├── CMakeLists.txt      // Build project file
│   ├── README.md           // Description document
│   ├── cgetri_test.cpp     // Operator invocation sample
│   ├── ut                  // Host regression guards (test_host_*.py)
│   └── st                  // Declared smoke suite (tests/common/solver_smoke)
│       ├── cases.json      // Case and accuracy verdict declarations
│       └── golden.py       // CPU-side data construction (reproduces the legacy gen_data)
```

## Operator Description

- Operator function:
    The Cgetri operator computes the inverse matrix of a complex matrix, and the corresponding mathematical expression is:
    $$A^{-1}A = I$$
    where $A$ is a non-singular complex square matrix of order $n \times n$, and $I$ is the identity matrix of order $n$.

- Operator specification:
    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">Cgetri</td>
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
        <td align="left">The numbers of rows and columns of matrix A</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">The input is the packed LU factors (column-major order) of the matrix to be inverted after factorization by aclsolverCgetrf; this operator consumes the factors and devIpiv to complete the inversion, and overwrites A with the inverse matrix in place upon return (consistent with docs/en/cgetri.md: invoke aclsolverCgetrf first when the input is a raw matrix)</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">devIpiv</td>
        <td align="center">[n]</td>
        <td align="center">INT32</td>
        <td align="left">The 1-based row swap indices output by aclsolverCgetrf, in Device memory; nullptr is used only for LU without pivoting; when the values are invalid (not within the corresponding row range), devInfo is set to -4 and ACLSOLVER_STATUS_INVALID_VALUE is returned</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">The memory address offset between two adjacent elements in the same column of A (leading dimension), which must satisfy lda >= max(1, n)</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Inversion result information</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="2" align="center">Operator Output</td>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">The output inverse matrix</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Inversion result information</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">Kernel Function Name</td>
        <td colspan="5" align="center">cgetri_kernel</td>
    </tr>
    </table>


- Operator constraints:
  - The valid range of n is [0, 4096] (the current convention of docs/en/cgetri.md and the InvalidShape of src/cgetri/cgetri_host.cpp).
  - lda >= max(1, n), with valid padding supported (a contiguous layout is not required).
  - A, Workspace, devIpiv, and devInfo are all Device memory; the input must be the LU factors output by aclsolverCgetrf, and devIpiv holds their 1-based pivots (nullptr indicates LU without pivoting).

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
  bash build.sh --soc=ascend950 --ops=cgetri --run # --ops=<operator name>, --run is an optional parameter and executes the test sample
  ```
  > **How it runs**: the smoke cases have moved into the declared framework (`st/cases.json` + `st/golden.py`); `build.sh --run` now generates the data (`tests/cgetri/assets/data/`), executes and verifies through `tests/common/solver_smoke/runner.py`. Manual invocation:
  >
  > ```bash
  > python3 tests/common/solver_smoke/runner.py --op cgetri --build build --soc ascend950
  > ```
  >
  > The test binary reads and writes data through repository-root-relative paths such as `./tests/cgetri/assets/data/...`, so running it directly must happen in the **repository root directory**.

> **Accuracy verdict convention**: `st/cases.json` declares the backward gate `strategy: inverse_residual` — the Device inverse is multiplied with the original input (accumulated in a widened dtype then cast back to complex64 so overflow still fails), compared elementwise against the identity matrix with `np.isclose(rtol=atol=5e-3)`, and a proportion of out-of-tolerance elements ≤ `mismatch_rate = 1e-4` (0.01%) is judged as passing; non-finite inputs, outputs or products are rejected outright. The verdict lives in `tests/common/solver_smoke/compare.py` and keeps the same thresholds as the legacy `verify_utils.verify_inverse` (RELATIVE_TOL=ABSOLUTE_TOL=5e-3, ERROR_TOL=1e-4) — the migration does not change strictness.

> **Determinism**: `st/golden.py` fixes `np.random.RandomState(42)` and reproduces the diagonally-dominant complex matrix construction of the legacy `gen_data.py` byte for byte (the seed-42 randn draws, the shuffle and the n `rand` draws consume the stream in the same order); when changing the generation logic keep the seed stable or update the verification baseline together.

The execution result is as follows, indicating the accuracy comparison succeeds (one JSONL record per declared case, `"passed": true`).
  ```bash
  {"op": "cgetri", "case": "cgetri_32", "passed": true, ...}
  ```
