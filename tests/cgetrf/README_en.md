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
│   ├── cgetrf_lapack_test.cpp // Conformance test against the LAPACK xGETRF (GoogleTest)
│   ├── ut                  // Host regression guards (test_host_*.py)
│   └── st                  // Declared smoke suite (tests/common/solver_smoke)
│       ├── cases.json      // Case and accuracy verdict declarations
│       └── golden.py       // CPU-side data construction (reproduces the legacy gen_data)
```

`cgetrf_lapack_test` takes the `xGETRF` routines of the system LAPACK as its reference and checks `info`, the pivot range and the normalized residual of the device results. It needs the system LAPACK and GoogleTest (installed by `install_deps.sh` in the repository root), and `build.sh --run` and the CI smoke tests run it automatically; exit code 0 means it passed. The cases are defined in `tests/utils/getrf_lapack_test.h`.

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

  > **Running mode**: the smoke cases have been migrated to the declared framework (`st/cases.json` + `st/golden.py`); `build.sh --run` goes through `tests/common/solver_smoke/runner.py` to generate data (`tests/cgetrf/assets/data/`), execute and judge. Manual run:
  >
  > ```bash
  > python3 tests/common/solver_smoke/runner.py --op cgetrf --build build --soc ascend950
  > ```
  >
  > The test binary reads and writes data files through repository-root relative paths `./tests/cgetrf/assets/data/...`; running it directly must happen in the **repository root directory**.

> **Accuracy verdict convention**: `st/cases.json` declares the backward verdict — the LU output uses `strategy: lu_residual` (reorder `P·A` by the device pivots, rebuild `L·U` and compare element by element with `rtol = 1e-3`; the out-of-tolerance element proportion must stay `mismatch_rate ≤ 1e-4`; non-finite inputs/factors/products and non-integer-dtype pivot arrays are rejected outright, and positions with a zero reference degrade to absolute error), while the pivot output uses `strategy: pivot` (every 1-based pivot must have an integer dtype and fall inside `[i+1, m]`). The implementation lives in `tests/common/solver_smoke/compare.py` and matches the legacy `verify_result.py` (eps = 1e-3, error_tol = 1e-4): the migration does not change the strictness.

> **Determinism**: `st/golden.py` fixes `np.random.RandomState(149)` and reproduces the legacy `gen_data.py` integer-matrix construction byte for byte (a prerequisite for CI stability and troubleshooting comparison); when modifying the generation logic, keep the seed unchanged or update the verification baseline in sync.

The execution result is as follows (one JSONL line per declared case, `"passed": true` indicates the accuracy comparison succeeds):
  ```bash
  {"op": "cgetrf", "case": "cgetrf_32_32", "passed": true, ...}
  ```
