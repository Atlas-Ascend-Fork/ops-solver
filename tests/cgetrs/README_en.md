## Cgetrs Operator Implementation

## Overview

Solver Cgetrs operator implementation.

## Supported Products

* Atlas A3 training products/Atlas A3 inference products
* Atlas A2 training products/Atlas A2 inference products

## Directory Structure Introduction

```
├── cgetrs
│   ├── CMakeLists.txt      // Build project file
│   ├── README.md           // Description document
│   ├── cgetrs_test.cpp     // Operator invocation sample
│   └── data                // Test data directory
│       ├── gen_data.py     // Test data generation script
│       └── verify_result.py // Result verification script
```

## Operator Description

* Operator function:
  The Cgetrs operator solves a linear system using the matched packed LU and pivot sequence. When `trans=0`, the corresponding mathematical expression is:
  $$A \cdot X = B$$
  When `trans=1`, it solves $A^T \cdot X = B$, and when `trans=2`, it solves $A^H \cdot X = B$.
  where $A$ is a square matrix (of order $n \times n$), $B$ is the right-hand side matrix (of order $n \times nrhs$), and $X$ is the solution matrix.

* Operator specification:

    <table>
        <tr>
            <td rowspan="1" align="center">Operator Type (OpType)</td>
            <td colspan="5" align="center">Cgetrs</td>
        </tr>
        <tr>
            <td rowspan="9" align="center">Operator Input</td>
            <td align="center">name</td>
            <td align="center">shape</td>
            <td align="center">data type</td>
            <td align="left">Description</td>
            <td align="center">format</td>
        </tr>
        <tr>
            <td align="center">trans</td>
            <td align="center">[1]</td>
            <td align="center">INT32</td>
            <td align="left">Specifies the solving type (0: AX=B, 1: AᵀX=B, 2: AᴴX=B)</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td align="center">n</td>
            <td align="center">[1]</td>
            <td align="center">INT64</td>
            <td align="left">Order of matrix A</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td align="center">nrhs</td>
            <td align="center">[1]</td>
            <td align="center">INT64</td>
            <td align="left">Number of columns of the right-hand side matrix B</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td align="center">A</td>
            <td align="center">[n, n]</td>
            <td align="center">COMPLEX64</td>
            <td align="left">The matrix after LU factorization (output by getrf)</td>
            <td align="center">ND</td>
        </tr>
        <tr>
            <td align="center">lda</td>
            <td align="center">[1]</td>
            <td align="center">INT64</td>
            <td align="left">The leading dimension of A (usually n)</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td align="center">ipiv</td>
            <td align="center">[n]</td>
            <td align="center">INT32</td>
            <td align="left">Pivot information obtained from LU factorization</td>
            <td align="center">ND</td>
        </tr>
        <tr>
            <td align="center">B</td>
            <td align="center">[n, nrhs]</td>
            <td align="center">COMPLEX64</td>
            <td align="left">Right-hand side matrix B (B on input, overwritten with X on output)</td>
            <td align="center">ND</td>
        </tr>
        <tr>
            <td align="center">ldb</td>
            <td align="center">[1]</td>
            <td align="center">INT64</td>
            <td align="left">The leading dimension of B (usually nrhs)</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td rowspan="2" align="center">Operator Output</td>
            <td align="center">X</td>
            <td align="center">[n, nrhs]</td>
            <td align="center">COMPLEX64</td>
            <td align="left">The solution of op(A)X=B (the result overwrites B, with op(A) specified by trans)</td>
            <td align="center">ND</td>
        </tr>
        <tr>
            <td align="center">info</td>
            <td align="center">[1]</td>
            <td align="center">INT32</td>
            <td align="left">Execution status information (0 indicates success)</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td rowspan="1" align="center">Kernel Function Name</td>
            <td colspan="5" align="center">cgetrs_kernel</td>
        </tr>
    </table>

* Operator constraints:
    * The input matrix A must be the LU matrix after aclsolverCgetrf factorization; ipiv must be the pivot information output by it (1-based row numbers, values must be in [1, n], and invalid values return ACL_ERROR_INVALID_PARAM with info set to -4).
    * A, ipiv, B, and info are all in Host memory; the API internally transfers them to the Device for computation, and writes the solution X back to B before returning (see docs/en/cgetrs.md for details).
    * The value ranges of n and nrhs are both [1, 8192]; lda >= n and lda - n <= 8191; ldb >= nrhs and ldb - nrhs <= 8191 (the kernel carries the row gap with a uint16_t byte count, and each element occupies 8 bytes in the interleaved real/imag layout of complex numbers); when nrhs > 4096, ldb - nrhs <= 4095 must be further satisfied.
    * trans supports 0 (AX=B), 1 (AᵀX=B), and 2 (AᴴX=B), and other values return ACL_ERROR_INVALID_PARAM.
    * Currently, only the COMPLEX64 data type is supported.

* Invocation implementation
  Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Build and Run

Execute the following steps in the root directory of this sample to compile and execute the operator.

* Configure environment variables
  Select the corresponding command for configuring environment variables based on the installation method of the CANN development kit package in the current environment.

  * Default path, CANN package installed by the root user

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    ```

  * Default path, CANN package installed by a non-root user

    ```bash
    source $HOME/Ascend/cann/set_env.sh
    ```

  * Specified path install_path, CANN package installed

    ```bash
    source ${install_path}/cann/set_env.sh
    ```

* Sample execution

  ```bash
  bash build.sh --soc=ascend910b --ops=cgetrs --run # Replace --soc by the actual device model: ascend910b for Atlas A2, and ascend910_93 for Atlas A3; --run is optional and executes the test sample
  ```

  > **Running prerequisite**: the test binary reads and writes data files with relative paths such as `./test/<op>/data/...`, so it must be executed in the **repository root directory** (`gen_data.py` and `verify_result.py` have been changed to resolve paths based on the script directory, and can produce/read from any cwd; only the test binary still depends on the repository root directory).

> **Accuracy verdict convention**: `verify_result.py` uses `error_tol = 1e-4` as the criterion (the reference solution and the actual solution are compared element by element, and a proportion of elements whose absolute error and relative error both exceed eps (eps = 1e-3) ≤ 0.01% is judged as passing, that is, one in ten thousand).

> **Determinism**: `gen_data.py` fixes `np.random.seed(149)`. The sample data is reproducible under the same environment and parameters. The script first enhances the diagonal and shuffles the rows, and then uses SciPy to generate the corresponding LU factors and pivots; the factorization output of the GETRF standalone sample must not be used directly as the input of this sample.

> **Multi-level trans coverage (issue #637)**: the test binary executes level by level per the trans values promised by the document (complex 0: AX=B, 1: AᵀX=B, 2: A^HX=B), restoring the right-hand side B from the backup before each level; outputs are written to disk per level as `output/X_gm.bin` (trans=0) and `output/X_gm_trans1.bin`, `output/X_gm_trans2.bin`. `verify_result.py` reads the corresponding output level by level and compares it with the transposed-chain reference solution (shared utility `lu_verify_utils.solve_lu(..., trans=...)`, with trans=2 taking the conjugate of the triangular factors), and `gen_data.py` likewise generates `golden.bin` / `golden_trans1.bin` / `golden_trans2.bin` per level. Legacy fixtures that provide only `X_gm.bin` (such as Host unit tests) automatically regress only the trans=0 level.

The execution result is as follows, indicating the accuracy comparison succeeds.

  ```bash
  [Success] Case accuracy verification passed.
  ```

`--run` cleans the test data after finishing. Before running the binary directly, the data needs to be regenerated (parameters must be consistent):

```bash
python3 tests/cgetrs/data/gen_data.py 32 32   # Parameters: matrix order n, number of right-hand side columns nrhs
./build/test/cgetrs/cgetrs_test 0 32 32        # Parameters: device ID, n, nrhs
python3 tests/cgetrs/data/verify_result.py 32 32 # Parameters: n, nrhs
```
