## Sgetrs Operator Implementation

## Overview

Solver Sgetrs operator implementation.

## Supported Products

- Atlas A3 training products/Atlas A3 inference products
- Atlas A2 training products/Atlas A2 inference products

## Directory Structure Introduction

```
├── sgetrs
│   ├── CMakeLists.txt      // Build project file
│   ├── README.md           // Description document
│   ├── sgetrs_test.cpp     // Operator invocation sample
│   └── data                // Test data directory
│       ├── gen_data.py     // Test data generation script
│       └── verify_result.py // Result verification script
```

## Operator Description

- Operator function:
    The Sgetrs operator solves a linear system using the LU factorization result computed by the Sgetrf operator.
    When `trans` is 0, it solves $A \cdot X = B$; when `trans` is 1, it solves $A^T \cdot X = B$.
    where $A$ is a square matrix (of order $n \times n$), $B$ is the right-hand side matrix (of order $n \times nrhs$), and $X$ is the solution matrix.

- Operator specification:
    <table>
        <tr>
            <td rowspan="1" align="center">Operator Type (OpType)</td>
            <td colspan="5" align="center">Sgetrs</td>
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
            <td align="left">Specifies the solving type (0: AX=B, 1: AᵀX=B)</td>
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
            <td align="center">FLOAT32</td>
            <td align="left">The packed LU factors stored in row-major order, with logical element A(r, c) located at A[r * lda + c]; the getrf output is column-major, and needs to be rearranged for reuse</td>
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
            <td align="center">FLOAT32</td>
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
            <td align="center">FLOAT32</td>
            <td align="left">The solution of AX=B (trans=0) or AᵀX=B (trans=1) (the result overwrites B)</td>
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
            <td colspan="5" align="center">sgetrs_kernel</td>
        </tr>
    </table>


- Operator constraints:
    - The input matrix A must be the packed LU factors obtained from aclsolverSgetrf factorization, and must be passed in row-major order: A(r, c) is located at A[r * lda + c]. aclsolverSgetrf outputs Device column-major factors; when reusing that result, first copy it to the Host, and then rearrange it into row-major order by logical coordinates (A_sgetrs[r * lda + c] = A_sgetrf[c * lda_rf + r]); the column-major buffer must not be passed in directly.
    - ipiv must be the pivot information output by aclsolverSgetrf (1-based row numbers, values must be in [1, n], and invalid values return ACL_ERROR_INVALID_PARAM with info set to -4).
    - A, ipiv, B, and info are all in Host memory; the API internally transfers them to the Device for computation, and writes the solution X back to B before returning (see docs/en/sgetrs.md for details).
    - The value ranges of n and nrhs are both [1, 8192]; lda >= n and lda - n <= 16383; ldb >= nrhs and ldb - nrhs <= 16383 (the kernel carries the row gap with a uint16_t byte count).
    - trans supports only 0 (AX=B) and 1 (AᵀX=B), and other values return ACL_ERROR_INVALID_PARAM.
    - Currently, only the FLOAT32 data type is supported.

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
  bash build.sh --soc=ascend910b --ops=sgetrs --run # Replace --soc by the actual device model: ascend910b for Atlas A2, and ascend910_93 for Atlas A3; --run is optional and executes the test sample
  ```

> **Running prerequisite**: the test binary reads and writes data files with relative paths such as `./test/<op>/data/...`, so it must be executed in the **repository root directory** (`gen_data.py` and `verify_result.py` have been changed to resolve paths based on the script directory, and can produce/read from any cwd; only the test binary still depends on the repository root directory).

> **Accuracy verdict convention**: `verify_result.py` uses `error_tol = 1e-4` as the criterion (the reference solution and the actual solution are compared element by element, and a proportion of elements whose absolute error and relative error both exceed eps (eps = 1e-3) ≤ 0.01% is judged as passing, that is, one in ten thousand).

> **Determinism**: `gen_data.py` fixes `np.random.seed(149)`. The sample data is reproducible under the same environment and parameters. The script first enhances the diagonal and shuffles the rows, and then uses SciPy to generate the corresponding LU factors and pivots; the factorization output of the GETRF standalone sample must not be used directly as the input of this sample.

> **Multi-level trans coverage (issue #637)**: the test binary executes level by level per the trans values promised by the document (real 0: AX=B, 1: AᵀX=B), restoring the right-hand side B from the backup before each level; outputs are written to disk per level as `output/X_gm.bin` (trans=0) and `output/X_gm_trans1.bin` (trans=1). `verify_result.py` reads the corresponding output level by level and compares it with the transposed-chain reference solution (shared utility `lu_verify_utils.solve_lu(..., trans=...)`), and `gen_data.py` likewise generates `golden.bin` / `golden_trans1.bin` per level. Legacy fixtures that provide only `X_gm.bin` (such as Host unit tests) automatically regress only the trans=0 level.

The execution result is as follows, indicating the accuracy comparison succeeds.
  ```bash
  [Success] Case accuracy verification passed.
  ```

`--run` cleans the test data after finishing. Before running the binary directly, the data needs to be regenerated (parameters must be consistent):

```bash
python3 tests/sgetrs/data/gen_data.py 32 32   # Parameters: matrix order n, number of right-hand side columns nrhs
./build/test/sgetrs/sgetrs_test 0 32 32        # Parameters: device ID, n, nrhs
python3 tests/sgetrs/data/verify_result.py 32 32 # Parameters: n, nrhs
```

> **Path symmetry**: `gen_data.py` and `verify_result.py` resolve paths based on the script directory (they can correctly produce/read from any cwd); the test binary still reads with cwd-relative paths such as `./test/sgetrs/data/...` — running the binary in a single step must be executed in the repository root directory (the main flow of `build.sh --run` is not affected).
