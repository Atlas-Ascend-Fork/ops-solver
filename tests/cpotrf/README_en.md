## Cpotrf Operator Implementation

## Overview

Solver Cpotrf operator implementation.

## Supported Products

- Atlas A3 training products/Atlas A3 inference products
- Atlas A2 training products/Atlas A2 inference products

> This sample tests the **A2/A3 C++ API** (6 parameters, Host buffer contract, returning `aclError`) in the [cpotrf API description](../../docs/en/cpotrf.md).
> The sample of the Ascend 950 C API (8 parameters, Device buffer contract, returning `aclsolverStatus_t`) is in [tests/cpotrf_950](../cpotrf_950/README_en.md).

## Directory Structure Introduction

```text
├── cpotrf
│   ├── CMakeLists.txt        // Build project file
│   ├── README.md             // Description document
│   ├── cpotrf_test.cpp       // Operator invocation sample
│   └── data                  // Test data directory
│       ├── gen_data.py       // Test data generation script
│       └── verify_result.py  // Result verification script
```

## Operator Description

- Operator function:

    The Cpotrf operator performs Cholesky factorization on a Hermitian positive definite complex matrix.

    When `uplo` is `U`, the upper triangular Cholesky factor $U$ is computed, and the corresponding mathematical expression is:

    $$A = U^H \cdot U$$

    When `uplo` is `L`, the lower triangular Cholesky factor $L$ is computed, and the corresponding mathematical expression is:

    $$A = L \cdot L^H$$

    where $A$ is a Hermitian positive definite complex matrix of order $n \times n$, $U$ is an upper triangular matrix, $L$ is a lower triangular matrix, and $U^H$ and $L^H$ denote the conjugate transpose of the matrices.

- Operator specification:

    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">Cpotrf</td>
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
        <td align="center">uplo</td>
        <td align="center">[1]</td>
        <td align="center">CHAR</td>
        <td align="left">
            Specifies whether the output is in the upper or lower triangular part of matrix A.<br>
            U: output the upper triangular Cholesky factor.<br>
            L: output the lower triangular Cholesky factor.
        </td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">The order of matrix A, that is, the numbers of rows and columns of matrix A</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">
            The input Hermitian positive definite complex matrix A of order n, stored in row-major order.<br>
        </td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">
            The element span between the start addresses of two adjacent rows in matrix A, in the unit of COMPLEX64 elements, requiring lda not less than n.<br>
            When lda is greater than n, the first n elements of each row are valid matrix data, and the remaining elements are the padding area.
        </td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="2" align="center">Operator Output</td>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">
            The Cholesky factorization result, stored in row-major order.<br>
            When uplo is U, the upper triangular part of matrix A stores the upper triangular factor U; when uplo is L, the lower triangular part of matrix A stores the lower triangular factor L.
        </td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">
            Factorization result information.<br>
            info equal to 0 indicates the factorization succeeds; info greater than 0 indicates the matrix is not a Hermitian positive definite matrix, and the factorization did not succeed.
        </td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">Kernel Function Name</td>
        <td colspan="5" align="center">cpotrf_kernel</td>
    </tr>
    </table>

- Operator constraints:

    - The input matrix `A` must be a Hermitian positive definite complex matrix of order $n \times n$. The triangle specified by `uplo` (`U` for the upper triangle and `L` for the lower triangle) must have values, and the other triangle does not participate in reading.
    - `uplo` supports only `U` and `L` (this API is an A2/A3 legacy C++ formal parameter, with character values rather than enums).
    - The value range of `n` is `[1, 8192]`.
    - `lda` must satisfy `lda >= n` and `lda <= 16384` (the kernel carries the row gap with a uint16 byte count).
    - The unit of `lda` is the `COMPLEX64` element, not bytes or the number of `float` elements.
    - `A` and `info` are Host memory buffers (the API internally transfers them to the Device for computation, and writes the factors back to `A` before returning), which is different from the Device buffer contract of the other 950 C APIs in this repository.
    - Matrix `A` is stored in row-major order, and the address offset of the element at row $i$ and column $j$ is `i * lda + j`.
    - When `lda > n`, the elements within the index range `[n, lda)` of each row belong to the padding area and do not participate in the Cholesky factorization.
    - When `uplo` is `U`, only the upper triangular part of the input matrix is used, and the upper triangular part of the output matrix is valid.
    - When `uplo` is `L`, only the lower triangular part of the input matrix is used, and the lower triangular part of the output matrix is valid.
    - The diagonal elements of the input matrix must be real numbers. For a Hermitian matrix, the imaginary parts of its diagonal elements should be 0.
    - The input matrix `A` is overwritten in place with the Cholesky factorization result.

- Invocation implementation:
    Invokes the kernel function using the kernel invocation syntax `<<<>>>`.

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

  - Specified path `install_path`, CANN package installed

    ```bash
    source ${install_path}/cann/set_env.sh
    ```

- Sample execution

  ```bash
  bash build.sh --soc=ascend950 --ops=cpotrf --run # The test binary is generated only in 950 builds (see "Build Conditions" below); --run is an optional parameter and executes the test sample
  ```

  > **Build conditions**: `tests/cpotrf/CMakeLists.txt` generates `cpotrf_test` only in builds with `--soc=ascend950*`; the `requires_arch: ["arch35"]` in `st/cases.json` has the same semantics as the runner's run-time gate. The two gates are independent: the CMake gate only decides whether the binary is generated, while the common runner's run-time `requires_arch` gate does not depend on the binary — under A2/A3 (`ascend910b`, `ascend910_93`) builds, `build.sh --run` therefore does not generate this binary, and the runner still skips the suite via `[INFO] ... skip.` with exit code 0, so the `--run` summary records it as **Passed** (not Skipped). The `[Success]` below will not appear.
  >
  > **Running prerequisite**: the test binary reads and writes data files with relative paths such as `./test/<op>/data/...`, so it must be executed in the **repository root directory** (`gen_data.py` has been changed to produce based on the script directory; `verify_result.py` still reads with cwd-relative paths, depending on the repository root directory the same as the binary).

> **Accuracy verdict convention**: `verify_result.py` requires the real parts of the factor diagonal elements to be all greater than zero, and then validates with `TOLERANCE = 1e-4` (the error threshold relative to the maximum modulus of the factors, scaling with the factor magnitude) and `ERROR_TOL = 1e-4` (a proportion of erroneous elements ≤ 0.01%); both LOWER/UPPER triangles must pass.

> **Determinism**: `gen_data.py` supports the `--seed` parameter (default 2026) — artifacts are byte-by-byte reproducible under the same seed; when no seed is explicitly passed, the default value ensures CI stability.

The execution result is as follows, indicating the accuracy comparison succeeds.

  ```bash
  [Success] Case accuracy verification passed.
  ```
