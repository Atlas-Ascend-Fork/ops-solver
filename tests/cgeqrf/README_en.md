# Cgeqrf acceptance adapter

`cgeqrf_adapter.cpp` exports the task's fixed solver adapter v2 protocol and calls
the real `aclsolverCgeqrf` Device column-major API. Transport buffers are compact
Host row-major complex64. Output is packed QR, actual device info and tau.

The unchanged protocol header and shared transport implementation are in
`../complex_qr/solver_adapter.h` and `../complex_qr/adapter_impl.h`.
Build with `cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=cgeqrf`
and `cmake --build build -j8`. The adapter is `build/tests/cgeqrf/libcgeqrf_adapter.so`.
Selecting `TEST_NAMES=complex_qr` builds all four adapters under `tests/complex_qr`.

See [revised official package instructions](../complex_qr/REVISED_PACKAGE.md).

---

The following is the file sample test description of the seven-parameter C++ API. The test binary `cgeqrf_test` is currently built only on 950 (see `CMakeLists.txt` in this directory); its smoke cases have been migrated to the declared framework (`st/cases.json` + `st/golden.py`, strategy `qr_residual`). The actual behavior of `build.sh --run` is described in "Build and Run" below.

## Cgeqrf Operator Implementation

## Overview

Solver Cgeqrf operator implementation.

## Supported Products

- Atlas A3 training products/Atlas A3 inference products
- Atlas A2 training products/Atlas A2 inference products

## Directory Structure Introduction

```text
├── cgeqrf
│   ├── CMakeLists.txt      // Build project file
│   ├── README.md           // Description document
│   ├── cgeqrf_test.cpp     // Operator invocation sample
│   ├── cgeqrf_adapter.cpp  // cgeqrf adapter macros (expanded by complex_qr/adapter_impl.h)
│   ├── run_tests.sh        // complex_qr package runner transfer script
│   ├── test_cgeqrf.py      // Device-side check CLI invoked by run_package.sh (avoids pytest collection)
│   ├── st                  // Declared smoke suite (tests/common/solver_smoke)
│   │   ├── cases.json      // Case and qr_residual accuracy declarations
│   │   └── golden.py       // Input construction (reproduces the legacy gen_data, fixed seed=42)
│   └── ut                  // Host regression guards (test_host_*.py)
```

## Operator Description

- Operator function:

    The Cgeqrf operator performs QR factorization on a single-precision complex matrix, and the corresponding mathematical expression is:

    $$
    A = Q \cdot R
    $$

    where $A$ is a single-precision complex matrix of order $m \times n$, $Q$ is a unitary matrix, and $R$ is an upper triangular matrix, satisfying:

    $$
    Q^H Q = I
    $$

    where $Q^H$ denotes the conjugate transpose of matrix $Q$. This operator represents the Q matrix using Householder reflections. The output R matrix and the Householder vectors of the Q matrix are stored merged in $A$, and the Householder reflection coefficients are stored in $tau$.

    Both the real and imaginary parts of the complex matrix are single-precision floating-point numbers, with the data type `COMPLEX64`.

- Operator specification:

    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">Cgeqrf</td>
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
        <td align="center">INT64</td>
        <td align="left">Number of rows of matrix A</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">Number of columns of matrix A</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[m, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">Input matrix A, column-major order</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">The leading dimension of A, indicating the memory address offset between the first elements of adjacent columns</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">Operator Output</td>
        <td align="center">A</td>
        <td align="center">[m, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">The Householder vectors of the output R matrix and Q matrix, stored merged in A</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">tau</td>
        <td align="center">[min(m,n)]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">Householder reflection coefficients of the Q matrix</td>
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
        <td colspan="5" align="center">cgeqrf_kernel</td>
    </tr>
    </table>

- Operator constraints:

  - The `info` parameter is actually not enabled in the current version.
  - The input matrix A is stored in column-major order.
  - The data types of A and tau support only `COMPLEX64`.
  - Both the real and imaginary parts of the `COMPLEX64` data type are `FLOAT32`.

- Invocation implementation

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
  bash build.sh --soc=ascend910b --ops=cgeqrf --run # Replace --soc by the actual device model: ascend910b for Atlas A2, and ascend910_93 for Atlas A3; --run is optional and executes the test sample
  ```

  `--run` executes in two stages. First, the declared smoke suite (`st/cases.json` + `st/golden.py`) generates data, runs `cgeqrf_test` and compares the results through the `qr_residual` strategy via `tests/common/solver_smoke/runner.py`, so the file sample `cgeqrf_test` is now covered by `--run` (see the declared smoke suite below). Second, this directory provides `run_tests.sh`, and `build.sh --run` transfers to `tests/complex_qr/run_package.sh` through it — on non-950 (such as `ascend910b` and `ascend910_93`), only the Host-side ABI stub check `cgeqrf_arch_mismatch` is executed, and exit code 0 is recorded as Passed; on 950, `test_cgeqrf.py` is executed (see Independent regression below).

- Manual execution of the declared smoke suite

  `cgeqrf_test` is built only on 950 (on non-950, `CMakeLists.txt` outputs a WARNING and skips). It needs to be compiled with 950 first in a 950 environment (such as `bash build.sh --soc=ascend950 --ops=cgeqrf`), and then executed in the **repository root directory**:

  ```bash
  python3 tests/common/solver_smoke/runner.py --op cgeqrf --build build --soc ascend950
  ```

  The runner generates the inputs according to `st/golden.py` (`tests/cgeqrf/assets/data/input/A_gm.bin`), invokes `cgeqrf_test <device> <m> <n>` per declared case, and lets the `qr_residual` strategy of `tests/common/solver_smoke/compare.py` read `assets/data/output/` (`R_gm.bin` + `tau.bin`) for the verdict. On non-950, the `requires_arch` gate in `st/cases.json` makes the runner report `skipped` and exit with 0.

  > **Running prerequisite**: the test binary reads and writes data files with repository-root-relative paths such as `./tests/cgeqrf/assets/data/...`, so a direct run must happen in the **repository root directory**.

  > **Accuracy verdict**: `qr_residual` shares its source with the legacy `verify_result.py` (deleted by this migration) without changing the strictness, and consists of three gates. The DQRT01 backward ratio `ratio = ‖R − Q^H A‖₁ / (m·‖A‖₁·eps)` must stay below `min(30, max(10·ratio_cpu, 10))`, where `ratio_cpu` is the same ratio for the f32 LAPACK (`cgeqrf`+`cungqr`) reference on the same A, defaulting to 1.0 when LAPACK is unavailable. The reconstruction `A_recon = Q·R` is compared against the original with `atol + rtol·|A|` (`2^-13`) elementwise, requiring the mismatch rate ≤ 1% or passing the Frobenius-norm fallback, and elementwise errors are additionally capped by the ULP-anchored hard limit `max(1e-2, 32·ULP)`. Orthogonality requires `max|Q^H Q − I| ≤ 1e-4`. The phases of complex Householder factors are not unique, so the factors themselves are never compared elementwise.

  > **Determinism**: `st/golden.py` pins `np.random.RandomState(42)` and reproduces, byte for byte, the global-stream construction of the legacy `gen_data.py` (`np.random.seed(42)`, including the zero-column injection rule of #854). When modifying the generation logic, keep the seed unchanged or update the verification baseline accordingly.

## Independent regression

`test_cgeqrf.py` exercises only the `cgeqrf` public API with CPU references, padded layouts and numerical checks.
The default `run_tests.sh BUILD_DIR` runs this test, not the complete QR pipeline.
Use `(cd build && ctest -R cgeqrf_independent --output-on-failure)`.
`tests/complex_qr` contains cross-operator integration, shared contract and boundary regressions.
