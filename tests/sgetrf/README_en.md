## Sgetrf Operator Implementation

## Overview

Solver Sgetrf operator implementation.

This directory contains the basic tests of the public Device API and the official fixed v2 protocol adapter. The basic tests prepare small-scale inputs within the program, and check the actual Device outputs, INFO, padding inputs, empty problems, invalid dimensions, and the bit-wise consistency of three serial invocations.

## Supported Products

- Ascend 950PR

Use the CANN environment matched in the repository README; for the verification status of the current real Device APIs on other products, see the API documents.

## Directory Structure Introduction

```text
├── sgetrf
│   ├── CMakeLists.txt              // Build project file
│   ├── README.md                   // Description document
│   ├── sgetrf_test.cpp              // Basic functionality and boundary tests
│   ├── sgetrf_adapter.cpp           // Adaptation between the fixed protocol and the public Device API
│   ├── solver_adapter.h            // Official fixed v2 protocol definition
│   ├── real_lu_adapter_impl.h      // Real LU adapter implementation header (shared by inverse-family test projects)
│   ├── real_lu_adapter_types.h     // Real LU adapter types header (shared by inverse-family test projects)
│   ├── real_lu_test_common.h       // Real LU test common header (shared by inverse-family test projects)
│   ├── real_lu_test_impl.h         // Real LU test implementation header (shared by inverse-family test projects)
│   ├── sgetrf_subnormal_pivot_test.cpp // Subnormal pivot dedicated regression
│   ├── sgetrf_lapack_test.cpp      // Conformance test against the LAPACK xGETRF (GoogleTest)
│   ├── ut                          // Host regression guards (test_host_*.py)
│   └── data
│       ├── gen_data.py             // Official sample input generation
│       └── verify_result.py        // Official LU reconstruction and non-finite value verification
```

The build artifacts are `sgetrf_test`, `sgetrf_subnormal_pivot_test`, and `libsgetrf_adapter.so`.

`sgetrf_test` performs the basic regression by default, and the `--files` mode integrates the official file sample; the subnormal test covers 2×2 subnormal numbers, normal small-value controls, and 513×1 subnormal long columns, requiring relative residuals ≤ 1e-5 by the input's own scale.

`sgetrf_lapack_test` takes the `xGETRF` routines of the system LAPACK as its reference and checks `info`, the pivot range and the normalized residual of the device results. It needs the system LAPACK and GoogleTest (installed by `install_deps.sh` in the repository root), and `build.sh --run` and the CI smoke tests run it automatically; exit code 0 means it passed. The cases are defined in `tests/utils/getrf_lapack_test.h`.

## Operator Description

- Operator function:

    The Sgetrf operator performs LU factorization on a real matrix, and the corresponding mathematical expression is:
    $$P \cdot A = L \cdot U$$
    P denotes the row swaps executed in the order of the returned pivots, L is the unit lower triangular part, and U is the upper triangular part.

- Operator specification:

    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">Sgetrf</td>
    </tr>
    <tr>
        <td rowspan="6" align="center">Operator Input</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="center">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">m</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Number of rows of matrix A, a Host scalar</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Number of columns of matrix A, a Host scalar</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[m,n]</td>
        <td align="center">FLOAT32</td>
        <td align="left">Device column-major raw matrix, allocated with at least lda*n elements</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The stride between the start elements of two adjacent columns, lda≥max(1,m), a Host scalar</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">Workspace</td>
        <td align="center">[Lwork]</td>
        <td align="center">FLOAT32</td>
        <td align="left">The Device temporary workspace allocated by the caller, with Lwork returned by the query API</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td rowspan="4" align="center">Operator Output</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="center">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[m,n]</td>
        <td align="center">FLOAT32</td>
        <td align="left">Device packed LU, with the unit diagonal of L not stored</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">devIpiv</td>
        <td align="center">[min(m,n)]</td>
        <td align="center">INT32</td>
        <td align="left">Device 1-based pivots, with nullptr indicating no pivoting</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">devInfo</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The actual Device status; 0 for success, positive for singular, and negative for a parameter error</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">Kernel Function Name</td>
        <td colspan="5" align="center">real_lu_factor_kernel, real_lu_thin_panel_kernel, and the blocked factorization kernels</td>
    </tr>
    </table>

- Operator constraints:

  - m and n can be 0. Empty problems return successfully and write devInfo=0, and devInfo must still be a valid Device INT32.
  - When devIpiv is nullptr, no pivot swapping is performed; when non-null, min(m,n) 1-based row swap indices are returned.
  - First invoke aclsolverSgetrf_bufferSize, and allocate the Device workspace according to the returned number of FLOAT32 elements; A can be nullptr during the query, and Lwork must point to a Host int.
  - m, n, lda, and the allocation capacity must satisfy the constraints in the preceding table; the workspace query rejects element counts exceeding the int representable range.

- Invocation implementation

    The adapter converts the compact Host row-major transport buffer into Device column-major order, and invokes the actual public API through `aclsolverSgetrf`; after synchronization, it reads the actual output and INFO. Layout conversion, data transfer, and input restoration are completed outside the target performance collection interval.

    For the complete function prototype, memory capacity, and return codes, see the [Sgetrf API description](../../docs/en/sgetrf.md).

> **Path resolution asymmetry note**: `gen_data.py` produces data based on the script directory (`__file__` relative), and `verify_result.py` reads based on cwd relative paths — `build.sh --run` executes from the repository root, so both ends locate correctly; when running `verify_result.py` in a single step, the repository root directory must be the cwd (the same prerequisite as the test binary).

> **Determinism**: `gen_data.py` fixes `np.random.seed(149)` — the artifacts are byte-by-byte reproducible (a prerequisite for CI stability and troubleshooting comparison); when modifying the generation logic, keep the seed unchanged or update the verification baseline in sync.

## Build and Run

Execute the following steps in the repository root directory to compile and execute the operator.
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
  bash build.sh --soc=ascend950 --ops=sgetrf --run # --ops=<operator name>, --run is an optional parameter and executes the test sample
  ```

  The command builds the operator library, the adapter of this API, and the basic tests, and runs `sgetrf_test`. On success, the program prints a summary containing
  `sgetrf basic tests PASS`, and the build script prints `[PASS] sgetrf_test (basic functionality and boundaries)`.

- Running directly after building, with the device ID as the parameter:

  ```bash
  LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build/tests/sgetrf/sgetrf_test 0
  ```

- Building this directory independently, linking the fixed operator library:

  ```bash
  cmake -S tests/sgetrf -B build-sgetrf \
    -DOPS_SOLVER_LIBRARY="$PWD/build/libops_solver.so"
  cmake --build build-sgetrf -j8
  LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build-sgetrf/sgetrf_test 0
  ```

  To link the fixed operator library at another location, replace `OPS_SOLVER_LIBRARY`; the CANN header files and ascendcl are located by the current environment.

### Official File Sample

Run in the repository root directory; the following commands use a 32×32 input and device 0:

```bash
python3 tests/sgetrf/data/gen_data.py 32 32
LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build/tests/sgetrf/sgetrf_test --files 32 32 0
python3 tests/sgetrf/data/verify_result.py 32 32
```

The file mode parameters are `--files m n [device_id]`. The generation script provides the compact row-major input, the test program converts it to Device column-major order,
queries and allocates the workspace, performs Sgetrf, and then synchronizes and reads back the LU factors, 1-based pivots, and INFO.
The outputs are written to `data/output/A_gm.bin`, `W_gm.bin`, and `INFO_gm.bin` respectively; ordinary samples require the actual INFO=0.
The verification script reads the raw input, LU factors, and pivots, performs the reconstruction check, and rejects NaN/Inf.

### Subnormal Pivot Regression

`bash build.sh --soc=ascend950 --ops=sgetrf --run` automatically executes this special test after the basic tests succeed; it can also be run separately:

```bash
LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build/tests/sgetrf/sgetrf_subnormal_pivot_test 0
```

The special test checks the actual Device pivots and INFO, the finite LU outputs, and the original relative residual. Any failing case makes the test entry return a failure.


> **CMake version requirement**: the `CMakeLists.txt` of this test directory explicitly declares `cmake_minimum_required(3.18)`, and uses the `REQUIRED` parameter (newly added in CMake 3.18) in `find_path`/`find_library`. Building `bash build.sh --run` that includes this test requires cmake >= 3.18 (see the dependency list in [Quick Installation](../../docs/en/install/quick_install.md)).


> **Accuracy verdict convention**: `verify_result.py` uses `error_tol = 1e-4` as the criterion (after LU reconstruction, elements are compared element by element with the reference, and a proportion of out-of-tolerance elements ≤ 0.01% is judged as passing (that is, error_tol = 1e-4, one in ten thousand); non-finite values are rejected directly).

## Official Test Protocol Integration

`solver_adapter.h` keeps the official fixed v2 protocol definition. The descriptor declares `sgetrf`, `float32`,
`device`, and `column_major`, and provides the actual public function addresses; the transport buffer is stored in compact Host row-major order,
and the adapter is responsible for Device allocation and column-major conversion, retaining valid leading dimension padding.

The caller owns the handle and stream. `create_v2` checks the capacity and prepares resources; `reset_v2` restores the inputs, pivots, and sentinels;
`execute` invokes the actual public operator; after the caller synchronizes the stream, `readback_v2` reads the numerical output and the actual INFO, and Sgetrf additionally reads the output pivots;
`destroy` cleans up resources, and supports empty states and partially initialized states.

The adapter return codes are 0 for success, 1 for protocol parameter errors, 2 for allocation failures, 3 for runtime errors, and 4 for workspace query failures.
`dut_status` separately returns the raw operator status code, and the numerical results and INFO are judged by the test caller.

## Complete Self-Test

The full cases of the official task package are executed by invoking this adapter through the separate `lu950-selftest/run_package.py` provided with the self-verification materials.
Specify the corresponding task package through `--package-root`, and use the original `gen_data.py`, `verify_accuracy.py`,
`verify_perf.py`, frozen CPU references, and GPU performance baselines in the package; see the README of that separate project for the parameters and commands.

Accuracy and INFO are judged per the task package scripts. Performance uses `msprof op` to collect the complete kernel details of the target API invocations,
and judges `T_NPU≤T_GPU/0.35` after aggregation; input generation, layout conversion, transfer, input restoration, and the preceding factorization required by inversion
are all completed outside the target computation collection interval. The collection tool version and environment compatibility handling are recorded in the self-verification materials.

The reconstruction check of the basic tests is used for quick regression, and the inputs, references, and criteria of the full self-test come from the corresponding official task package.
Per-case accuracy, INFO, performance results, and raw logs are delivered with the fixed version of the self-verification materials.
