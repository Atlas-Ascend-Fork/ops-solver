## Sgetri Operator Implementation

## Overview

Solver Sgetri operator implementation.

This directory contains the basic tests of the public Device API and the official fixed v2 protocol adapter. The basic tests prepare small-scale inputs within the program, and check the actual Device outputs, INFO, padding inputs, empty problems, invalid dimensions, and the bit-wise consistency of three serial invocations.

## Supported Products

- Ascend 950PR

Use the CANN environment matched in the repository README; for the verification status of the current real Device APIs on other products, see the API documents.

## Directory Structure Introduction

```text
├── sgetri
│   ├── CMakeLists.txt              // Build project file
│   ├── README.md                   // Description document
│   ├── sgetri_test.cpp              // Basic functionality and boundary tests
│   ├── sgetri_adapter.cpp           // Adaptation between the fixed protocol and the public Device API
│   ├── solver_adapter.h            // Official fixed v2 protocol definition
│   ├── st                          // Declared smoke suite (tests/common/solver_smoke)
│   │   ├── cases.json              // Case and accuracy verdict declarations
│   │   └── golden.py               // CPU-side data construction (reproduces the legacy gen_data)
│   └── ut                          // Host regression guards (test_host_*.py)
```

The build artifacts are `sgetri_test` and `libsgetri_adapter.so`.

## Operator Description

- Operator function:

    The Sgetri operator computes the inverse matrix of a real matrix, and the corresponding mathematical expression is:
    $$C A_{\mathrm{original}} = I$$
    where C is the output inverse matrix. The input is the factorized LU and the corresponding pivots.

- Operator specification:

    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">Sgetri</td>
    </tr>
    <tr>
        <td rowspan="7" align="center">Operator Input</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="center">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The numbers of rows and columns of the square matrix, a Host scalar</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[n,n]</td>
        <td align="center">FLOAT32</td>
        <td align="left">Device column-major packed LU, corresponding to the pivots; when n=0, A can be nullptr and is not accessed</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The stride between the start elements of two adjacent columns, lda≥max(1,n), a Host scalar</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">devIpiv</td>
        <td align="center">[n]</td>
        <td align="center">INT32</td>
        <td align="left">Device 1-based pivots, with nullptr indicating LU without pivoting; when n=0, devIpiv can be nullptr and is not accessed</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">Workspace</td>
        <td align="center">[Lwork]</td>
        <td align="center">FLOAT32</td>
        <td align="left">The Device temporary workspace allocated by the caller; when n=0, Workspace can be nullptr and is not accessed</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">Lwork</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The number of FLOAT32 elements of the workspace, a Host scalar; 0 suffices when n=0</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">Operator Output</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="center">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[n,n]</td>
        <td align="center">FLOAT32</td>
        <td align="left">Writes back the inverse matrix of the original matrix in place, Device column-major</td>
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
        <td colspan="5" align="center">real_lu_small_kernel, real_lu_inverse_kernel, and the blocked inversion kernels</td>
    </tr>
    </table>

- Operator constraints:

  - The input must be the LU output by Sgetrf and the corresponding pivots; the devInfo of the preceding factorization should be 0.
  - When devIpiv is nullptr, the input is interpreted as LU without pivoting; the k-th item of non-null pivots must be in [k+1,n].
  - First invoke aclsolverSgetri_bufferSize; Lwork is counted in FLOAT32 elements, the query output is on the Host, and the workspace is on the Device.
  - For the aclsolverSgetri_bufferSize query with n>0, nullptr can be passed for A and the matrix content is not read; if a non-null A is passed, A must be located on the Device.
  - n=0 is an empty problem that does not access matrices: A, devIpiv, and Workspace can be nullptr, and Lwork=0 suffices; lda≥1 must still be satisfied, devInfo must be a valid Device INT32, and the API writes devInfo=0.

- Invocation implementation

    The adapter converts the compact Host row-major transport buffer into Device column-major order, and invokes the actual public API through `aclsolverSgetri`; after synchronization, it reads the actual output and INFO. Layout conversion, data transfer, and input restoration are completed outside the target performance collection interval.

    For the complete function prototype, memory capacity, and return codes, see the [Sgetri API description](../../docs/en/sgetri.md).

> **Data path note**: the file-mode data lives under `tests/sgetri/assets/data/` (repository-root-relative) and is generated and verified by the common runner of the declared smoke framework; both the test binary and the runner resolve that path from the repository root.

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
  bash build.sh --soc=ascend950 --ops=sgetri --run # --ops=<operator name>, --run is an optional parameter and executes the test sample
  ```

  The command builds the operator library, the adapter of this API, and the basic tests, and runs `sgetri_test`. On success, the program prints a summary containing
  `sgetri basic tests PASS`, and the build script prints `[PASS] sgetri_test (basic functionality and boundaries)`.

- Running directly after building, with the device ID as the parameter:

  ```bash
  LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build/tests/sgetri/sgetri_test 0
  ```

- Building this directory independently, linking the fixed operator library:

  ```bash
  cmake -S tests/sgetri -B build-sgetri \
    -DOPS_SOLVER_LIBRARY="$PWD/build/libops_solver.so"
  cmake --build build-sgetri -j8
  LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build-sgetri/sgetri_test 0
  ```

  To link the fixed operator library at another location, replace `OPS_SOLVER_LIBRARY`; the CANN header files and ascendcl are located by the current environment.

### Official File Sample

The file cases have moved into the declared framework (`st/cases.json` + `st/golden.py`, n=32/65); `build.sh --run` and the CI smoke both generate the data (`tests/sgetri/assets/data/`), execute the `--files` mode and verify with the `inverse_residual` gate (`np.isclose(rtol=atol=5e-3)`, mismatch proportion ≤ `1e-4`, an all-zero inverse block fails outright) through the common runner. Manual invocation from the repository root:

```bash
python3 tests/common/solver_smoke/runner.py --op sgetri --build build --soc ascend950
```

The file mode parameters are `--files n [device_id]`. The generation script writes the raw matrix per the original rules, the test program converts it to Device column-major order,
first performs Sgetrf and checks the actual INFO, and then passes the corresponding LU factors, pivots, and the queried workspace to Sgetri.
The INFO sentinel is re-set before inversion, and after computation it synchronizes and reads the actual result and INFO, with ordinary samples requiring INFO=0.
The output inverse matrix and INFO are written to `tests/sgetri/assets/data/output/A_gm.bin` and `INFO_gm.bin` respectively; the common runner verifies the inversion with the `inverse_residual` gate (`INFO_gm.bin` is checked inside the test program).

`st/golden.py` keeps the input construction rules of the legacy generator (`np.random.RandomState(42)`, byte-for-byte reproducible); an undeclared `golden.bin` is no longer produced — the verdict only needs the original input and the Device inverse.
This file sample is used for API regression; the preceding LU preparation of the formal Sgetri performance self-test is completed outside the target collection interval.


> **CMake version requirement**: the `CMakeLists.txt` of this test directory explicitly declares `cmake_minimum_required(3.18)`, and uses the `REQUIRED` parameter (newly added in CMake 3.18) in `find_path`/`find_library`. Building `bash build.sh --run` that includes this test requires cmake >= 3.18 (see the dependency list in [Quick Installation](../../docs/en/install/quick_install.md)).

## Official Test Protocol Integration

`solver_adapter.h` keeps the official fixed v2 protocol definition. The descriptor declares `sgetri`, `float32`,
`device`, and `column_major`, and provides the actual public function addresses; the transport buffer is stored in compact Host row-major order,
and the adapter is responsible for Device allocation and column-major conversion, retaining valid leading dimension padding.

The caller owns the handle and stream. `create_v2` checks the capacity and prepares resources; `reset_v2` restores the inputs, pivots, and sentinels;
`execute` invokes the actual public operator; after the caller synchronizes the stream, `readback_v2` reads the numerical output and the actual INFO;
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
