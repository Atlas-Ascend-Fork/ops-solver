## SmatinvBatched Operator Implementation

## Overview

Solver SmatinvBatched operator implementation.

This directory contains the basic tests of the public Device API and the official fixed v2 protocol adapter. The basic tests prepare small-scale inputs within the program, and check the actual Device outputs, INFO, padding inputs, empty problems, invalid dimensions, and the bit-wise consistency of three serial invocations.

## Supported Products

- Ascend 950PR

Use the CANN environment matched in the repository README; for the verification status of the current real Device APIs on other products, see the API documents.

## Directory Structure Introduction

```text
├── smatinv_batched
│   ├── CMakeLists.txt              // Build project file
│   ├── README.md                   // Description document
│   ├── smatinv_batched_test.cpp              // Basic functionality and boundary tests (the --files mode drives the declared file cases)
│   ├── smatinv_batched_adapter.cpp           // Adaptation between the fixed protocol and the public Device API
│   ├── solver_adapter.h            // Official fixed v2 protocol definition
│   └── st                          // Declared smoke suite (tests/common/solver_smoke)
│       ├── cases.json              // Case and accuracy declarations (original-matrix input, per-batch A@Ainv≈I)
│       └── golden.py               // CPU-side data construction (shared batched inverse family generator)
```

The build artifacts are `smatinv_batched_test` and `libsmatinvbatched_adapter.so`.

## Operator Description

- Operator function:

    The SmatinvBatched operator computes the inverse matrices of real matrices, and the corresponding mathematical expression is:
    $$C A_{\mathrm{original}} = I$$
    where C is the output inverse matrix. The input is raw small matrices, and LU factorization and inversion are completed inside the API.

- Operator specification:

    <table>
    <tr>
        <td rowspan="1" align="center">Operator Type (OpType)</td>
        <td colspan="5" align="center">SmatinvBatched</td>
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
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The numbers of rows and columns of each square matrix, a Host scalar</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[batchSize]</td>
        <td align="center">Device pointer</td>
        <td align="left">A Device pointer array, with the pointed-to matrices being Device column-major raw matrices</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The column stride of each input matrix, lda≥max(1,n), a Host scalar</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">lda_inv</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The column stride of each output matrix, at least max(1,n), a Host scalar</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">batchSize</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">The number of matrices, a Host scalar</td>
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
        <td align="center">Ainv</td>
        <td align="center">[batchSize]</td>
        <td align="center">Device pointer</td>
        <td align="left">A Device pointer array, pointing to independent Device column-major inverse matrices</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[batchSize]</td>
        <td align="center">INT32</td>
        <td align="left">The actual Device status; 0 for success, positive for singular, and negative for a parameter error</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">Kernel Function Name</td>
        <td colspan="5" align="center">real_lu_small_kernel and real_lu_inverse_kernel</td>
    </tr>
    </table>

- Operator constraints:

  - This API takes raw matrices as the input, internally completes LU factorization with pivoting and inversion, and has no public pivot parameter.
  - Both input and output matrices use Device column-major order, with valid lda and lda_inv padding supported. Except for overlap between read-only input matrices, the validation ranges of the matrices, INFO, and the two Device pointer arrays must not overlap with each other; these non-overlapping ranges can be located at different positions of the same Device allocation.
  - Both the pointer array itself and the matrices it points to are on the Device; input matrices can be located in separate allocations.
  - n greater than 32 returns ACLSOLVER_STATUS_INVALID_VALUE; batchSize=0 returns successfully, and when n=0 and batchSize>0, 0 is written to all INFO slots.
  - The workspace is managed internally by the handle, and the computation API has no caller workspace parameter.

- Invocation implementation

    The adapter converts the compact Host row-major transport buffer into Device column-major order, and invokes the actual public API through `aclsolverSmatinvBatched`; after synchronization, it reads the actual output and INFO. Layout conversion, data transfer, and input restoration are completed outside the target performance collection interval.

    For the complete function prototype, memory capacity, and return codes, see the [SmatinvBatched API description](../../docs/en/smatinv_batched.md).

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
  bash build.sh --soc=ascend950 --ops=smatinv_batched --run
  ```

  The command builds the operator library, the adapter of this API, and the basic tests, and runs `smatinv_batched_test`. On success, the program prints a summary containing
  `smatinv_batched basic tests PASS`, and the build script prints `[PASS] smatinv_batched_test (basic functionality and boundaries)`.

- Running directly after building, with the device ID as the parameter:

  ```bash
  LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build/tests/smatinv_batched/smatinv_batched_test 0
  ```

- Building this directory independently, linking the fixed operator library:

  ```bash
  cmake -S tests/smatinv_batched -B build-smatinv_batched \
    -DOPS_SOLVER_LIBRARY="$PWD/build/libops_solver.so"
  cmake --build build-smatinv_batched -j8
  LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build-smatinv_batched/smatinv_batched_test 0
  ```
To link the fixed operator library at another location, replace `OPS_SOLVER_LIBRARY`; the CANN header files and ascendcl are located by the current environment.

### Official file sample

The batched direct inverse smoke cases have been migrated to the declared framework (`st/cases.json` + `st/golden.py`: two 3x3 matrices and two 16x16 matrices). Both `build.sh --run` and the CI smoke run generate the data (`tests/smatinv_batched/assets/data/`) through the common runner, execute the `--files` mode, and judge with the `inverse_residual` strategy (per-batch `A@Ainv≈I`, `np.isclose(rtol=atol=5e-3)`, the out-of-tolerance proportion of **each batch matrix** within `1e-4` (the budget applies per matrix independently, #1245), an all-zero inverse block is a hard failure). The no-argument basic-mode second execution is kept afterwards for the singular / tiny-size / leading-dimension-gap boundary guards. SmatinvBatched is the direct inverse entry (LU factorization and inversion happen inside the API), so the file cases skip the Device-side preparatory factorization. Manual run (from the repository root):

```bash
python3 tests/common/solver_smoke/runner.py --op smatinv_batched --build build --soc ascend950
```

The file-mode arguments are `--files n batch [device_id]`. The input file is the original matrix A ([batch,n,n] row-major): the test program converts each batch to Device column-major (packed with lda=ldc=n) and calls `aclsolverSmatinvBatched` through the Device pointer arrays. After synchronization every batch must report INFO=0; the inverses are converted back to row-major and written to `tests/smatinv_batched/assets/data/output/Ainv_gm.bin` for the runner's `inverse_residual` verdict.

`st/golden.py` delegates to the real batched inverse generator in `tests/utils/batched_inverse_fixture.py` (shared with sgetri_batched, `np.random.RandomState(42)` diagonally dominant), and produces no golden reference files — the verdict only relies on the original input and the Device inverse output.



> **CMake version requirement**: the `CMakeLists.txt` of this test directory explicitly declares `cmake_minimum_required(3.18)`, and uses the `REQUIRED` parameter (newly added in CMake 3.18) in `find_path`/`find_library`. Building `bash build.sh --run` that includes this test requires cmake >= 3.18 (see the dependency list in [Quick Installation](../../docs/en/install/quick_install.md)).

## Official Test Protocol Integration

`solver_adapter.h` keeps the official fixed v2 protocol definition. The descriptor declares `smatinvbatched`, `float32`,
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
