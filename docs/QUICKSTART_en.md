# Quick Start: Based on the ops-solver Repository

## Usage Notes

This guide aims to help you quickly get started with using CANN and the `ops-solver` operator repository. To help you quickly understand the full operator development process, the **cmatinv_batched** operator is used as the practice object. Operator source code is uniformly stored in the `src/<*operator name*>/` directory (for example, `src/cmatinv_batched/`, which contains host and kernel source files). The following uses the Ascend 950 hardware platform as an example.

> **Hardware support scope**: the `cmatinv_batched` operator used in this tutorial supports only the Ascend 950 series (verified on Ascend950PR). Non-950 platforms such as Atlas A2/A3 (910B/910C) are not supported. For details, see [CmatinvBatched Product Support](en/cmatinv_batched.md). Compilation on A2/A3 can succeed (no warnings at compile time), but the runtime returns `ACLSOLVER_STATUS_ARCH_MISMATCH` (status=8). **Successful compilation does not mean that the sample can run.** Other operators in the repository have different support scopes. Before compilation, check the "Product Support" section of the corresponding operator document or the [Operator List](api_list_en.md).

1. **[Environment Preparation](#environment-preparation)**: complete the software package installation and source code download. Details are not repeated here. For the quick start scenario, it is **recommended to use CANNLab, a Docker environment that provides Ascend 950, or a matching manually installed environment**, which is easy to install.

   > **Note**: CANNLab or Docker environments currently use the latest commercial release CANN package by default. To experience the latest capabilities of the master branch, manually install the CANN package, and ensure the software and source code versions match.

2. **[Compile and Run](#1-compile-and-run)**: compile and install the custom operator package, and quickly invoke operators.

3. **[Operator Development](#2-operator-development)**: experience the complete closed loop of development, compilation, and verification by modifying an existing operator Kernel.

4. **[Operator Debugging](#3-operator-debugging)**: master operator printing and performance data collection.

## Environment Preparation

**[Environment deployment](en/install/quick_install.md)**: complete the software package installation and source code download. The subsequent build commands in this guide always use `--soc=ascend950`. The Docker examples in the environment deployment document apply only to Atlas A2 (910B, image `9.0.0-910b`) and cannot be directly used for these 950 commands. If you use that Docker environment, use the build process and run package name matching 910B and its CANN version instead.

> **Note**: CANNLab or Docker environments currently use the latest commercial release CANN package by default. To experience the latest capabilities of the master branch, manually install the CANN package, and ensure the software and source code versions match.

Python dependencies (`numpy`, `scipy`, and so on; see `requirements.txt` in the repository root directory for the list) are used for test data generation and result verification. Run the following command in the source code root directory:

```bash
pip3 install -r requirements.txt
```

In a manually installed environment, you can also run `bash install_deps.sh` to install both system build dependencies and Python dependencies.

---

## 1. Compile and Run

The purpose of this phase is to **quickly experience the standard process of the project** and verify whether the environment can successfully compile, package, install, and run operator source code.

### 1. Compile the Library and the cmatinv_batched Tests

After the environment is ready (ensure the software and source code versions match), enter the environment and go to the source code root directory of the project, and compile the Solver library and the test project of the specified operator.

Use `--soc` to select the chip and `--ops` to select operators or test suites. The build includes common code and the dependencies of the selected operators and tests. For example, `sgetri_batched` pulls in `sgetri` and `sgetrf` and builds only the `sgetri_batched` test. Omit `--ops` to build the full library for the chip.

```bash
# One operator
bash build.sh --ops=sgetrs --soc=ascend910b
# Multiple operators
bash build.sh --ops=sgetrs,cgetrs --soc=ascend910b
# Full library
bash build.sh --soc=ascend910b
```

Separate names with commas. The script ignores duplicates and empty entries. If all entries are empty, it exits before cleaning `build/`. When invoking CMake directly, use `-DSOLVER_OPS="sgetrs;cgetrs"` to select library sources. Setting `TEST_NAMES` alone still selects only tests.

Use `--run` to run the selected tests or `--pkg` to package the selected library. **Partial and full builds share the same package name, library name and public headers.** Only the APIs compiled into the library are available at link time. Omit `--ops` to distribute a full package. The following command packages `cmatinv_batched`.

```bash
bash build.sh --pkg --soc=ascend950 --ops=cmatinv_batched
```

If the following information is displayed, the compilation succeeds.
```bash
Self-extractable archive "cann-950-ops-solver_9.0.0_linux-x86_64.run" successfully created.
```
After the compilation succeeds, the run package is stored in the build_out directory of the project root directory.

> **Note**: the actual naming rule of the run package is `cann-<SOC short name>-ops-solver_<version>_linux-<architecture>.run`. The SOC short name is determined by the `--soc` specified at build time (for example, ascend950 corresponds to `950`, and ascend910b corresponds to `910b`), and the architecture is the output of `uname -m` of the current system.

### 2. Install the Solver Operator Package

> **Note**: the run package must be installed with the `--install` parameter. Without parameters, it only displays help information and does not install. You can specify the installation directory with `--install-path=<path>`. The default installation path is `/usr/local/Ascend` for the root user and `~/Ascend` for a non-root user.
```bash
ARCH=$(uname -m)
./build_out/cann-950-ops-solver_9.0.0_linux-${ARCH}.run --install --quiet
```

To uninstall, use the `--uninstall` parameter of the same run package. The default path behavior is consistent with installation (`/usr/local/Ascend` for the root user and `~/Ascend` for a non-root user). No parameter is required when it is used together with the preceding installation example:
```bash
./build_out/cann-950-ops-solver_9.0.0_linux-${ARCH}.run --uninstall --quiet
```
Only when `--install-path=<path>` is explicitly specified during installation does uninstallation need the same path (for example, `--install-path=/opt/MyAscend`). Otherwise, uninstallation cannot find the manifest of this package in the default path.
Uninstallation removes only the header files (`cann_ops_solver*.h`), the `libops_solver*.so` / `libcholesky_simt*.so` library files, and the `share/info/ops_solver` metadata (version.info, install.sh, help.info) installed by this package. It does not affect the CANN toolkit or drivers.

After installation, user projects consume the artifacts in the following layout (using the default path as an example):

- Header files: `/usr/local/Ascend/cann/include/cann_ops_solver.h` and `cann_ops_solver_common.h` (add `-I/usr/local/Ascend/cann/include` during compilation);
- The main library is `/usr/local/Ascend/cann/lib64/libops_solver.so`. Ascend 950 builds that include the real Cholesky kernels also install `libcholesky_simt.so` in the same directory as a dependency of the main library.
- Runtime library search: `export LD_LIBRARY_PATH=/usr/local/Ascend/cann/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}` (or use rpath).

If the main library depends on `libcholesky_simt.so`, GNU ld may fail to locate the indirect dependency with `-L/usr/local/Ascend/cann/lib64 -lops_solver` alone and report
`libcholesky_simt.so, needed by libops_solver.so, not found` and `undefined reference to Cholesky::...`.
You must additionally use `-Wl,-rpath-link` to point at the installation directory and the CANN `lib64` (the `libascendcl.so` / `libruntime.so` etc. that the main library depends on are also there); `ASCEND_HOME_PATH` is the CANN installation directory:

```bash
g++ -std=c++17 sample.cpp \
    -I/usr/local/Ascend/cann/include -I"${ASCEND_HOME_PATH}/include" \
    -L/usr/local/Ascend/cann/lib64 -L"${ASCEND_HOME_PATH}/lib64" -lops_solver -lascendcl \
    -Wl,-rpath-link,/usr/local/Ascend/cann/lib64:"${ASCEND_HOME_PATH}/lib64"
```

### 3. Quick Verification: Run the Operator Sample

General run command format: `bash build.sh --soc=${soc_version} --ops=<operator name> --run`.

Taking the cmatinv_batched operator as an example, run the sample to verify whether the operator function works properly.

The following command automatically generates test data, then runs the test and verifies the result. By default, two groups of 3×3 matrices are generated, consistent with the default parameters of the test program.

```bash
bash build.sh --soc=ascend950 --ops=cmatinv_batched --run
```
The expected output includes the data generation prompt of step 1 and the `[Success]`/`[PASS]` conclusion of step 3, indicating that the operator library in the build directory has passed the sample verification (for the complete output, see "Run Result Example" below). `--run` preferentially loads the library compiled this time from `build/`. To verify the run package installed in the previous step, configure the header files, link libraries, and runtime search path in the installation directory for your user project as described in "Install the Solver Operator Package", and then run the project.

> **Test Summary tri-state semantics**: at the end of `--run`, three summary lines are output: Passed / Failed / **Skipped** —
> - **Passed**: the test binary is executed and the result verification passes;
> - **Failed**: the test binary fails to execute or the result verification fails. If the directory has neither `st/cases.json` nor `run_tests.sh`, on a non-950 SoC the `<op>_test` of a 950-specific data-script suite is not generated and is counted as **Skipped** per the next item (linking and invoking by yourself and receiving `ARCH_MISMATCH` is API behavior, not part of the `--run` summary);
> - **Skipped**: the current SoC does not meet the build conditions of the operator test — test suites that do not match the current SoC and **have neither `st/cases.json` nor `run_tests.sh`** (such as the `tests/cholesky` data-script suite) have a configure-phase WARNING gate (`<op>_test` is not generated, and `--run` records Skipped). Declarative smoke suites (those with `st/cases.json`) all go through the common runner: on a SoC mismatch the `requires_arch` gate skips them at run time (printing `[INFO] ... skip.` with exit code 0), and the `--run` summary records **Passed** — they do not appear in Skipped, but no test case is executed either. Operators using data scripts are recorded as Skipped when the generation or verification scripts are missing. If the expected test binary is missing and configure has no corresponding SoC skip prompt, it is recorded as Failed, and the command exit code is 1. **Exception**: `cgeqrf`, `cungqr`, `cunmqr`, `ccgels`, and `complex_qr` provide `run_tests.sh`, which performs Host-side ABI stub checks (`*_arch_mismatch`) on non-950 SoCs. Exit code 0 is recorded as **Passed**, and they do not appear in Skipped. For other cases, it is expected that tests of 950-specific operators on non-950 SoCs and tests of A2/A3 legacy operators on non-ascend910 SoCs (including ascend950 and ascend310p) are skipped (the operator APIs in the library can still be linked and invoked, and unsupported platforms return `ARCH_MISMATCH` or corresponding runtime errors). For details, see "Operator Coverage Overview of Each SoC" above and the "Product Support" section of each operator document.

> **Tip**: if compilation is complete and you only need to verify the function again, you can directly run the compiled binary without compiling again. After compilation, the test binary is located at `build/tests/<operator name>/<operator name>_test`.
>
> Note: `bash build.sh --run` cleans the generated test data (input/output/golden under `tests/<operator name>/data/` for legacy suites, under `tests/<operator name>/assets/data/` for declared smoke suites) after the test finishes. Before directly running the binary, you need to regenerate the data as in the following example (the parameters must be consistent with the invocation parameters of the test case; the test data generation and verification scripts depend on numpy/scipy. Before the first execution, complete the Python dependency installation in [Environment Preparation](#environment-preparation)):
>
> ```bash
> python3 tests/sgetrf/data/gen_data.py 32 32
> LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ./build/tests/sgetrf/sgetrf_test
> ```
>
> Operators that have moved into the declared smoke framework (`tests/<operator name>/st/cases.json`, e.g. spotrf, the cpotrf/cpotrs/cpotri family, sgetrs/cgetrs, cgetrf, and the inverse family cgetri/cgetri_batched/cmatinv_batched/sgetri) do not need manual data generation: the common runner performs the generation, execution and accuracy verdict. Before running the binary directly, execute `python3 tests/common/solver_smoke/runner.py --op <operator name> --build build --soc <SoC>` (or simply re-run `bash build.sh --run` from the repository root).
>
> The libraries have no RPATH/RUNPATH. To load the newly built library and its dependencies (such as `libcholesky_simt.so` on Ascend 950), set `LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}` when running the binary directly, just as `bash build.sh --run` does.
>
> The first parameter of the test binary is the **device ID** (default 0, see the device checklist in "Troubleshooting"):
> the parameters are `*device ID, matrix order n, batch size batch*` in order, and the last two must be consistent with
> the `*matrix order, batch size*` of the generated input (for declared suites, the case scalars in
> `st/cases.json`, rendered by the runner through the `argv` template). Passing only the shape (for example, `cmatinv_batched_test 4 8`) treats
> the order as the device ID, causing device opening failure or running with misaligned parameters on the wrong device.

## 2. Operator Development

The following describes the complete process of developing a Solver operator from scratch. For the complete steps, see [Operator Development Example](#operator-development-example) at the end of this document (including operator functions, modified files, new files, and Solver operator implementation and debugging script examples).

## 3. Operator Debugging

### 1. Printing

Use `AscendC::PRINTF` in Kernel code for debug printing: this API supports printing Scalar type data (such as integers, characters, and Booleans), and works for both Vector/Cube Kernels. To print Tensor content, use `DumpTensor`; for SIMT Kernels (`__simt_vf__`), use `AscendC::Simt::PRINTF`. After compiling and running, you can view the output in CANN logs (plog). For details, see "Operator Tuning APIs" in [Ascend C API Reference](https://hiascend.com/document/redirect/CannCommunityAscendCApi).

### 2. Performance Data Collection

Use the msprof tool for performance data collection. For details, see the [CANN performance data collection documentation](https://www.hiascend.com/document/detail/zh/canncommercial/700/inferapplicationdev/aclcppdevg/aclcppdevg_0000.html).

## 4. Troubleshooting

### 1. How to Locate Sample Failures

When running an operator sample (`bash build.sh --soc=<soc> --ops=<op> --run` or directly executing `build/tests/<op>/<op>_test`) fails, locate the problem in the following order:

1. First check the error code printed at exit, and compare it with the "Common Error Codes" table below;
2. For device-related errors, check the environment first (see "Device Checklist");
3. Enable CANN logs and rerun to obtain detailed device-side errors (see "Enable CANN Logs");
4. If the problem is still not located, submit the complete error code and logs to [Issues](https://gitcode.com/cann/ops-solver/issues).

**Common error codes**:

| Error Code | Macro Definition | Meaning | Locating Suggestion |
| --- | --- | --- | --- |
| 107001 | ACL_ERROR_RT_INVALID_DEVICEID | Invalid device ID | See the "Device Checklist" below. Usually the device is invisible or the device ID does not exist |
| 107000 | ACL_ERROR_RT_PARAM_INVALID | Invalid runtime parameter | Check the API input parameters |
| 100000 | ACL_ERROR_INVALID_PARAM | Invalid API parameter | Compare with the "Constraints" in the operator document (for example, the getri family requires 0 ≤ n ≤ 4096, and the getrs family requires n, nrhs ∈ [1, 8192]) |
| 507015 | ACL_ERROR_RT_AICORE_EXCEPTION | AI Core execution exception (kernel out-of-bounds access, and so on) | Open the plog to view the device-side root cause; confirm that the input satisfies the operator constraints |
| 507057 | ACL_ERROR_RT_SUSPECT_REMOTE_ERROR | Suspected remote error (usually an accompanying error of another root cause) | Find the **earliest** root cause error in the plog (commonly accompanying 507015) |

The preceding table lists the runtime error codes of the A2/A3 legacy APIs (returning `aclError`). The Ascend 950 C APIs such as `aclsolverCmatinvBatched` used for quick verification in this document return `aclsolverStatus_t` (`include/cann_ops_solver_common.h`). Compare them using the following table:

| Return Value | Value | Meaning | Locating Suggestion |
| --- | --- | --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 0 | Submitted (does not mean the asynchronous numerical computation succeeds) | Synchronize the stream before reading the output and info |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 1 | The handle is null (complex Cholesky family) or the library is not initialized | Check `aclsolverCreate` and the handle lifecycle |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | 2 | Internal buffer/workspace allocation fails | Check Device/Host memory and the workspace query result |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 3 | The parameters do not satisfy the constraints, or the device-scope validation of info fails | Compare with "Parameter Description" and "Constraints" in the operator document; for execution entry APIs, also check the negative info numbers |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | 4 | Host/Device memory copy or device memory access fails | Check whether the pointer is accessible Device memory, whether the capacity is sufficient, and whether it has been released; open the plog to view the device-side root cause |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 5 | Thread-level launch error | Open the plog to view the device-side root cause; confirm that the input satisfies the operator constraints |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 6 | Internal operations such as pointer attribute/range query fail | Check whether the pointer is accessible Device memory and whether the capacity is sufficient |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 7 | The current API does not support the passed configuration combination (shape, data type, and so on) | Compare with "Constraints" and "Product Support" in the operator document, and check the shape/dtype values |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 8 | The current library is not built for Ascend 950, or the SoC does not match the API | Check `--soc` against the "Operator Coverage Overview of Each SoC" |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | 9 | The handle is null (real family and LU/QR family) | Check `aclsolverCreate` and the handle lifecycle |
| `ACLSOLVER_STATUS_INVALID_ENUM` | 10 | An unsupported enum value is passed in (reserved: not returned by the current implementation) | Check the values of enum parameters such as uplo/trans/jobz/side |
| `ACLSOLVER_STATUS_UNKNOWN` | 11 | The backend returns an undefined status code (reserved: not returned by the current implementation) | Open the plog to view the device-side root cause, and submit the complete logs to the community for feedback |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | 12 | The IRS parameter object is null | Check that [`aclsolverDnIRSParamsCreate`](en/irs_params_create.md) succeeded and that the object is still valid |
| `ACLSOLVER_STATUS_IRS_PARAMS_INVALID` | 13 | Invalid IRS parameter setting | Check the [refinement method](en/irs_params_set_refinement_solver.md). The [inner limit](en/irs_params_set_max_iters_inner.md) must not exceed the [total limit](en/irs_params_set_max_iters.md) |
| `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE` | 14 | The iterative refinement solve failed | See the reason reported by `niter` and `dinfo` in [CCgesv](en/ccgesv.md) |
| `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED` | 15 | The IRS result object is null | Check that [`aclsolverDnIRSInfosCreate`](en/irs_infos.md) succeeded and that the object is still valid |

If either IRS tolerance setter returns `ACLSOLVER_STATUS_INVALID_VALUE` (3), call [`aclsolverDnIRSParamsSetSolverPrecisions`](en/irs_params_set_solver_precisions.md) to set a real or complex 32F or 64F main precision before retrying.

For the complete return values of each API, see the "Return Values" section of the corresponding operator page and [Common Cholesky Conventions](en/cholesky.md#common-api-conventions).

**Device checklist** (for device-related errors such as 107001):

- Run `npu-smi info`: can you see the chip? If not, the driver is not loaded or the container does not map the device;
- Container scenario: devices must be mapped when starting the container. You can refer to parameters such as `--device=/dev/davinci*` in the docker run example in [Environment deployment](en/install/quick_install.md);
- Confirm the device ID: the sample uses device 0 by default. If the actual device ID is not 0, append the device ID to the test command (for example, `./build/tests/cmatinv_batched/cmatinv_batched_test 1`), or specify visible devices through `ASCEND_RT_VISIBLE_DEVICES`;
- Confirm that the driver and CANN package versions match (`cat /usr/local/Ascend/driver/version.info`).

### 2. What to Fill in for --soc

The value of `--soc` must match the hardware platform. Check the chip model with `npu-smi info` and compare it with the following table (the default is `ascend910b` when `--soc` is not specified):

| Hardware Platform | --soc Value |
| --- | --- |
| Atlas A3 training series/inference series (Ascend 910C, model such as Ascend910_93xx) | `ascend910_93` |
| Atlas A2 training series/inference series (Ascend 910B, model such as Ascend910Bxx) | `ascend910b` |
| Ascend 950 series (model such as Ascend950PR_/Ascend950DT_) | `ascend950` |
| Atlas 200I/500 A2 inference products (Ascend 310P) | `ascend310p` |

### Operator Coverage Overview of Each SoC

(For detailed criteria, see the "Product Support" section of each operator document)

| --soc | Operator Coverage |
| --- | --- |
| `ascend950` | 950 contract operators (complex Cholesky/LU/QR, real/complex Jacobi SVD, real LU/QR, [syevj](en/syevj.md), [syevj_batched](en/syevj_batched.md), the Spotrf 950 API covered by `tests/cholesky`, and so on); the smoke suites of the A2/A3 legacy operators (sgetrs, cgetrs, the legacy API of `tests/spotrf`, cheevj) are all declarative (`st/cases.json`, `requires_arch: ["arch22"]`); during `--run` the common runner skips them at run time via `requires_arch` (printing `[INFO] ... skip.` with exit code 0), so the summary records **Passed** — these legacy APIs are not supported on 950 and no legacy test case is executed |
| `ascend910b` / `ascend910_93` | A2/A3 contract operators (sgetrs, cgetrs, the spotrf A2/A3 legacy API, cheevj, and so on); among the 950-specific operators, the declarative suites (complex Cholesky/LU/QR, batched inverse, sgetri, etc., gated by `requires_arch` in `st/cases.json`) and the package-runner operators are all skipped with exit code 0 during `--run`, and the summary records **Passed** (the `tests/cholesky` data-script suite is recorded as Skipped via the configure gate; the operator APIs in the library are built as unsupported stubs, and direct invocation returns `ARCH_MISMATCH`). Exceptions are `cgeqrf`, `cungqr`, `cunmqr`, `ccgels`, and `complex_qr`: their `run_tests.sh` performs Host-side ABI stub checks (`*_arch_mismatch`) on non-950, and exit code 0 is recorded as **Passed** |
| `ascend310p` | `build.sh` accepts this value (Atlas 200I/500 A2 inference, dav-2002), but **no operator page currently declares support for this platform** (the "Product Support" section of each operator page is × for Atlas 200I/500 A2). A2/A3 contract operators are not supported here. Do not select 310P as the platform for A2/A3 operators. During `--run`, the operators with declarative suites (those with `st/cases.json`) are skipped by the runner via `requires_arch` (exit code 0, recorded as **Passed**); the `tests/cholesky` data-script suite and other tests with **neither `st/cases.json` nor `run_tests.sh`** are gated by configure and recorded as **Skipped** (#742), while the `run_tests.sh` of `cgeqrf`, `cungqr`, `cunmqr`, `ccgels`, and `complex_qr` performs Host-side ABI stub checks and records **Passed**. Skipping the above suites on 310p is expected behavior |

**Note**: the first-generation Ascend 910A (Ascend910A/PremiumA/ProA, and so on) is not in the current support list. For the complete support list, see `SUPPORT_COMPUTE_UNIT_SHORT` in `build.sh`. If the model displayed by `npu-smi info` is not covered in the preceding table, confirm the product series in the product list of the [CANN official download center](https://www.hiascend.com/cann/download), and then select the `--soc` value against the supported prefixes of `build.sh`.

### 3. Enable CANN Logs

If the sample only prints error codes and the problem cannot be located, enable logs and rerun:

```bash
export ASCEND_GLOBAL_LOG_LEVEL=1        # 0=DEBUG (more detailed), 1=INFO, 2=WARN, 3=ERROR
export ASCEND_SLOG_PRINT_TO_STDOUT=1    # Print logs directly to the terminal
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ./build/tests/<op>/<op>_test
```

> **Note**: after `ASCEND_SLOG_PRINT_TO_STDOUT=1` is set, logs are output only to the terminal and are no longer written to plog files. To view the plog files stored on disk, remove this variable and rerun.

plog files are stored by category under `~/ascend/log` (`/root/ascend/log` for the root user). Sort by time to view the latest files, and focus on the **first** ERROR record:

- `run/plog`: run logs, recorded by default;
- `debug/plog`: debug logs. The recording level is controlled by `ASCEND_GLOBAL_LOG_LEVEL` (for example, 1 records INFO and above, and 0 records DEBUG and above).

---

## Operator Development Example

We use the CmatinvBatched operator (a batched complex matrix inversion operator) as an example to describe the main process of developing an operator based on the Solver library.
> **Note**: the current contract of CmatinvBatched is subject to `include/cann_ops_solver.h`: it returns `aclsolverStatus_t`, `A`/`Ainv` are Device-side pointer arrays (`const aclFloatComplex* const A[]`), and the value range of `n` is [0, 32]. Values out of the range directly return a parameter error and **do not** forward to CgetriBatched. This section retains the process demonstration from when the API was introduced. For the old prototypes and old constraints appearing in the text, refer to the current header file contract.
> **Note**: the code in the Host and Kernel sections of "Solver Operator Implementation" is a simplified teaching implementation for demonstrating the development process. It has no line-by-line correspondence with the real files under the current `src/cmatinv_batched/` (the community-optimized version: the Host is a thin parameter validation wrapper of the ComplexSolver framework, and the Kernel is the `complex_matinv` series kernels. See the [CmatinvBatched document](en/cmatinv_batched.md)). Use this section to learn the process, and refer to the in-repo implementation when comparing with the source code.


## Operator Functions

Compute the inverse matrices of batched complex matrices.

**Computation formula:**
$
A^{-1}A = I
$

where $A$ is a non-singular complex square matrix of order $n \times n$, and $I$ is the identity matrix of order $n$.

**Parameter description:**
- `n`: number of rows/columns of a single matrix A (square matrix)
- `A`: input batched complex matrices, with shape [batchSize, n, n]
- `Ainv`: output inverse matrices, with shape [batchSize, n, n]
- `batchSize`: number of batched matrices

**Operator constraints:**
- 0 ≤ n ≤ 32 (out-of-range values return a parameter error and do not forward to CgetriBatched)
- batchSize ≥ 0; the per-matrix status info is written back by the Device-side array

**Example:**
The input "A" is:
```
[2-2i, 1-i, 1-i, 1-i
 1-i, 2-2i, 1-i, 1-i
 1-i, 1-i, 2-2i, 1-i
 1-i, 1-i, 1-i, 2-2i]

[3-3i, 1-i, 1-i, 1-i
 1-i, 3-3i, 1-i, 1-i
 1-i, 1-i, 3-3i, 1-i
 1-i, 1-i, 1-i, 3-3i]
```

The input "n" is: 4
The input "batchSize" is: 2

After invoking the "aclsolverCmatinvBatched" operator, the output "Ainv" is:
```
[0.4+0.4i, -0.1-0.1i, -0.1-0.1i, -0.1-0.1i
 -0.1-0.1i, 0.4+0.4i, -0.1-0.1i, -0.1-0.1i
 -0.1-0.1i, -0.1-0.1i, 0.4+0.4i, -0.1-0.1i
 -0.1-0.1i, -0.1-0.1i, -0.1-0.1i, 0.4+0.4i]

[0.208+0.208i, -0.0417-0.0417i, -0.0417-0.0417i, -0.0417-0.0417i
 -0.0417-0.0417i, 0.208+0.208i, -0.0417-0.0417i, -0.0417-0.0417i
 -0.0417-0.0417i, -0.0417-0.0417i, 0.208+0.208i, -0.0417-0.0417i
 -0.0417-0.0417i, -0.0417-0.0417i, -0.0417-0.0417i, 0.208+0.208i]
```

## Modified Files

- Add the following operator API prototype to the `cann_ops_solver.h` file in the `include` directory:

    ```c++
    aclsolverStatus_t aclsolverCmatinvBatched(aclsolverHandle_t handle, int n, const aclFloatComplex* const A[],
                                          int lda, aclFloatComplex* const Ainv[], int lda_inv, int* info,
                                          int batchSize);
    ```

## New Files

- Add the directory `cmatinv_batched` under the `src` directory. This directory mainly stores the source code of the CmatinvBatched operator. The directory structure is as follows:

    ```txt
    cmatinv_batched
    ├── cmatinv_batched_host.cpp
    └── cmatinv_batched_kernel.cpp
    ```

- Add the directory `cmatinv_batched` under the `test` directory. This directory mainly stores the test code of the CmatinvBatched operator. The directory structure is as follows:

    ```txt
    cmatinv_batched
    ├── st
    |    ├── cases.json
    |    └── golden.py
    ├── cmatinv_batched_test.cpp
    ├── CMakeLists.txt
    └── README.md
    ```

    The smoke cases run through the declared framework (see "Operator Test Case Supplement" below): `st/cases.json` declares the cases and accuracy verdicts, `st/golden.py` builds the CPU-side inputs, and the common runner `tests/common/solver_smoke/runner.py` generates, executes and compares; the test data lives under `assets/data/` (untracked).

- Add the operator description document `cmatinv_batched.md` under the `docs/en` directory.

## Solver Operator Implementation

The implementation of the CmatinvBatched operator mainly includes the host-side implementation and the kernel-side implementation. The operator is implemented in direct kernel invocation mode. For the development process of directly-invoked kernel operators, see [Directly-Invoked Kernel Operator Development - Ascend Community](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_0056.html).

### Host-Side Development

The host side is responsible for parameter validation, data preparation, Tiling computation, and memory management. The core concepts of Tiling development: `TilingData`, `Workspace`, and so on. For details, see [Glossary - Ascend Community](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_00013.html).

#### cmatinv_batched_host.cpp

File path: `src/cmatinv_batched/cmatinv_batched_host.cpp`
Main functions: parameter validation, data preparation, Tiling computation, and memory management.

```c++
#include <cstdint>
#include <iostream>
#include <complex>
#include <vector>
#include <algorithm>
#include <iterator>
#include <securec.h>
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
#include "cann_ops_solver.h"
#include "../utils/assert.h"

#define GM_ADDR uint8_t*

// Declare the kernel function
extern void cmatinv_batched_kernel_do(GM_ADDR dA, GM_ADDR dUniReal,
                                      GM_ADDR dUniImag, GM_ADDR dOffset,
                                      GM_ADDR dAinv, GM_ADDR workSpace,
                                      GM_ADDR tilingGm, uint32_t numBlocks,
                                      void *stream);

// Constant definitions
static constexpr uint32_t COMPLEX_ELENUM = 2;
static constexpr uint32_t MAX_CORE_CNT = 40;
static constexpr uint32_t WORKSPACE_SIZE = 16 * 1024 * 1024;
static constexpr int32_t MATRIX_SHAPE_LIMIT = 32;
static constexpr int32_t MAX_MATRIX_SHAPE = 256;
static constexpr int32_t MAX_MATRIX_BATCH = 3000;
static constexpr int64_t DTYPE_COMPLEX64 = 1;
static constexpr int ELEMENT_NUM_PER_BLOCK = 8;
static constexpr int ELEMENT_NUM_PER_REPEAT = 64;
static constexpr uint32_t BASE_COMPLEX64_NUM = 8192; // 64kb / 8b
static constexpr uint32_t MAX_COMPUTE_NUM = 128; // max compute num per repeat

// Tiling data structure
struct CmatinvBatchedTilingData {
    uint32_t dtype;              // Data type. 1 indicates COMPLEX64
    uint32_t n;                  // Matrix dimension
    uint32_t startOffset[40];    // Start offset of each core
    uint32_t calNum[40];         // Number of matrices to be computed by each core
};

// Compute the tiling data and evenly distribute the batched matrices to multiple AI cores for parallel processing
CmatinvBatchedTilingData CalTilingData(uint32_t vecCoreNum, uint32_t dtype, uint32_t n, uint32_t batchSize)
{
    CmatinvBatchedTilingData tilingData;
    // Limit the number of cores to 40 at most
    if (vecCoreNum == 0) {
        vecCoreNum = 1;
    }
    vecCoreNum = vecCoreNum > MAX_CORE_CNT ? MAX_CORE_CNT : vecCoreNum;
    vecCoreNum = (vecCoreNum == 0) ? 1 : vecCoreNum;

    // Initialize the tiling data
    for (uint32_t i = 0; i < MAX_CORE_CNT; i++) {
        tilingData.startOffset[i] = 0;
        tilingData.calNum[i] = 0;
    }

    // Compute the number of matrices processed by each core
    uint32_t matPerCore = batchSize / vecCoreNum;
    uint32_t remainMatNum = batchSize % vecCoreNum;

    if (matPerCore == 0) {
        // If the number of matrices is less than the number of cores, assign one matrix to each core
        for (uint32_t i = 0; i < remainMatNum; i++) {
            tilingData.calNum[i] = 1;
            tilingData.startOffset[i] = i * n * n * COMPLEX_ELENUM;
        }
    } else {
        // Evenly distribute matrices to all cores
        uint32_t currComputeNum;
        uint32_t currOffset = 0;
        for (uint32_t i = 0; i < vecCoreNum; i++) {
            if (i < remainMatNum) {
                currComputeNum = matPerCore + 1;
            } else {
                currComputeNum = matPerCore;
            }
            tilingData.calNum[i] = currComputeNum;
            tilingData.startOffset[i] = currOffset;
            currOffset += currComputeNum * n * n * COMPLEX_ELENUM;
        }
    }
    tilingData.dtype = dtype;
    tilingData.n = n;

    return tilingData;
}

// Note: The following is an early implementation example of this API (including the deprecated CgetriBatched forwarding path). The current implementation is based on the ComplexSolver framework. The contract is subject to include/cann_ops_solver.h.
aclError aclsolverCmatinvBatched(aclsolverHandle_t handle, const int64_t n, std::complex<float> *A,
                                 const int64_t lda, std::complex<float> *Ainv,
                                 const int64_t lda_inv, int32_t *info,
                                 int64_t batchSize) {
    // Obtain the stream bound to the handle
    aclrtStream stream = nullptr;
    if (handle != nullptr) {
        aclsolverGetStream(handle, &stream);
    }

    if (n > MATRIX_SHAPE_LIMIT) {
        LOG_PRINT("CmatinvBatched only supports n ≤ 32. For n > 32, use CgetriBatched instead.\n");
        return aclsolverCgetriBatched(handle, n, A, lda, Ainv, lda_inv, info, batchSize);
    }

    // Obtain the number of device cores. Here the cube cores are obtained. GetCoreNumAiv can obtain vector cores
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t numBlocks = 0;
    if (ascendcPlatform != nullptr) {
        numBlocks = ascendcPlatform->GetCoreNumAic();
    }

    // Parameter validation
    SOLVER_ECHECK(n > 0 && batchSize > 0, "CmatinvBatched get n <= 0 || batchSize <= 0.", ACL_ERROR_INVALID_PARAM);
    SOLVER_ECHECK(n <= MAX_MATRIX_SHAPE && batchSize <= MAX_MATRIX_BATCH,
                  "CmatinvBatched get n <= 256 || batchSize <= 3000.",
                  ACL_ERROR_INVALID_PARAM);

    // Compute auxiliary parameters required for operator kernel computation
    uint32_t N = static_cast<uint32_t>(n);
    uint32_t alignedN = (N + (ELEMENT_NUM_PER_BLOCK - 1)) / ELEMENT_NUM_PER_BLOCK * ELEMENT_NUM_PER_BLOCK;

    uint32_t computeNumPerRepeat = BASE_COMPLEX64_NUM / (N * alignedN);
    computeNumPerRepeat = std::min(computeNumPerRepeat, MAX_COMPUTE_NUM);
    computeNumPerRepeat = computeNumPerRepeat / ELEMENT_NUM_PER_BLOCK * ELEMENT_NUM_PER_BLOCK;

    // Prepare identity matrix data
    std::vector<float> uniMatRealData(N * alignedN, 0.0f);
    std::vector<float> uniMatImagData(N * alignedN, 0.0f);
    for (uint32_t rowIdx = 0; rowIdx < N; rowIdx++) {
        for (uint32_t colIdx = 0; colIdx < alignedN; colIdx++) {
            if (rowIdx == colIdx) {
                uniMatRealData[alignedN * rowIdx + colIdx] = 1.0f;
            } else {
                uniMatRealData[alignedN * rowIdx + colIdx] = 0.0f;
            }
            uniMatImagData[alignedN * rowIdx + colIdx] = 0.0f;
        }
    }

    std::vector<float> uniBatchRealData(N * alignedN * computeNumPerRepeat, 0.0f);
    std::vector<float> uniBatchImagData(N * alignedN * computeNumPerRepeat, 0.0f);
    errno_t rc;
    for (uint32_t i = 0; i < computeNumPerRepeat; i++) {
        rc = memcpy_s(static_cast<float *>(uniBatchRealData.data() + N * alignedN * i),
            N * alignedN * sizeof(float), uniMatRealData.data(), N * alignedN * sizeof(float));
        SOLVER_ECHECK(rc == EOK, "Repeat uniMatRealData by memcpy_s failed.", ACL_ERROR_INTERNAL_ERROR);
        rc = memcpy_s(static_cast<float *>(uniBatchImagData.data() + N * alignedN * i),
            N * alignedN * sizeof(float), uniMatImagData.data(), N * alignedN * sizeof(float));
        SOLVER_ECHECK(rc == EOK, "Repeat uniMatImagData by memcpy_s failed.", ACL_ERROR_INTERNAL_ERROR);
    }

    uint32_t offsetSize = N * alignedN * computeNumPerRepeat * 2;
    offsetSize = (offsetSize + (ELEMENT_NUM_PER_REPEAT - 1)) / ELEMENT_NUM_PER_REPEAT * ELEMENT_NUM_PER_REPEAT;
    std::vector<uint32_t> offsetData(offsetSize, 0);
    uint32_t k = 0;
    uint32_t realBase = 0;
    uint32_t imagBase = 32 * 1024;
    for (uint32_t batchIdx = 0; batchIdx < computeNumPerRepeat; batchIdx++) {
        for (uint32_t rowIdx = 0; rowIdx < N; rowIdx++) {
            for (uint32_t colIdx = 0; colIdx < N; colIdx++) {
                offsetData[k++] = realBase + sizeof(uint32_t) * (batchIdx * alignedN * N + alignedN * rowIdx + colIdx);
                offsetData[k++] = imagBase + sizeof(uint32_t) * (batchIdx * alignedN * N + alignedN * rowIdx + colIdx);
            }
        }
    }

    // Allocate device memory
    uint8_t *d_A = nullptr;
    uint8_t *d_Ainv = nullptr;
    uint8_t *d_info = nullptr;
    uint8_t *d_UniReal = nullptr;
    uint8_t *d_UniImag = nullptr;
    uint8_t *d_Offset = nullptr;

    auto sizeA = batchSize * n * n * sizeof(std::complex<float>);
    auto sizeAinv = batchSize * n * n * sizeof(std::complex<float>);
    auto sizeinfo = batchSize * sizeof(int32_t);
    auto sizeUniReal = N * alignedN * computeNumPerRepeat * sizeof(float);
    auto sizeUniImag = N * alignedN * computeNumPerRepeat * sizeof(float);
    auto sizeOffset = offsetSize * sizeof(uint32_t);

    CHECK_ACLRT(aclrtMalloc((void **)&d_A, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_Ainv, sizeAinv, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_info, sizeinfo, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_UniReal, sizeUniReal, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_UniImag, sizeUniImag, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_Offset, sizeOffset, ACL_MEM_MALLOC_HUGE_FIRST));

    // Copy data to the Device
    uint8_t *hostA = reinterpret_cast<uint8_t *>(A);
    uint8_t *hostAinv = reinterpret_cast<uint8_t *>(Ainv);
    uint8_t *hostinfo = reinterpret_cast<uint8_t *>(info);
    uint8_t *hostUniReal = reinterpret_cast<uint8_t *>(uniBatchRealData.data());
    uint8_t *hostUniImag = reinterpret_cast<uint8_t *>(uniBatchImagData.data());
    uint8_t *hostOffset = reinterpret_cast<uint8_t *>(offsetData.data());

    CHECK_ACLRT(aclrtMemcpy(d_A, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_Ainv, sizeAinv, hostAinv, sizeAinv, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_info, sizeinfo, hostinfo, sizeinfo, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_UniReal, sizeUniReal, hostUniReal, sizeUniReal, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_UniImag, sizeUniImag, hostUniImag, sizeUniImag, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_Offset, sizeOffset, hostOffset, sizeOffset, ACL_MEMCPY_HOST_TO_DEVICE));

    // Compute the tiling data and copy it to the Device
    CmatinvBatchedTilingData tiling = CalTilingData(numBlocks, DTYPE_COMPLEX64, n, batchSize);
    uint8_t *tilingDevice = nullptr;
    CHECK_ACLRT(aclrtMalloc((void **)&tilingDevice, sizeof(CmatinvBatchedTilingData), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMemcpy(tilingDevice, sizeof(CmatinvBatchedTilingData),
                            &tiling, sizeof(CmatinvBatchedTilingData),
                            ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate the workSpace
    uint8_t *workSpace = nullptr;
    CHECK_ACLRT(aclrtMalloc((void **)&workSpace, WORKSPACE_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));

    // Fixed usage. Invoke the kernel
    cmatinv_batched_kernel_do(d_A, d_UniReal, d_UniImag, d_Offset, d_Ainv, workSpace, tilingDevice, numBlocks, stream);
    aclrtSynchronizeStream(stream);

    // Copy the result back to the host
    CHECK_ACLRT(aclrtMemcpy(hostAinv, sizeAinv, d_Ainv, sizeAinv, ACL_MEMCPY_DEVICE_TO_HOST));

    // Release device memory
    aclrtFree(d_A);
    aclrtFree(d_UniReal);
    aclrtFree(d_UniImag);
    aclrtFree(d_Offset);
    aclrtFree(d_Ainv);
    aclrtFree(workSpace);
    aclrtFree(tilingDevice);

    return ACL_SUCCESS;
}
```

### Kernel-Side Development

The kernel side performs the actual matrix inversion computation. For kernel-related concepts such as `Compute`, `CopyIn`, and `CopyOut`, see [Glossary - Ascend Community](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_00013.html).

### cmatinv_batched_kernel.cpp

File path: `src/cmatinv_batched/cmatinv_batched_kernel.cpp`
Main functions: kernel function entry, parses the tiling data and invokes the operator class; defines the CmatinvBatchedAIV template class and implements the core algorithm of matrix inversion.

#### Kernel Function Entry

```c++
__global__ __aicore__ void
cmatinv_batched_kernel(GM_ADDR dA, GM_ADDR dUniReal, GM_ADDR dUniImag,
                       GM_ADDR dOffset, GM_ADDR dAinv, GM_ADDR workSpace,
                       GM_ADDR tilingGm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // Parse the data type
    auto tilingBuf = reinterpret_cast<__gm__ uint8_t *>(tilingGm);
    uint32_t dtype = (*(__gm__ uint32_t *)((__gm__ uint8_t *)tilingBuf));

    // Select different template instances based on the data type
    if (dtype > 0) {
        CmatinvBatched::CmatinvBatchedAIV<float> op;
        op.Init(dA, dUniReal, dUniImag, dOffset, dAinv, workSpace, tilingGm);
        op.Process();
    } else {
        CmatinvBatched::CmatinvBatchedAIV<half> op;
        op.Init(dA, dUniReal, dUniImag, dOffset, dAinv, workSpace, tilingGm);
        op.Process();
    }
}

// Kernel invocation wrapper function
void cmatinv_batched_kernel_do(GM_ADDR dA, GM_ADDR dUniReal, GM_ADDR dUniImag,
                               GM_ADDR dOffset, GM_ADDR dAinv,
                               GM_ADDR workSpace, GM_ADDR tilingGm,
                               uint32_t numBlocks, void *stream) {
    cmatinv_batched_kernel<<<numBlocks, nullptr, stream>>>(dA, dUniReal, dUniImag, dOffset, dAinv, workSpace, tilingGm);
}
```

#### Operator Kernel Function Implementation

```c++
#include <cstdint>
#include "kernel_operator.h"

using namespace AscendC;

namespace CmatinvBatched {

constexpr uint32_t BYTENUM_BLOCK = 32;
constexpr uint32_t BYTENUM_REPEAT = 256;

constexpr uint32_t COMPLEX_ELENUM = 2;
constexpr uint32_t MAX_CORE_CNT = 40;

constexpr uint32_t ELENUM_BLOCK_FP32 = 8;
constexpr uint32_t ELENUM_REPEAT_FP32 = 64;
constexpr uint32_t ELENUM_BLOCK_FP16 = 16;
constexpr uint32_t ELENUM_REPEAT_FP16 = 128;

constexpr uint32_t BASE_SIZE_ONE_ITERATION = 64 * 1024; // 64 kb
constexpr uint32_t BASE_COMPLEX64_NUM = BASE_SIZE_ONE_ITERATION / sizeof(float) / COMPLEX_ELENUM; // 8192
constexpr uint32_t MAX_BATCH_NUM = 128;
constexpr uint32_t MAX_STRIDE_NUM = 255;
constexpr uint32_t MAX_REPEAT_NUM = 255;
constexpr uint32_t MAX_UBUF_SIZE = 192 * 1024; // 192kb

template <typename T>
class CmatinvBatchedAIV {
public:
    __aicore__ inline CmatinvBatchedAIV(){};
    __aicore__ inline void Init(GM_ADDR dA, GM_ADDR dUniReal, GM_ADDR dUniImag,
        GM_ADDR dOffset, GM_ADDR dAinv, GM_ADDR workSpace, GM_ADDR tilingGm);

    __aicore__ inline void InitUbuf();
    __aicore__ inline void InitTempUbuf(LocalTensor<float> ubufLocal, uint32_t allocOffset);
    __aicore__ inline void ParseTilingData(GM_ADDR tilingGm);

    __aicore__ inline void Process();
    __aicore__ inline void SingleProcess();

    __aicore__ inline void CopyCmatBatchGmToUb(LocalTensor<T> dst,
        GlobalTensor<T> src, uint32_t matColSize, uint32_t batchSize);
    __aicore__ inline void CopyUniMatBatchGmToUb(LocalTensor<float> dst, GlobalTensor<float> src,
        uint32_t matColSize, uint32_t batchSize, uint32_t isComplex);
    __aicore__ inline void CopyVecGmToUbUint32(LocalTensor<uint32_t> dst,
        GlobalTensor<uint32_t> src, uint32_t len);
    __aicore__ inline void CopyVecGmToUb(LocalTensor<float> dst,
        GlobalTensor<float> src, uint32_t len);
    __aicore__ inline void CopyVecUbToGm(GlobalTensor<T> dst,
        LocalTensor<T> src, uint32_t len);

    __aicore__ inline void ComputeComplexScalarOffset();
    __aicore__ inline void PrepareDataForHalf(uint32_t matColSize, uint32_t batchSize);
    __aicore__ inline void SeparateComplexMat();
    __aicore__ inline void CollectScalarSingle(LocalTensor<float> collectDst, uint32_t sOffset);
    __aicore__ inline void ComplexScalarDiv();

    __aicore__ inline void RealScalarVecBatchMul(LocalTensor<float> dst,
        LocalTensor<float> src0, LocalTensor<float> src1, uint32_t oneMatOffset);
    __aicore__ inline void RealScalarVecBatchSub(LocalTensor<float> dst,
        LocalTensor<float> src, uint32_t oneMatOffset);
    __aicore__ inline void RealVecScalarBatchDiv(LocalTensor<float> dst,
        LocalTensor<float> src0, LocalTensor<float> src1, uint32_t oneMatOffset);

    __aicore__ inline void ComplexScalarVecBatchMul(LocalTensor<float> matReal,
        LocalTensor<float> matImag, uint32_t oneMatOffset);
    __aicore__ inline void ComputeAndUpdateAj(LocalTensor<float> AjReal,
        LocalTensor<float> AjImag, uint32_t oneMatOffset);
    __aicore__ inline void ComplexVecScalarBatchDiv(LocalTensor<float> vecReal,
        LocalTensor<float> vecImag, uint32_t oneMatOffset);
    __aicore__ inline void ComplexCombinationAndCopyout(uint32_t outOffset, uint32_t batchSize);

private:
    static constexpr bool IS_FLOAT = IsSameType<T, float>::value;  // half or float

    TPipe pipe;

    GlobalTensor<T> inAGM;
    GlobalTensor<float> uniRealGM;
    GlobalTensor<float> uniImagGM;
    GlobalTensor<uint32_t> offsetGM;
    GlobalTensor<T> outGM;
    GlobalTensor<float> workGM;

    TBuf<QuePosition::VECCALC> uBuf;

    // main buf
    LocalTensor<float> invSepLocal;
    LocalTensor<float> invRealLocal;
    LocalTensor<float> invImagLocal;
    LocalTensor<float> matSepLocal;
    LocalTensor<float> matRealLocal;
    LocalTensor<float> matImagLocal;
    LocalTensor<float> matInLocal;

    // temp buf
    LocalTensor<float> preLocal;
    LocalTensor<float> preRealLocal;
    LocalTensor<float> preImagLocal;
    LocalTensor<float> afterLocal;
    LocalTensor<float> afterRealLocal;
    LocalTensor<float> afterImagLocal;
    LocalTensor<float> resLocal;
    LocalTensor<float> resRealLocal;
    LocalTensor<float> resImagLocal;

    LocalTensor<float> scalarTempLocal;
    LocalTensor<float> scalarBrcbLocal;
    LocalTensor<float> scalarBrcbRealLocal;
    LocalTensor<float> scalarBrcbImagLocal;
    LocalTensor<float> scalarBrcbAugLocal;

    LocalTensor<float> updateTempRealLocal;
    LocalTensor<float> updateTempImagLocal;
    LocalTensor<float> updateTempAugRealLocal;
    LocalTensor<float> updateTempAugImagLocal;

    LocalTensor<uint32_t> collectScalarOffsetLocal;
    LocalTensor<uint32_t> complexCombineOffsetLocal;

    uint32_t n = 0;
    uint32_t offset = 0;
    uint32_t calNum = 0;

    uint32_t alignedComplexMatSize = 0;
    uint32_t batchNumPerRepeat = 0;
    uint32_t oneMatUbOffsetFp32 = 0;

    int32_t coreIdx;
};

template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::Init(
    GM_ADDR dA, GM_ADDR dUniReal, GM_ADDR dUniImag,
    GM_ADDR dOffset, GM_ADDR dAinv, GM_ADDR workSpace, GM_ADDR tilingGm)
{
    SetMaskNorm();
    SetAtomicNone();

    this->coreIdx = GetBlockIdx();

    ParseTilingData(tilingGm);

    this->inAGM.SetGlobalBuffer((__gm__ T *)dA);
    this->uniRealGM.SetGlobalBuffer((__gm__ float *)dUniReal);
    this->uniImagGM.SetGlobalBuffer((__gm__ float *)dUniImag);
    this->offsetGM.SetGlobalBuffer((__gm__ uint32_t *)dOffset);
    this->outGM.SetGlobalBuffer((__gm__ T *)dAinv);

    this->workGM.SetGlobalBuffer((__gm__ float *)workSpace);

    InitUbuf();
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::InitUbuf()
{
    /*
        can process 64kb one time,
        can be 8 * 32 * 32 ~ 128 * 8 * 8 ~ 512 * 2 * 8 (complex64 num)
        the batch size ranges [8, 512]
        the size of matrix ranges [2, 32]
    */
    this->alignedComplexMatSize = (this->n + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32 * ELENUM_BLOCK_FP32;

    this->batchNumPerRepeat = BASE_COMPLEX64_NUM / (this->n * this->alignedComplexMatSize); // [8, 512]
    if (this->batchNumPerRepeat > MAX_BATCH_NUM) {
        this->batchNumPerRepeat = MAX_BATCH_NUM;
    }
    this->batchNumPerRepeat = this->batchNumPerRepeat / ELENUM_BLOCK_FP32 * ELENUM_BLOCK_FP32;

    // offset of one matrix in ub, mat_size x matAlignedSize, 8 * 8 = 64
    this->oneMatUbOffsetFp32 = this->n * this->alignedComplexMatSize;

    this->pipe.InitBuffer(this->uBuf, MAX_UBUF_SIZE);
    LocalTensor<float> ubufLocal = uBuf.Get<float>();

    // init main buf
    uint32_t allocOffset = 0;
    this->invSepLocal = ubufLocal[allocOffset]; // 64kb
    this->invRealLocal = ubufLocal[allocOffset]; // 32kb
    allocOffset += BASE_COMPLEX64_NUM;
    this->invImagLocal = ubufLocal[allocOffset]; // 32kb
    allocOffset += BASE_COMPLEX64_NUM;
    this->matSepLocal = ubufLocal[allocOffset]; // 64kb
    this->matRealLocal = ubufLocal[allocOffset]; // 32kb
    allocOffset += BASE_COMPLEX64_NUM;
    this->matImagLocal = ubufLocal[allocOffset]; // 32kb
    allocOffset += BASE_COMPLEX64_NUM;
    this->matInLocal = ubufLocal[allocOffset]; // 64kb

    // reuse mat sep addr for saving complex combination offset
    this->complexCombineOffsetLocal = this->matSepLocal.template ReinterpretCast<uint32_t>();

    // init temp buf, reuse mat in buf
    InitTempUbuf(ubufLocal, allocOffset);
}

template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::InitTempUbuf(LocalTensor<float> ubufLocal, uint32_t allocOffset)
{
    uint32_t alignedBatchSize = (this->batchNumPerRepeat +
        ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32 * ELENUM_REPEAT_FP32; // 256 bytes

    this->collectScalarOffsetLocal = ubufLocal[allocOffset].template ReinterpretCast<uint32_t>();
    allocOffset += alignedBatchSize * COMPLEX_ELENUM; // 512 bytes
    this->preLocal = ubufLocal[allocOffset]; // 1kb ~ 4kb, 1kb
    this->preRealLocal = ubufLocal[allocOffset]; // num of alignedBatchSize scalar
    allocOffset += alignedBatchSize; // 256 bytes
    this->preImagLocal = ubufLocal[allocOffset]; // num of alignedBatchSize scalar
    allocOffset += alignedBatchSize; // 256 bytes

    this->afterLocal = ubufLocal[allocOffset]; // 1kb ~ 4kb, 1kb
    this->afterRealLocal = ubufLocal[allocOffset];
    allocOffset += alignedBatchSize; // 256 bytes
    this->afterImagLocal = ubufLocal[allocOffset];
    allocOffset += alignedBatchSize; // 256 bytes

    this->resLocal = ubufLocal[allocOffset]; // 1kb ~ 4kb, 1kb
    this->resRealLocal = ubufLocal[allocOffset];
    allocOffset += alignedBatchSize; // 256 bytes
    this->resImagLocal = ubufLocal[allocOffset];
    allocOffset += alignedBatchSize; // 256 bytes
    this->scalarTempLocal = ubufLocal[allocOffset]; // 512bytes ~ 2kb, 512 bytes
    allocOffset += alignedBatchSize; // 256 bytes

    uint32_t brcbEleNum = alignedBatchSize * ELENUM_BLOCK_FP32 * COMPLEX_ELENUM; // 64 * 32 * 2 = 4kb
    this->scalarBrcbLocal = ubufLocal[allocOffset]; // 4 ~ 32 kb, 4kb
    this->scalarBrcbRealLocal = ubufLocal[allocOffset]; // 4 ~ 32 kb, 4kb
    allocOffset += brcbEleNum; // 4kb
    this->scalarBrcbImagLocal = ubufLocal[allocOffset]; // 4 ~ 32 kb, 4kb
    allocOffset += brcbEleNum; // 4kb
    this->scalarBrcbAugLocal = ubufLocal[allocOffset]; // 4 ~ 32 kb, 4kb
    allocOffset += brcbEleNum; // 4kb

    uint32_t updateTempEleNum = this->alignedComplexMatSize * this->batchNumPerRepeat; // 8kb
    this->updateTempRealLocal = ubufLocal[allocOffset]; // 4kb
    allocOffset += updateTempEleNum; // 8kb
    this->updateTempImagLocal = ubufLocal[allocOffset]; // 4kb
    allocOffset += updateTempEleNum; // 8kb
    this->updateTempAugRealLocal = ubufLocal[allocOffset]; // 4kb
    this->updateTempAugImagLocal = ubufLocal[allocOffset]; // 4kb
}

template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ParseTilingData(GM_ADDR tilingGm)
{
    // skip dtype
    uint32_t locId = 1;
    auto tilingBuf = reinterpret_cast<__gm__ uint8_t *>(tilingGm);
    this->n = (*(__gm__ uint32_t *)((__gm__ uint8_t *)tilingBuf + locId * sizeof(uint32_t))); // num of complex elements
    locId++;
    this->offset = (*(
        __gm__ uint32_t *)((__gm__ uint8_t *)tilingBuf + locId * sizeof(uint32_t) + sizeof(uint32_t) * this->coreIdx));
    locId += MAX_CORE_CNT;
    this->calNum = (*(
        __gm__ uint32_t *)((__gm__ uint8_t *)tilingBuf + locId * sizeof(uint32_t) + sizeof(uint32_t) * this->coreIdx));
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::Process()
{
    auto eventId = EVENT_ID0;
    uint32_t overallRepeatTime = this->calNum / this->batchNumPerRepeat;
    uint32_t remainBatchNum = this->calNum % this->batchNumPerRepeat;
    if (remainBatchNum > 0) {
        overallRepeatTime++;
    }

    uint32_t batchOffset = this->batchNumPerRepeat * this->n * this->n * COMPLEX_ELENUM;
    uint32_t currentBatchSize = this->batchNumPerRepeat;
    uint32_t currOffset = this->offset;
    for (uint32_t i = 0; i < overallRepeatTime; i++) {
        SetFlag<HardEvent::MTE3_MTE2>(eventId);
        WaitFlag<HardEvent::MTE3_MTE2>(eventId);

        if (remainBatchNum > 0 && i == overallRepeatTime - 1) {
            currentBatchSize = remainBatchNum;
        }

        // copy A batch
        if constexpr (IS_FLOAT) {
            LocalTensor<T> inLocal = this->matInLocal.template ReinterpretCast<T>();
            CopyCmatBatchGmToUb(inLocal, this->inAGM[currOffset], this->n * COMPLEX_ELENUM, currentBatchSize);
        } else {
            LocalTensor<T> inLocal = this->matSepLocal.template ReinterpretCast<T>();
            CopyCmatBatchGmToUb(inLocal, this->inAGM[currOffset], this->n * COMPLEX_ELENUM, currentBatchSize);

            SetFlag<HardEvent::MTE2_V>(eventId);
            WaitFlag<HardEvent::MTE2_V>(eventId);

            PrepareDataForHalf(this->n * COMPLEX_ELENUM, currentBatchSize);
        }

        // uni real part, uni imag part
        CopyUniMatBatchGmToUb(this->invRealLocal, this->uniRealGM, this->alignedComplexMatSize, currentBatchSize, 0);
        CopyUniMatBatchGmToUb(this->invImagLocal, this->uniImagGM, this->alignedComplexMatSize, currentBatchSize, 0);

        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);

        SingleProcess();

        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);

        // copy out
        ComplexCombinationAndCopyout(currOffset, currentBatchSize);
        currOffset += batchOffset;
    }
    PipeBarrier<PIPE_ALL>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::SingleProcess()
{
    // complex separation
    SeparateComplexMat();
    PipeBarrier<PIPE_ALL>();

    ComputeComplexScalarOffset();
    PipeBarrier<PIPE_ALL>();
    for (uint16_t elementIdx = 0; elementIdx < this->n; elementIdx++) {
        // iterate diagonal elements
        // collect diagonal element, e.g., aii
        uint32_t preOffset = elementIdx * this->alignedComplexMatSize + elementIdx;
        CollectScalarSingle(this->preLocal, preOffset);

        uint32_t eleOffset = elementIdx * this->alignedComplexMatSize;
        LocalTensor<float> tmpAiReal = this->matRealLocal[eleOffset];
        LocalTensor<float> tmpAiImag = this->matImagLocal[eleOffset];
        LocalTensor<float> tmpAiInvReal = this->invRealLocal[eleOffset];
        LocalTensor<float> tmpAiInvImag = this->invImagLocal[eleOffset];

        for (uint16_t rowIdx = 0; rowIdx < this->n; rowIdx++) {
            // iterate elements in i-th column except aii
            if (rowIdx == elementIdx) {
                continue;
            }

            uint32_t rowOffset = rowIdx * this->alignedComplexMatSize;
            LocalTensor<float> tmpAjReal = this->matRealLocal[rowOffset];
            LocalTensor<float> tmpAjImag = this->matImagLocal[rowOffset];
            LocalTensor<float> tmpAjInvReal = this->invRealLocal[rowOffset];
            LocalTensor<float> tmpAjInvImag = this->invImagLocal[rowOffset];

            // suppose the collected element is aji
            uint32_t afterOffset = rowIdx * this->alignedComplexMatSize + elementIdx;
            CollectScalarSingle(this->afterLocal, afterOffset);
            PipeBarrier<PIPE_V>();

            ComplexScalarDiv();
            PipeBarrier<PIPE_V>();

            // compute and update A[j,:] = A[j,:] - (aji / aii) * A[i,:]
            // (aji / aii) * A[i,:]
            ComplexScalarVecBatchMul(tmpAiReal, tmpAiImag, this->oneMatUbOffsetFp32);
            PipeBarrier<PIPE_V>();

            ComputeAndUpdateAj(tmpAjReal, tmpAjImag, this->oneMatUbOffsetFp32);
            PipeBarrier<PIPE_V>();

            // update inv
            ComplexScalarVecBatchMul(tmpAiInvReal, tmpAiInvImag, this->oneMatUbOffsetFp32);
            PipeBarrier<PIPE_V>();

            ComputeAndUpdateAj(tmpAjInvReal, tmpAjInvImag, this->oneMatUbOffsetFp32);
            PipeBarrier<PIPE_V>();
        }

        // update A[i,:] = A[i,:] / aii
        ComplexVecScalarBatchDiv(tmpAiReal, tmpAiImag, this->oneMatUbOffsetFp32);
        PipeBarrier<PIPE_V>();

        ComplexVecScalarBatchDiv(tmpAiInvReal, tmpAiInvImag, this->oneMatUbOffsetFp32);
        PipeBarrier<PIPE_V>();
    }
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyCmatBatchGmToUb(LocalTensor<T> dst,
    GlobalTensor<T> src, uint32_t matColSize, uint32_t batchSize)
{
    uint32_t matRowSize = this->n;
    uint16_t blockCnt = matRowSize * batchSize;
    uint32_t blockLen = matColSize * sizeof(T);
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    if constexpr (IS_FLOAT) {
        uint32_t paddingBlockNum = (blockLen + BYTENUM_BLOCK - 1) / BYTENUM_BLOCK;
        if (paddingBlockNum % COMPLEX_ELENUM != 0) {
            dstStride = 1;
        }
    }

    DataCopyExtParams copyParams{blockCnt, blockLen, srcStride, dstStride, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyUniMatBatchGmToUb(LocalTensor<float> dst, GlobalTensor<float> src,
    uint32_t matColSize, uint32_t batchSize, uint32_t isComplex)
{
    /*
        GM matrix shape:
            | a11, a12, ..., a1n|
            | a21, a22, ..., a2n|
            | ..., ..., ..., ...|
            | an1, ..., ..., ann|
        UB matrix shape:
            | a11, a12, ..., a1n, 0, 0, ..., 0| // padding
            | a21, a22, ..., a2n, 0, 0, ..., 0|
            | ..., ..., ..., ..., 0, 0, ..., 0|
            | an1, ..., ..., ann, 0, 0, ..., 0|
    */
    // copy matrix row by row

    uint32_t matRowSize = this->n;
    uint16_t blockCnt = matRowSize * batchSize;
    uint32_t blockLen = matColSize * sizeof(float);
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    uint32_t paddingBlockNum = (matColSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;
    if (isComplex && (paddingBlockNum % COMPLEX_ELENUM != 0)) {
        dstStride = 1;
    }

    DataCopyExtParams copyParams{blockCnt, blockLen, srcStride, dstStride, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyVecGmToUbUint32(LocalTensor<uint32_t> dst,
    GlobalTensor<uint32_t> src, uint32_t len)
{
    uint16_t blockCnt = 1;
    uint32_t blockLen = len * sizeof(uint32_t);

    DataCopyExtParams copyParams{blockCnt, blockLen, 0, 0, 0};
    DataCopyPadExtParams<uint32_t> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyVecGmToUb(LocalTensor<float> dst,
    GlobalTensor<float> src, uint32_t len)
{
    uint16_t blockCnt = 1;
    uint32_t blockLen = len * sizeof(float);

    DataCopyExtParams copyParams{blockCnt, blockLen, 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyVecUbToGm(GlobalTensor<T> dst,
    LocalTensor<T> src, uint32_t len) {
    uint16_t blockCnt = 1;
    uint32_t blockLen = len * sizeof(T);

    DataCopyExtParams copyParams{blockCnt, blockLen, 0, 0, 0};
    DataCopyPad(dst, src, copyParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComputeComplexScalarOffset()
{
    LocalTensor<uint32_t> offsetLocal = this->collectScalarOffsetLocal;
    uint32_t oneMatOffset = this->oneMatUbOffsetFp32; // offset of one matrix in ub, matSize x matAlignedSize
    uint32_t batchSize = this->batchNumPerRepeat;
    uint32_t imagOffset = BASE_SIZE_ONE_ITERATION / COMPLEX_ELENUM; // 32kb

    uint32_t alignedBatchSize = (batchSize + ELENUM_REPEAT_FP32 - 1)
        / ELENUM_REPEAT_FP32 * ELENUM_REPEAT_FP32; // 128

    // scalar real part
    for (uint32_t j = 0; j < alignedBatchSize; j++) {
        uint32_t offsetVal = 0;
        if (j < batchSize) {
            offsetVal = oneMatOffset * j * sizeof(float); // real part
        } else {
            offsetVal = 0; // useless num, set to 0
        }
        offsetLocal.SetValue(j, offsetVal);
    }
    // scalar imag part
    for (uint32_t i = 0; i < alignedBatchSize; i++) {
        uint32_t offsetVal = 0;
        if (i < batchSize) {
            offsetVal = sizeof(float) * (i * oneMatOffset) + imagOffset; // imag part
        } else {
            offsetVal = 0; // useless num, set to 0
        }
        offsetLocal.SetValue(alignedBatchSize + i, offsetVal);
    }
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::PrepareDataForHalf(uint32_t matColSize, uint32_t batchSize)
{
    LocalTensor<half> src = this->matSepLocal.template ReinterpretCast<half>();
    LocalTensor<float> dst = this->matInLocal;

    uint32_t matRowSize = this->n;
    uint32_t blockCnt = matRowSize * batchSize;
    uint32_t blockLen = matColSize * sizeof(half);
    uint32_t paddingBlockNum = (blockLen + BYTENUM_BLOCK - 1) / BYTENUM_BLOCK;
    uint32_t vecCastRepeatNum = (blockCnt * paddingBlockNum * BYTENUM_BLOCK - 1) / BYTENUM_REPEAT + 1;

    Cast(dst, src, RoundMode::CAST_NONE, vecCastRepeatNum * ELENUM_REPEAT_FP16);
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::SeparateComplexMat()
{
    LocalTensor<float> matInner = this->matInLocal;
    LocalTensor<float> realInner = this->matRealLocal;
    LocalTensor<float> imagInner = this->matImagLocal;
    uint32_t matSize = this->n;
    uint32_t batchSize = this->batchNumPerRepeat;

    uint32_t alignedFpMatSize = (matSize * COMPLEX_ELENUM + ELENUM_BLOCK_FP32 - 1)
        / ELENUM_BLOCK_FP32 * ELENUM_BLOCK_FP32;
    uint32_t dstGap = 0;
    uint32_t paddingBlockNum = (matSize * COMPLEX_ELENUM + ELENUM_BLOCK_FP32 - 1)
        / ELENUM_BLOCK_FP32 * ELENUM_BLOCK_FP32;
    if ((paddingBlockNum / ELENUM_BLOCK_FP32) % COMPLEX_ELENUM != 0) {
        dstGap = 1;
    }

    uint32_t matAlignedSize = alignedFpMatSize + ELENUM_BLOCK_FP32 * dstGap;
    uint16_t repeatTime = (matSize * batchSize * matAlignedSize +
        ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;

    uint64_t rsvdCnt = 0;
    GatherMask(realInner, matInner, 1, false, 0, {1, repeatTime, 8, 8}, rsvdCnt);
    GatherMask(imagInner, matInner, 2, false, 0, {1, repeatTime, 8, 8}, rsvdCnt);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CollectScalarSingle(LocalTensor<float> collectDst,
    uint32_t sOffset)
{
    /*
        collect scalar from each matrix
    */
    LocalTensor<float> matInner = this->matSepLocal;
    LocalTensor<uint32_t> offsetInner = this->collectScalarOffsetLocal;
    uint32_t batchSize = this->batchNumPerRepeat;

    uint8_t repeatTime = (batchSize + ELENUM_REPEAT_FP32 - 1) /
        ELENUM_REPEAT_FP32 * COMPLEX_ELENUM;
    int32_t calCount = repeatTime * ELENUM_REPEAT_FP32;

    Gather(collectDst, matInner, offsetInner, sOffset * sizeof(float), calCount);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComplexScalarDiv()
{
    /*
        given (a + bi) / (c + di)
        result real part: (ac + bd) / (c^2 + d^2)
        result imag part: (bc - ad) / (c^2 + d^2)
    */
    uint32_t len = this->batchNumPerRepeat;
    uint32_t repeatTime = (len + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;

    // compute c^2 + d^2
    Mul(this->scalarTempLocal, this->preRealLocal, this->preRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    Mul(this->resRealLocal, this->preImagLocal, this->preImagLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    Add(this->scalarTempLocal, this->scalarTempLocal, this->resRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // c^2 + d^2
    PipeBarrier<PIPE_V>();

    // compute ac, ad, bd
    Mul(this->resRealLocal, this->afterRealLocal, this->preRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // ac
    PipeBarrier<PIPE_V>();
    Mul(this->afterRealLocal, this->afterRealLocal, this->preImagLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // ad
    PipeBarrier<PIPE_V>();
    Mul(this->resImagLocal, this->afterImagLocal, this->preImagLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // bd
    PipeBarrier<PIPE_V>();

    // compute ac + bd
    Add(this->resRealLocal, this->resRealLocal, this->resImagLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();

    // compute (ac + bd) / (c^2 + d^2)
    Div(this->resRealLocal, this->resRealLocal, this->scalarTempLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();

    // compute bc
    Mul(this->resImagLocal, this->afterImagLocal, this->preRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // bc
    PipeBarrier<PIPE_V>();
    // compute bc - ad
    Sub(this->resImagLocal, this->resImagLocal, this->afterRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    // compute (bc - ad) / (c^2 + d^2)
    Div(this->resImagLocal, this->resImagLocal, this->scalarTempLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::RealScalarVecBatchMul(LocalTensor<float> dst,
    LocalTensor<float> src0, LocalTensor<float> src1, uint32_t oneMatOffset)
{
    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat; // 64 aligned, 32
    uint8_t oneRowBlockStride = matAlignedSize / ELENUM_BLOCK_FP32;
    uint8_t oneMatBlockStride = oneMatOffset / ELENUM_BLOCK_FP32;
    uintptr_t oneMatBlockStrideFlag = oneMatOffset / ELENUM_BLOCK_FP32;
    uint32_t singleInstrRepeatTime = (matAlignedSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;

    if (oneMatBlockStrideFlag * ELENUM_BLOCK_FP32 > MAX_STRIDE_NUM) {
        for (uint32_t j = 0; j < batchSize / ELENUM_BLOCK_FP32; j++) {
            Mul(dst[ELENUM_BLOCK_FP32 * matAlignedSize * j], src0[ELENUM_BLOCK_FP32 * oneMatOffset * j],
                src1[ELENUM_REPEAT_FP32 * j], ELENUM_REPEAT_FP32, (uint8_t)(singleInstrRepeatTime),
                {oneRowBlockStride, oneMatBlockStride, 1, 1, 1, 0});
        }
    } else {
        for (uint32_t i = 0; i < singleInstrRepeatTime; i++) {
            Mul(dst[ELENUM_BLOCK_FP32 * i], src0[ELENUM_BLOCK_FP32 * i],
                src1, ELENUM_REPEAT_FP32, (uint8_t)(batchSize / ELENUM_BLOCK_FP32),
                {oneRowBlockStride, oneMatBlockStride, 1,
                static_cast<uint8_t>(ELENUM_BLOCK_FP32 * oneRowBlockStride),
                static_cast<uint8_t>(ELENUM_BLOCK_FP32 * oneMatBlockStride), 8}); // vec.R x scalar.R
        }
    }
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComplexScalarVecBatchMul(LocalTensor<float> matReal,
    LocalTensor<float> matImag, uint32_t oneMatOffset)
{
    LocalTensor<float> scalarRealInner = this->resRealLocal;
    LocalTensor<float> scalarImagInner = this->resImagLocal;
    LocalTensor<float> scalarRealBrcbInner = this->scalarBrcbRealLocal;
    LocalTensor<float> scalarImagBrcbInner = this->scalarBrcbImagLocal;
    LocalTensor<float> resRealInner = this->updateTempRealLocal;
    LocalTensor<float> resImagInner = this->updateTempImagLocal;
    LocalTensor<float> resTempRealInner = this->updateTempAugRealLocal;
    LocalTensor<float> resTempImagInner = this->updateTempAugImagLocal;

    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat; // 64 aligned, 32
    /*
        given complex scalar and vec, compute scalar x vec
    */
    // ub_scalar_brcb stores: | R1, R1, ..., R1 | R2, .., R2 | ... | I1, ..., I1 | ... In |
    // real part: 64 * 8 nums, imag part 64 * 8 nums

    uint8_t brcbRepeatTime = (batchSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32; // 4
    Brcb(scalarRealBrcbInner, scalarRealInner, brcbRepeatTime, {1, 8});
    Brcb(scalarImagBrcbInner, scalarImagInner, brcbRepeatTime, {1, 8});
    PipeBarrier<PIPE_V>();

    /*
        need level-0 api to compute
            real part: vec.R x scalar.R - vec.I x scalar.I
            imag part: vec.I x scalar.R + vec.R x scalar.I
    */
    uint32_t resComputeRepeat = (matAlignedSize * batchSize + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32; // 2

    // vec.R x scalar.R
    RealScalarVecBatchMul(resRealInner, matReal, scalarRealBrcbInner, oneMatOffset);
    // vec.I x scalar.I
    RealScalarVecBatchMul(resTempRealInner, matImag, scalarImagBrcbInner, oneMatOffset);

    // vec.R x scalar.R - vec.I x scalar.I
    Sub(resRealInner, resRealInner, resTempRealInner, ELENUM_REPEAT_FP32, resComputeRepeat, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();

    // vec.I x scalar.R
    RealScalarVecBatchMul(resImagInner, matImag, scalarRealBrcbInner, oneMatOffset);
    // vec.I x scalar.R
    RealScalarVecBatchMul(resTempRealInner, matReal, scalarImagBrcbInner, oneMatOffset);

    // vec.I x scalar.R + vec.R x scalar.I
    Add(resImagInner, resImagInner, resTempRealInner, ELENUM_REPEAT_FP32, resComputeRepeat, {1, 1, 1, 8, 8, 8});
}


// dst = dst - src
template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::RealScalarVecBatchSub(LocalTensor<float> dst,
    LocalTensor<float> src, uint32_t oneMatOffset)
{
    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat;
    uint8_t oneRowBlockStride = matAlignedSize / ELENUM_BLOCK_FP32; // 8
    uintptr_t oneMatBlockStrideFlag = oneMatOffset / ELENUM_BLOCK_FP32;
    uint8_t oneMatBlockStride = oneMatOffset / ELENUM_BLOCK_FP32; // 64 / 8 = 8, 256 / 8 = 64
    uint32_t singleInstrRepeatTime = (matAlignedSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;

    if (oneMatBlockStrideFlag * ELENUM_BLOCK_FP32 > MAX_STRIDE_NUM) {
        for (uint32_t j = 0; j < batchSize / ELENUM_BLOCK_FP32; j++) {
            Sub(dst[ELENUM_BLOCK_FP32 * oneMatOffset * j], dst[ELENUM_BLOCK_FP32 * oneMatOffset * j],
                src[ELENUM_BLOCK_FP32 * matAlignedSize * j], ELENUM_REPEAT_FP32, (uint8_t)(singleInstrRepeatTime),
                {oneMatBlockStride, oneMatBlockStride, oneRowBlockStride, 1, 1, 1});
        }
    } else {
        for (uint32_t i = 0; i < singleInstrRepeatTime; i++) {
            Sub(dst[ELENUM_BLOCK_FP32 * i], dst[ELENUM_BLOCK_FP32 * i],
                src[ELENUM_BLOCK_FP32 * i], ELENUM_REPEAT_FP32, (uint8_t)(batchSize / ELENUM_BLOCK_FP32),
                {oneMatBlockStride, oneMatBlockStride, oneRowBlockStride,
                static_cast<uint8_t>(oneMatBlockStride * ELENUM_BLOCK_FP32),
                static_cast<uint8_t>(oneMatBlockStride * ELENUM_BLOCK_FP32),
                static_cast<uint8_t>(oneRowBlockStride * ELENUM_BLOCK_FP32)});
        }
    }
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComputeAndUpdateAj(LocalTensor<float> AjReal,
    LocalTensor<float> AjImag, uint32_t oneMatOffset)
{
    /*
        compute and update A[j,:] = A[j,:] - scalar * A[i,:]
    */
    LocalTensor<float> tempRealInner = this->updateTempRealLocal; // size: matAlignedSize * batchSize
    LocalTensor<float> tempImagInner = this->updateTempImagLocal; // size: matAlignedSize * batchSize

    // compute and update A[j,:] real part
    RealScalarVecBatchSub(AjReal, tempRealInner, oneMatOffset);

    // compute and update A[j,:] imag part
    RealScalarVecBatchSub(AjImag, tempImagInner, oneMatOffset);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::RealVecScalarBatchDiv(LocalTensor<float> dst,
    LocalTensor<float> src0, LocalTensor<float> src1, uint32_t oneMatOffset)
{
    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat; // 64 aligned, 32
    uint8_t oneRowBlockStride = matAlignedSize / ELENUM_BLOCK_FP32;
    uint8_t oneMatBlockStride = oneMatOffset / ELENUM_BLOCK_FP32;
    uintptr_t oneMatBlockStrideFlag = oneMatOffset / ELENUM_BLOCK_FP32;
    uint32_t singleInstrRepeatTime = (matAlignedSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;

    if (oneMatBlockStrideFlag * ELENUM_BLOCK_FP32 > MAX_STRIDE_NUM) {
        for (uint32_t j = 0; j < batchSize / ELENUM_BLOCK_FP32; j++) {
            Div(dst[ELENUM_BLOCK_FP32 * oneMatOffset * j], src0[ELENUM_BLOCK_FP32 * matAlignedSize * j],
                src1[ELENUM_REPEAT_FP32 * j], ELENUM_REPEAT_FP32, (uint8_t)(singleInstrRepeatTime),
                {oneMatBlockStride, oneRowBlockStride, 1, 1, 1, 0});
        }
    } else {
        for (uint32_t i = 0; i < singleInstrRepeatTime; i++) {
            Div(dst[ELENUM_BLOCK_FP32 * i], src0[ELENUM_BLOCK_FP32 * i],
                src1, ELENUM_REPEAT_FP32, (uint8_t)(batchSize / ELENUM_BLOCK_FP32),
                {oneMatBlockStride, oneRowBlockStride, 1, static_cast<uint8_t>(ELENUM_BLOCK_FP32 * oneMatBlockStride),
                static_cast<uint8_t>(ELENUM_BLOCK_FP32 * oneRowBlockStride), 8}); // vec.R / scalar.R
        }
    }
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComplexVecScalarBatchDiv(LocalTensor<float> vecReal,
    LocalTensor<float> vecImag, uint32_t oneMatOffset)
{
    /*
        update A[i,:] = A[i,:] / aii
        given (vec.R + vec.I) / (scalar.R + scalar.I)
        result real part: (vec.R * scalar.R + vec.I * scalar.I) / (scalar.R^2 + scalar.I^2)
        result imag part: (vec.I * scalar.R - vec.R * scalar.I) / (scalar.R^2 + scalar.I^2)
    */
    LocalTensor<float> scalarRealInner = this->preRealLocal; // should be ub_scalar + 0, read only
    LocalTensor<float> scalarImagInner = this->preImagLocal; // should be ub_scalar + 64, read only
    LocalTensor<float> scalarTempRealInner = this->afterRealLocal;
    LocalTensor<float> scalarTempImagInner = this->afterImagLocal;
    LocalTensor<float> scalarRealBrcbInner = this->scalarBrcbRealLocal;
    LocalTensor<float> scalarImagBrcbInner = this->scalarBrcbImagLocal;
    LocalTensor<float> scalarTempBrcbInner = this->scalarBrcbAugLocal;
    LocalTensor<float> tempRealInner = this->updateTempRealLocal; // size: matAlignedSize * batchSize
    LocalTensor<float> tempImagInner = this->updateTempImagLocal; // size: matAlignedSize * batchSize
    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat;
    uint32_t squareSumRepeat = (batchSize + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;
    uint32_t resComputeRepeat = (matAlignedSize * batchSize + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;
    uint8_t brcbRepeatTime = (batchSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;

    // compute scalar.R^2 + scalar.I^2
    // scalar.R^2
    Mul(scalarTempRealInner, scalarRealInner, scalarRealInner,
        ELENUM_REPEAT_FP32, squareSumRepeat, {1, 1, 1, 8, 8, 8});
    // scalar.I^2
    Mul(scalarTempImagInner, scalarImagInner, scalarImagInner,
        ELENUM_REPEAT_FP32, squareSumRepeat, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    // scalar.R^2 + scalar.I^2
    Add(scalarTempRealInner, scalarTempRealInner, scalarTempImagInner,
        ELENUM_REPEAT_FP32, squareSumRepeat, {1, 1, 1, 8, 8, 8});
    // broadcast scalar.R
    Brcb(scalarRealBrcbInner, scalarRealInner, brcbRepeatTime, {1, 8});
    // broadcast scalar.I
    Brcb(scalarImagBrcbInner, scalarImagInner, brcbRepeatTime, {1, 8});
    PipeBarrier<PIPE_V>();
    // broadcast scalar.R^2 + scalar.I^2
    Brcb(scalarTempBrcbInner, scalarTempRealInner, brcbRepeatTime, {1, 8});

    // compute vec.R * scalar.R
    RealScalarVecBatchMul(tempRealInner, vecReal, scalarRealBrcbInner, oneMatOffset);
    // compute vec.I * scalar.I
    RealScalarVecBatchMul(tempImagInner, vecImag, scalarImagBrcbInner, oneMatOffset);
    // compute vec.R * scalar.R + vec.I * scalar.I
    Add(tempRealInner, tempRealInner, tempImagInner, ELENUM_REPEAT_FP32, resComputeRepeat, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    // compute vec.R * scalar.I
    RealScalarVecBatchMul(tempImagInner, vecReal, scalarImagBrcbInner, oneMatOffset);
    // (vec.R * scalar.R + vec.I * scalar.I) / (scalar.R^2 + scalar.I^2)
    RealVecScalarBatchDiv(vecReal, tempRealInner, scalarTempBrcbInner, oneMatOffset);
    // vec.I * scalar.R
    RealScalarVecBatchMul(tempRealInner, vecImag, scalarRealBrcbInner, oneMatOffset);
    // vec.I * scalar.R - vec.R * scalar.I
    Sub(tempRealInner, tempRealInner, tempImagInner, ELENUM_REPEAT_FP32, resComputeRepeat, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    // (vec.I * scalar.R - vec.R * scalar.I) / (scalar.R^2 + scalar.I^2)
    RealVecScalarBatchDiv(vecImag, tempRealInner, scalarTempBrcbInner, oneMatOffset);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComplexCombinationAndCopyout(uint32_t outOffset, uint32_t batchSize)
{
    GlobalTensor<uint32_t> gmOffsetInner = this->offsetGM;
    GlobalTensor<T> gmMatOutInner = this->outGM[outOffset];
    LocalTensor<float> matInInner = this->invSepLocal;
    LocalTensor<uint32_t> offsetInner = this->complexCombineOffsetLocal;
    LocalTensor<float> matOutInner = this->matInLocal;

    uint32_t matRowSize = this->n; // complex
    uint32_t matColSize = this->n; // complex
    uint32_t matColFpAlignedSize = this->alignedComplexMatSize; // fp32, single mat, 8
    auto eventId = EVENT_ID0;

    uint32_t repeatTime = (matRowSize * matColFpAlignedSize * batchSize * COMPLEX_ELENUM +
        ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;

    PipeBarrier<PIPE_ALL>();

    // copy offset in
    uint32_t copyinSize = matRowSize * matColFpAlignedSize * batchSize * COMPLEX_ELENUM;
    copyinSize = (copyinSize + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32 * ELENUM_REPEAT_FP32;
    CopyVecGmToUbUint32(offsetInner, gmOffsetInner, copyinSize);

    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);

    uint32_t cmdRepeats = repeatTime / MAX_REPEAT_NUM; // 255 repeats per time
    uint32_t remainRepeats = repeatTime % MAX_REPEAT_NUM;
    uint32_t currOffset = 0;
    for (uint32_t i = 0; i < cmdRepeats; i++) {
        Gather(matOutInner[currOffset], matInInner, offsetInner[currOffset], 0, MAX_REPEAT_NUM * ELENUM_REPEAT_FP32);
        currOffset += MAX_REPEAT_NUM * ELENUM_REPEAT_FP32;
        PipeBarrier<PIPE_ALL>();
    }
    if (remainRepeats > 0) {
        Gather(matOutInner[currOffset], matInInner, offsetInner[currOffset], 0, remainRepeats * ELENUM_REPEAT_FP32);
        PipeBarrier<PIPE_ALL>(); // necessary
    }

    if constexpr (IS_FLOAT) {
        LocalTensor<T> outLocal = matOutInner.template ReinterpretCast<T>();
        CopyVecUbToGm(gmMatOutInner, outLocal, matRowSize * matColSize * COMPLEX_ELENUM * batchSize);
    } else {
        LocalTensor<half> castDstLocal = matInInner.template ReinterpretCast<half>();
        uint32_t castRepeatNum = (matRowSize * matColSize * COMPLEX_ELENUM * batchSize - 1) / ELENUM_REPEAT_FP32 + 1;

        Cast(castDstLocal, matOutInner, RoundMode::CAST_NONE, castRepeatNum * ELENUM_REPEAT_FP32);

        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);

        LocalTensor<T> outLocal = matInInner.template ReinterpretCast<T>();
        CopyVecUbToGm(gmMatOutInner, outLocal, matRowSize * matColSize * COMPLEX_ELENUM * batchSize);
    }
}
}  // namespace CmatinvBatched
```

## Operator Test Case Supplement

After the operator is implemented, add the directory `cmatinv_batched` under the `test` directory, supplement the operator test cases, and test the correctness of the operator.

### st/cases.json
File path: `tests/cmatinv_batched/st/cases.json`
Main functions: declare the smoke cases (matrix shapes, input/output files and the accuracy verdict) consumed by the common runner `tests/common/solver_smoke/runner.py`.

The inverse family has no elementwise CPU golden standard (the Device inverts according to its own LU factors, a different blocking path from NumPy, so an elementwise comparison would flag legitimate rounding differences as failures). The suite therefore declares the backward gate `inverse_residual`: the runner multiplies the original input generated by `st/golden.py` with the Device inverse output and compares element by element against the identity matrix (accumulated in a widened dtype then cast back to the storage dtype so overflow still fails; an all-zero inverse block fails outright).

```json
{
  "profile": "cli",
  "deadline": 200,
  "argv": [
    "{device}",
    "{n}",
    "{batchSize}"
  ],
  "cases": [
    {
      "name": "cmatinv_batched_3_2",
      "description": "Two 3x3 complex inverses via CmatinvBatched, legacy default sizes",
      "n": 3,
      "batchSize": 2,
      "inputs": {
        "A": {
          "file": "A_gm.bin",
          "dtype": "complex64",
          "shape": ["batchSize", "n", "n"]
        }
      },
      "outputs": {
        "Ainv": {
          "file": "Ainv_gm.bin",
          "dtype": "complex64",
          "shape": ["batchSize", "n", "n"],
          "input": "A",
          "accuracy": {
            "strategy": "inverse_residual"
          }
        }
      }
    }
  ],
  "requires_arch": [
    "arch35"
  ],
  "accuracy": {
    "strategy": "inverse_residual"
  }
}
```

- `profile: cli` selects the generic "generate data → run the test binary with arguments → compare outputs" flow; `{device}`, `{n}` and `{batchSize}` in `argv` render from each case's scalar fields (`{device}` defaults to `$DEVICE_ID`/`$NPU_DEVICE_ID` or 0).
- `accuracy` may be declared suite-wide and overridden per case; the `inverse_residual` default thresholds `rtol=atol=5e-3` and `mismatch_rate=1e-4` are pinned in `tests/common/solver_smoke/cases.py`, matching the legacy `verify_utils` criteria, and can be overridden per case.
- `requires_arch: ["arch35"]` stays aligned with the CMake SoC gate: the runner reports a skip (not a failure) on mismatched SoCs.

### st/golden.py
File path: `tests/cmatinv_batched/st/golden.py`
Main functions: construct the CPU-side input data (the verdict for this operator is a backward self-check, so no golden output is needed).

```python
import numpy as np

STORAGE_DTYPE = "complex64"
# The fixed seed of the legacy gen_data.py: keep it stable so Device behavior stays comparable.
LEGACY_SEED = 42


def gen_inputs(case, rng):
    """Reproduce the legacy batched diagonally-dominant complex matrices byte for byte.

    The framework builds ``rng`` from the case seed; the historical data fixed seed 42,
    so the argument is ignored, keeping the same "reproduce the legacy construction"
    convention as the cgetri_batched declared suite.
    """
    n = case["n"]
    batch = case["batchSize"]
    state = np.random.RandomState(LEGACY_SEED)
    a_real = state.randn(batch, n, n).astype(np.float32)
    a_imag = state.randn(batch, n, n).astype(np.float32)
    a = a_real + 1j * a_imag
    for b in range(batch):
        for i in range(n):
            row_sum = np.sum(np.abs(a[b, i, :])) - np.abs(a[b, i, i])
            a[b, i, i] = (row_sum + state.rand() * 10) * (1 + 1j)
    return {"A": np.ascontiguousarray(a.astype(np.complex64))}


def golden(case, inputs):
    """No CPU reference: the direct batched inverse verdict is backward (per-block A@Ainv)."""
    return {}
```

`gen_inputs` returns a "operand name → ndarray" mapping and the framework writes it to
`tests/cmatinv_batched/assets/data/input/A_gm.bin` according to `inputs.A.file` in `cases.json`;
the construction reproduces the legacy `gen_data.py` byte for byte (the seed-42 randn draws and
the per-batch diagonal-dominance loop consume the same RNG stream), so the Device sees identical
input before and after the migration. A backward verdict needs no `golden/` artifacts, so
`golden()` simply returns an empty dictionary.

### cmatinv_batched_test.cpp
File path: `tests/cmatinv_batched/cmatinv_batched_test.cpp`
Main functions: run the operator test case.

The real test is a thin wrapper over the shared test header `tests/utils/complex_solver_test.h`: after parameter parsing, `Session` completes ACL initialization, device/stream creation, `aclsolverCreate`/`aclsolverSetStream`, and reverse-order release at destruction. `RunBatched` resolves the data location through `DataDirectory` and completes the entire chain of "read `tests/cmatinv_batched/assets/data/input/A_gm.bin` → upload to Device → assemble the pointer array → invoke `aclsolverCmatinvBatched` → synchronize → `CheckInfo` → download and write `assets/data/output/Ainv_gm.bin`".

```c++
#include <cstdlib>

#include "../utils/complex_solver_test.h"

int main(int argc, char** argv)
{
    using namespace ComplexSolverTest;
    try
    {
        int device = argc > 1 ? std::atoi(argv[1]) : 0;
        int m = argc > 2 ? std::atoi(argv[2]) : 3;
        int n = m;
        int batch = argc > 3 ? std::atoi(argv[3]) : 2;
        Require(m > 0 && n > 0 && batch > 0, "positive dimensions required");
        Session session(device);
        RunBatched<true>(session, n, batch, "cmatinv_batched");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
```

The parameters are `*device ID, matrix order n, batch size batch*` in order (default 0, 3, 2); the last two render from the case scalars declared in `cases.json` through the `argv` template. The test binary itself **does not print matrices**: result verification is completed by the common runner through the `inverse_residual` verdict.

### CMakeLists.txt
File path: `tests/cmatinv_batched/CMakeLists.txt`
Main functions: configure the compilation rules of the operator test case.

cmatinv_batched is an Ascend 950-specific operator (invocation on other architectures returns `ARCH_MISMATCH`). The beginning of the test project uses an SoC gate to skip directly on mismatched platforms: it outputs a WARNING during configure and `return()`, and does not generate the test binary; `cmatinv_batched` is a declarative suite, so during `--run` `build.sh` is skipped by the runner via `requires_arch` in `st/cases.json` (exit code 0), which records this operator as **Passed** instead of Failed (see "Operator Coverage Overview of Each SoC"). When creating tests for other SoC-specific operators, use the same gate and replace `^ascend950` with the target SoC prefix.

```cmake
if(NOT SOC_VERSION_LOWER MATCHES "^ascend950")
    message(WARNING "cmatinv_batched tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

add_executable(cmatinv_batched_test
    cmatinv_batched_test.cpp
)

target_include_directories(cmatinv_batched_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

target_link_libraries(cmatinv_batched_test PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)
```

### Run Result Example

`bash build.sh --soc=ascend950 --ops=cmatinv_batched --run` hits the declared branch and invokes the common runner directly (one JSONL record per case for generation, execution and comparison, plus a summary line):

```text
{{"op": "cmatinv_batched", "case": "cmatinv_batched_3_2", "profile": "cli", "passed": true, "detail": "...", "comparisons": [{{"operand": "Ainv", "passed": true, "mismatch_rate": 0.0}}]}}
{{"op": "cmatinv_batched", "case": "cmatinv_batched_16_2", "profile": "cli", "passed": true, "detail": "...", "comparisons": [{{"operand": "Ainv", "passed": true, "mismatch_rate": 0.0}}]}}
{{"op": "cmatinv_batched", "summary": true, "cases": 2, "passed": 2, "failed": 0}}
[PASS] cmatinv_batched
```

The test binary runs silently: RunBatched from the shared header complex_solver_test.h completes reading, uploading, invocation, synchronization, info check, and result writing to disk; no matrix is printed. The verdict details (`mismatch_rate`, `zero_output_batch`, and so on) live in the JSONL records.

## Compilation Instructions

The following steps build the Solver library with `cmatinv_batched` and its dependencies, along with the corresponding test.

1. Ensure that the CANN development environment and necessary dependencies have been installed
2. Run the build command in the project root directory:

```bash
    bash build.sh --soc=ascend950 --ops=cmatinv_batched
```

3. After the compilation succeeds, the corresponding library files and executable files are generated in the output directory

**Precautions:**
- Ensure that the CANN environment variables are correctly set
- Ensure that the compiler version is compatible with the CANN version
- If compilation errors occur, check whether the header file paths and library file paths are correct
