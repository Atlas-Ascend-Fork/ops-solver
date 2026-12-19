# Cholesky Operator Invocation Samples and Tests

## Overview

This directory provides the native C API samples, general numerical tests, and API contract regressions of the Cholesky API group.
Consistent with other in-repo tests, it uses `CMakeLists.txt`, `cholesky_test`, data generation scripts, and result verification scripts.
For the implementation design, see [Cholesky](../../docs/en/cholesky.md).

## Supported Products

- Ascend 950PR / Ascend 950DT, sharing the `arch35` implementation, using `--soc=ascend950`.

## APIs and Operator Description

Matrices are FLOAT32 and column-major, supporting LOWER/UPPER; device matrices, info, and batched pointer arrays are all on the Device.

| Computation API | Function | Query and API Description |
|---|---|---|
| `aclsolverSpotrf` | In-place factorization of a symmetric positive definite matrix | [Spotrf](../../docs/en/spotrf.md), including bufferSize |
| `aclsolverSpotrs` | Solving using the factors, overwriting the RHS in place | [Spotrs](../../docs/en/spotrs.md) |
| `aclsolverSpotri` | Inversion using the factors, overwriting the same-side triangle | [Spotri](../../docs/en/spotri.md), including bufferSize |
| `aclsolverSpotrfBatched` | Per-matrix factorization on a Device pointer array | [SpotrfBatched](../../docs/en/spotrf_batched.md) |
| `aclsolverSpotrsBatched` | Single-RHS solving on a Device pointer array | [SpotrsBatched](../../docs/en/spotrs_batched.md) |

There are five computation APIs and two workspace query APIs in total, all covered by the same sample.
For specific sizes, empty problems, and info and workspace constraints, see the corresponding API descriptions.

## Directory Structure Introduction

```text
cholesky/
├── CMakeLists.txt
├── README.md
├── cholesky_test.cpp        # C API invocation sample and LOWER/UPPER checks
├── runtime_faults.cpp      # Runtime fault injection library used only by tests, not installed
├── test_runtime_failures.py # Regressions of allocation/event failures retaining the cache and launch error propagation
├── unsupported_test.cpp    # Linkage, return value, and output retention checks of the seven APIs of non-950 libraries
├── native_benchmark.cpp    # Native benchmark invocation entry
├── runner.py               # General test with configurable dimensions, batch, RHS, and padding
├── destroy_test.cpp         # Host destruction and mixed buffer ownership regressions
├── contracts.py            # Parameter, info, storage isolation, and buffer lifecycle regressions
├── lapack_residual.py      # FP64 residual computation and paired FP32 LAPACK reference
├── test_lapack_residual.py # Residual computation and batched coverage regressions
├── test_data_verify.py     # Host regression of the verdict behavior of data/verify_result.py
├── conftest.py             # Adds this directory to sys.path, so same-named modules can be imported directly by tests
├── entry_test_support.py   # Support module compiling complex Cholesky Host entries against a simulated ACL runtime
├── data/
│   ├── gen_data.py
│   └── verify_result.py
└── ut/                     # Host regression guards (test_host_*.py)
```

## Compile and Run

### Environment and Dependencies

First configure the driver and CANN per the in-repo [environment deployment](../../docs/en/install/quick_install.md);
this API is verified on the official CANN 9.0.0 and Ascend 950PR. The standard data scripts require NumPy and SciPy,
and the general numerical and contract tests of CTest additionally require PyTorch/TorchNPU matching CANN.
When these dependencies are missing, the corresponding tests fail instead of silently skipping; compiling only the library and the native sample does not require importing TorchNPU.
Select the actual installation path to load the CANN environment, and all subsequent commands are executed in the **solver repository root directory**:

```bash
source /path/to/cann/set_env.sh
```

CATLASS is only a compile-time header file dependency, uniformly managed by `cmake/third_party/catlass-fetch.cmake`
in the in-repo FetchContent manner, using the `OPS_SOLVER::catlass` target.
The fixed commit is `e420328d38945dea53ac8ee56795215db20b943b`, using the official complete source archive,
whose whole-package SHA256 is `1718ad8b2a48bb7b7fbb18bbec110193ba6226a625793ad1346e57650a3df87a`.
The build preferentially reads the same-named archive in `third_party/cache/`, otherwise it downloads the same official archive; both paths use the same verification.
It is extracted to `build/third_party/catlass`, introducing only `include/`, without configuring or compiling the CATLASS root project.
Running the solver library does not need the CATLASS source code.

In an offline environment, there is no need to clone the third-party repository; copy the existing official archive as is to the cache and verify:

```bash
mkdir -p third_party/cache
cp /path/to/offline/catlass-e420328d38945dea53ac8ee56795215db20b943b.tar.gz third_party/cache/
python3 - <<'CHECK_CATLASS'
import hashlib
from pathlib import Path
archive = Path("third_party/cache/catlass-e420328d38945dea53ac8ee56795215db20b943b.tar.gz")
expected = "1718ad8b2a48bb7b7fbb18bbec110193ba6226a625793ad1346e57650a3df87a"
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
    raise SystemExit("*CATLASS official archive SHA256 mismatch*")
print("*CATLASS official archive verification passed*")
CHECK_CATLASS
```

The cache must be the same official archive, and cannot be replaced with a repackaged header file snapshot.
The whole-package verification binds the fixed commit and all content; CMake verifies again at import.
`build.sh` cleans `build/`, but retains the repository root cache, so offline builds can be repeated.
The official archive address of the online build is:
<https://raw.gitcode.com/cann/catlass/archive/refs/heads/e420328d38945dea53ac8ee56795215db20b943b.tar.gz>.

### Compilation

```bash
bash build.sh --soc=ascend950 --ops=cholesky
```

`--ops=cholesky` corresponds to this directory, setting `BUILD_TEST=ON` and `TEST_NAMES=cholesky` in CMake.
It selects the test project, and the library source code is still collected by the in-repo CMake SOC rules.
Do not use C API names such as `aclsolverSpotrf` as the `--ops` value; the seven public symbols are provided together by one build.
`build.sh` cleans and rebuilds `build/` each time; for directly invoking CMake, see the in-repo [QuickStart](../../docs/QUICKSTART_en.md).

Build and installation artifacts:

| Path | Purpose |
|---|---|
| `build/libops_solver.so` | The common operator library, exporting all five computation APIs and two query APIs |
| `build/libcholesky_simt.so` | The pure SIMT device link library, a runtime dependency of the main library |
| `build/tests/cholesky/cholesky_test` | The native invocation sample of the five APIs, including two query APIs (**produced only by Ascend 950 builds**) |
| `build/tests/cholesky/cholesky_arch_mismatch_test` | The ABI smoke stand-in of non-950 builds (ARCH_MISMATCH negative regression; on non-950 builds, `build.sh --ops=cholesky --run` records **Skipped**) |
| `build_out/lib64/` | The installation directory of the preceding two libraries |
| `build_out/include/` | `cann_ops_solver.h` and `cann_ops_solver_common.h` |

Use the unified header file `cann_ops_solver.h`, and link `ops_solver` and the CANN `ascendcl`.
For deployment, put the two libraries in the same directory, and add that directory and the CANN lib64 to the loading path;
the example after installation is `export LD_LIBRARY_PATH="$PWD/build_out/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`.
The runtime library does not need the CATLASS source code.

### Standard Sample

```bash
bash build.sh --soc=ascend950 --ops=cholesky --run
(cd build && ctest --output-on-failure)
```

`build.sh` follows the original solver entry. `--run` sequentially generates data, runs the binary, and verifies the result,
and cleans the generated data after success. The default sample covers the five computation APIs, LOWER/UPPER, lda padding,
real Device pointer arrays, and solving keeping the factors unchanged; all ten numerical outputs are checked with LAPACK residuals.

The coverage and outputs of the five APIs are as follows, and the batched sample checks two independent physical slots:

| API | Standard output (`lower-` / `upper-` prefix) |
|---|---|
| Spotrf | `factor.bin` |
| Spotrs | `solve.bin` |
| Spotri | `inverse.bin` |
| SpotrfBatched | `batch-factor-0.bin`, `batch-factor-1.bin` |
| SpotrsBatched | `batch-solve-0.bin`, `batch-solve-1.bin` |

Successful outputs include:

```text
[Success] Case LAPACK residual verification passed.
[PASS] cholesky_test
```

After compilation, rerun the three-part steps separately without building again:

```bash
# Only 950 builds produce cholesky_test (non-950 builds produce the cholesky_arch_mismatch_test stand-in)
python3 tests/cholesky/data/gen_data.py
LD_LIBRARY_PATH="build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" build/tests/cholesky/cholesky_test
python3 tests/cholesky/data/verify_result.py
```

### CTest and Loading Checks

`cholesky_test --smoke` uses built-in small matrices and does not depend on the generated data.
The CTest of the 950 build automatically runs the following seven groups of tests, without separately invoking extended scripts:

| CTest Name | Content | NPU Required |
|---|---|:---:|
| `cholesky_c_api_smoke` | All five computation APIs, two query APIs, and LOWER/UPPER; eight real/complex regressions sharing the handle, same-stream/dual-stream, and unsynchronized destruction | Yes |
| `cholesky_destroy_ownership` | Twenty-three Host destruction regressions: synchronization downgrade, first error, failure retry, LU context restoration, real pool callbacks coexisting with complex buffers, and real LU validation staging reclamation | No |
| `cholesky_lapack_residual` | Nine residual computation regressions | No |
| `cholesky_numerical_boundaries` | Orders 1, 8, 9, 17, 32, 33, 64, 65, 128, 129, 141, 201, 257, 509, 513, 1025, 2048; five APIs, LOWER/UPPER, batch=7, nrhs=17, padding=3, 170 cases in total | Yes |
| `cholesky_numerical_large` | Order 4096; five APIs, LOWER/UPPER, batch=1, nrhs=128, padding=8, 10 cases in total | Yes |
| `cholesky_runtime_failures` | Real NPU invocations combined with four allocation/event/launch status fault injections; the test library is enabled only through LD_PRELOAD in a separate process | Yes |
| `cholesky_contracts` | Complete contract regressions such as invalid parameters, non-contiguous pointer arrays, dual-stream buffer reuse, and destroying the handle with pending computation | Yes |

The five NPU test groups share the CTest resource lock, and using `ctest -j` does not cause contention for the same device.
Each group has a timeout of 1200 seconds, and Python test failures return a non-zero exit code; the numerical and contract results are written to
`numerical-boundaries.json`, `numerical-large.json`, `contracts.json`, and `runtime-failures.json` under `build/tests/cholesky/`.
These general regressions do not replace the full accuracy, performance, and memory acceptance of the task attachment.

A single group can be executed separately:

```bash
(cd build && ctest -R '^cholesky_numerical_large$' --output-on-failure)
(cd build && ctest -R '^cholesky_contracts$' --output-on-failure)
```

```bash
nm -D --defined-only build/libops_solver.so | grep -E 'aclsolverSpot(rf|rs|ri)'
ldd -r build/libops_solver.so
```

The seven public symbols should be found, and `ldd -r` must not report missing dependencies or undefined symbols.

### API Checks of Non-950 Builds

Libraries of other supported SOCs retain the same seven public symbols, but a non-null handle invocation returns
`ACLSOLVER_STATUS_ARCH_MISMATCH`, and a null handle preferentially returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`;
neither accesses matrices or overwrites outputs. This branch does not need CATLASS, the SIMT library, or NPU initialization.
For example, build with the in-repo supported 910B configuration and check the linkage, return values, and output retention:

```bash
bash build.sh --soc=ascend910b --ops=cholesky
(cd build && ctest -R '^cholesky_arch_mismatch$' --output-on-failure)
```

Under this configuration, `cholesky_test` and `cholesky_arch_mismatch` check only the API behavior of unsupported architectures;
the numerical tests of 950 are registered only in builds with `--soc=ascend950`.

## General Numerical and Contract Regressions

The following extended tests require PyTorch/TorchNPU matching CANN; the CPU only generates inputs and reference values,
and all operator computations are executed on the NPU through the public C APIs. Parameters are customizable, and the task attachments or fixed case IDs are not read.
Execute in the repository root directory:

```bash
mkdir -p /tmp/cholesky-tests
python3 tests/cholesky/runner.py --library build/libops_solver.so \
  --sizes 1,8,9,17,32,33,64,65,128,129,141,201,257,509,513,1025,2048 \
  --batch 7 --nrhs 17 --output /tmp/cholesky-tests/smoke.json
python3 tests/cholesky/contracts.py --library build/libops_solver.so \
  --output /tmp/cholesky-tests/contracts.json
python3 tests/cholesky/runner.py --library build/libops_solver.so \
  --sizes 4096 --batch 1 --nrhs 128 --padding 8 \
  --output /tmp/cholesky-tests/large.json
```

The contract regressions cover invalid parameter priority, empty inputs, non-positive definite info and completed columns, inversion zero diagonal,
ignored triangles, padding, non-contiguous pointer arrays, determinism, dual-stream buffer reuse, and destroying the handle with pending computation.

## Acceptance Materials

The reusable test source code above is retained in the repository. Task attachments, GPU performance baselines, dedicated performance/memory collection tools,
complete reports, and logs are delivered in a separate acceptance ZIP; they do not participate in the standard compilation and testing of this directory.
For the operation steps of the complete acceptance, refer to `1 自验证步骤说明.md` in the ZIP.

Both the general numerical regressions and the large-scale regressions invoke the in-repo `lapack_residual.paired/finalize`,
constructing FP64 residuals from the actual FP32 inputs and the paired FP32 LAPACK reference, and judging per 3.2.2.
The element-wise max_abs/ratio is output only for diagnostics, and is not the passing basis. The non-batched CPU mean is summarized per operator within the current full regression group,
and the batched CPU mean is summarized over all physical matrices of the current cases; the complete task attachment is still run through the independent acceptance tools.
The contract regressions include the parameter priority of mixed empty slots of 1/8-order SIMT and large/small matrices, non-finite/negative diagonals, and polluted workspaces.
Additionally, 129, 1025, and 4097 matrices cover the thread count and strided tail of the adaptive pointer check.
The empty slots of batched factorization cover orders 1/8/17/33/65/129/257, LOWER/UPPER, all-empty array content, and the wave partitioning boundary of 4097 matrices,
and additionally cover the finite numerical sentinel without empty slots, checking slot by slot the info, the residuals and bitwise consistency of other matrices, the original storage of empty slots, ignored triangles, padding, and pointer array retention.
Additionally, the Host null Aarray regression distinguishes INVALID_VALUE/all-slots -3 from the per-slot -3 after successful queuing; the contract regressions total 291 cases.
The Host APIs of the same handle are used serially by the caller; the asynchronous buffer lifecycle across different streams is still automatically verified.
