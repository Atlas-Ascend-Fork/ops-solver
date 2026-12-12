# Cheevj validation

This directory contains the invocation samples, API contract tests, and performance test programs of `aclsolverCheevj`.
The tests should be executed on an Ascend machine with CANN 9.0.0 configured.

## Supported Products

- Atlas A2 training products/Atlas A2 inference products
- Atlas A3 training products/Atlas A3 inference products (in development; the test gate retains the build with the `ascend910` prefix, and the product support status is subject to the API document)

(See the product support of the [API description](../../docs/en/cheevj.md) for details)


> **Running prerequisite**: the test binary and gen/verify scripts must be executed in the **repository root directory** (the binary reads and writes data files with relative paths such as `./test/cheevj/data/...`).

> **Determinism**: `gen_data.py [n] [jobz] [uplo] [seed] [matrix_kind]`: seed is the 4th parameter after the script name, defaulting to 42; the matrix type is the 5th parameter (random_hermitian/diagonal/clustered, etc.). When specifying only the matrix type, the seed can be omitted — artifacts are byte-by-byte reproducible under the same parameter combination.

## Build

```bash
source /path/to/cann/set_env.sh
bash build.sh --ops=cheevj --soc=ascend910b
```

`build.sh` follows the repository-unified `Release` build type. When debugging code generation is needed, pass `-DCMAKE_BUILD_TYPE=Debug` explicitly in a separate build
directory, and do not modify the repository top-level build configuration.

## Implementation layout

`src/cheevj/` keeps the host/kernel surface of one operator:

- `cheevj_host.cpp`: the public API, parameter checking, workspace, and backend selection;
- `cheevj_kernel.cpp`: the general path and all device entries and dispatching of the `512/1024/2048` fixed shapes.

The fixed shapes share the prepare, panel, HER2K, finalize, and eigensolver device entries.
Householder, eigenvector assembly, and tridiagonal vector implementations are collected into one private header file each by algorithm responsibility,
and `512/1024/2048` are in-file branches, no longer separate files. Each stage cannot be synthesized into one physical launch,
because the AIV/AIC task types, block counts, and global synchronization boundaries differ.

## API contract gate

```bash
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
  ./build/test/cheevj/cheevj_contract_test 0
```

The contract gate covers invalid parameters, `n=0`, `n=2049` without an artificial upper limit, strided `lda`, U/L triangle isolation, N/V
consistency, unchanged input in N mode, and the residual and orthogonality in V mode.

## Correctness test

The repository-unified build entry generates inputs, runs the invocation sample, and verifies the output:

```bash
bash build.sh --ops=cheevj --soc=ascend910b --run
```

You can also specify the scale, computation mode, triangle area, random seed, and matrix type through the standard data scripts:

```bash
python3 tests/cheevj/data/gen_data.py 128 V L 42 random_hermitian
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ./build/test/cheevj/cheevj_test 0 128 V L
python3 tests/cheevj/data/verify_result.py 128 V L random_hermitian
```

The verdict tolerances of verify_result.py (corresponding one by one to the constants in the script; update this table in sync when adjusting the convention):

| Constant | Value | Verdict Object |
|---|---|---|
| `EIGEN_RTOL` / `EIGEN_ATOL` | 5e-3 | Eigenvalues vs golden (`np.allclose`, equal_nan=False; the actual atol is `EIGEN_ATOL · min(1, max\|golden\|)`, scaling with the overall magnitude of the eigenvalues, #852) |
| `SORT_ATOL` | 1e-5 | Output eigenvalues in ascending order (the allowed fallback between adjacent values) |
| `RESIDUAL_TOL` | 1e-2 | `\|\|A@V − V·diag(W)\|\|_F / \|\|A\|\|_F` (falling back to 1 only for zero matrices, #852) |
| `ORTHOGONAL_TOL` | 1e-2 | Eigenvector orthogonality error `max\|VᴴV − I\|` (exactly computed for all orders, blocked by column blocks, #780) |

## Symbol and loader checks

```bash
nm -D -C build/libops_solver.so | grep 'aclsolverCheevj('
ldd -r build/libops_solver.so
```

`nm` must find the public symbols, and `ldd -r` must not report missing dependencies or undefined symbols.

## Performance gate

The performance test should use the same build artifact that has passed the correctness test. The following command uses the public API in the same process,
with 2 warm-ups, 7 recorded runs, and outputs the median:

```bash
python3 tests/cheevj/data/gen_data.py 2048 N U 42 random_hermitian
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
  ./build/test/cheevj/cheevj_benchmark 0 2048 N U 2 7
```

## Small-scale Host convergence regression

`cheevj_small_scale_host_test` calls the public API with a null handle and does not initialize an ACL device. It covers
small and scaled `3x3` Hermitian tridiagonal spectra in eigenvalue-only and vector modes, plus zero-matrix controls.
Build and run it with:

```bash
cmake --build build --target cheevj_small_scale_host_test -j2
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ./build/test/cheevj/cheevj_small_scale_host_test
```
