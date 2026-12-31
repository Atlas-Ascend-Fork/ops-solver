# Cheevj validation

## Ascend 950 (A5) Device API

The [A5 test program](arch35/cheevj_lapack_test.cpp) covers [aclsolverDnCheevj and its workspace query](../../docs/en/dn_cheevj.md). Configure CANN, GoogleTest, LAPACK and BLAS, then run from the repository root.

```bash
NPU_DEVICE_ID=0 bash build.sh --soc=ascend950 --ops=cheevj --run
ctest --test-dir build -R '^cheevj_lapack$' --output-on-failure
```

The tests compare eigenvalues with double-precision ZHEEV and check both triangles, phases, column padding, repeated eigenvalues, reconstruction and unitarity. They also verify workspace, argument indices, tolerance, sweep limits and result queries. The order-2049 case compares the complete spectra from both modes and samples three eigenpair residuals.

At startup, GoogleTest reads the [single-matrix cases](arch35/cheevj_test.csv) or [batched cases](../cheevj_batched/cheevj_batched_test.csv) from the source tree. Each row registers one test with a unique `case_name` and exercises both `VECTOR` and `NOVECTOR`. The test generates the matrices at run time. Rerun the test after editing the CSV without rebuilding.

- `matrix_type`, `uplo` and `n` select the matrix type, stored triangle and order. For `DENSE` and `CLUSTERED`, the generator scales the random entries by $2^{\text{scale\_exponent}}$. Set `scale_exponent` to 0 for other types.
- In the batched table, `batch_size` sets the matrix count and `sort_eig` enables (1) or disables (0) ascending order. `MIXED_SCALE` combines matrices with different scales in one batch to check that their results are independent.

After building, select a single row by name.

```bash
NPU_DEVICE_ID=0 LD_LIBRARY_PATH="build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./build/tests/cheevj/cheevj_test --gtest_filter='Cases/CheevjLapack.MatchesLapackReference/dense_lower_33'
```

## Legacy API on Atlas A2/A3

This directory contains the invocation samples, API contract tests, and performance test programs of `aclsolverCheevj`.
The tests should be executed on an Ascend machine with CANN 9.0.0 configured.

## Supported Products

- Atlas A2 training products/Atlas A2 inference products
- Atlas A3 training products/Atlas A3 inference products (in development; the test gate retains the build with the `ascend910` prefix, and the product support status is subject to the API document)

(See the product support of the [API description](../../docs/en/cheevj.md) for details)


> **Running prerequisite**: the test binary must be executed with the **repository root directory** as the current directory (the binary reads and writes data files with relative paths such as `./tests/cheevj/assets/data/...`, generated and compared by the declared smoke framework `tests/common/solver_smoke/runner.py`).

> **Determinism**: `st/cases.json` declares 11 cases (combinations of `n`/`jobz`/`uplo`/`matrix_kind`); `st/golden.py` reproduces the nine Hermitian constructors of the legacy `gen_data.py` byte by byte, with the fixed seed 42 (overridable per case through the `seed` key); inputs and reference spectra are byte-by-byte reproducible under the same parameter combination.

## Build

```bash
source /path/to/cann/set_env.sh
bash build.sh --ops=cheevj --soc=ascend910b
```

`build.sh` follows the repository-unified `Release` build type. When debugging code generation is needed, pass `-DCMAKE_BUILD_TYPE=Debug` explicitly in a separate build
directory, and do not modify the repository top-level build configuration.

## Implementation layout

`src/cheevj/arch22/` implements the `aclsolverCheevj` Host API for all SoCs.
The Ascend 950 Device API lives in `src/cheevj/arch35/`. The files below are in `arch22/`.

- `cheevj_host.cpp`: the public API, parameter checking, workspace, and backend selection;
- `cheevj_kernel.cpp`: the general path and all device entries and dispatching of the `512/1024/2048` fixed shapes.

The fixed shapes share the prepare, panel, HER2K, finalize, and eigensolver device entries.
Householder, eigenvector assembly, and tridiagonal vector implementations are collected into one private header file each by algorithm responsibility,
and `512/1024/2048` are in-file branches, no longer separate files. Each stage cannot be synthesized into one physical launch,
because the AIV/AIC task types, block counts, and global synchronization boundaries differ.

## API contract gate

```bash
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
  ./build/tests/cheevj/cheevj_contract_test 0
```

The contract gate covers invalid parameters, `n=0`, `n=2049` without an artificial upper limit, strided `lda`, U/L triangle isolation, N/V
consistency, unchanged input in N mode, and the residual and orthogonality in V mode.

## Correctness test

The correctness smoke suite has been migrated to the declared framework: `st/cases.json` declares the case matrix, `st/golden.py` generates the inputs and the CPU reference spectra, and `tests/common/solver_smoke/runner.py` generates them, executes `cheevj_test`, and compares the artifacts under `assets/data/output/` with the `eigen_residual` strategy. One repository-unified build entry does it all:

```bash
bash build.sh --ops=cheevj --soc=ascend910b --run
```

You can also run the declared suite manually from the **repository root directory** (build for A2/A3 first):

```bash
python3 tests/common/solver_smoke/runner.py --op cheevj --build build --soc ascend910b
```

Per case, the runner writes the input to `assets/data/input/` (`A_gm.bin`, row-major, keeping only the declared triangle; `cheevj_test.cpp` applies a storage-order permutation after reading, so the API still consumes the same Hermitian triangle in column-major), invokes the binary as `cheevj_test <device> <n> <jobz> <uplo>`, and then `compare.eigen_residual` reads `output/W_gm.bin` and (for `jobz=V`) `output/V_gm.bin` to reach the verdict. On non A2/A3 SoCs the `requires_arch` gate in `st/cases.json` makes the runner emit `skipped` and exit 0.

The verdict tolerances of `eigen_residual` (`DEFAULT_ACCURACY["float32"]["eigen_residual"]` in `tests/common/solver_smoke/cases.py`, corresponding one by one to the implementation in `compare.py`; update this table in sync when adjusting the convention):

| Key | Value | Verdict Object |
|---|---|---|
| `eigen_atol` / `eigen_rtol` | 5e-3 | Eigenvalues vs golden: `\|W − golden\| <= eigen_atol · min(1, max\|golden\|) + eigen_rtol · \|golden\|` (the absolute tolerance scales with the overall magnitude of the eigenvalues, #852) |
| `sort_atol` | 1e-5 | Output eigenvalues in ascending order (the allowed fallback between adjacent values, `diff(W) >= −sort_atol`) |
| `residual_tol` | 1e-2 | `\|\|A@V − V·diag(W)\|\|_F / \|\|A\|\|_F` (falling back to 1 only for zero matrices, #852) |
| `ortho_tol` | 1e-2 | Eigenvector orthogonality error `max\|VᴴV − I\|` (exactly computed for all orders, blocked by column blocks, #780) |

Cases with `jobz=N` do not declare the eigenvector aux and run only the first two gates; cases with `jobz=V` run all four gates. The residual and orthogonality are computed in complex128, and non-finite eigenvalues, non-real (non-zero imaginary part) eigenvalues, or a non-finite basis fail directly (complex storage with a zero imaginary part remains usable). Eigenvectors are not compared element-by-element against a golden — complex eigenvectors are not unique in degenerate subspaces, and the backward gates cover them. The declared `matrix_kind` (random_hermitian/diagonal/identity/circulant/sparse_2x2/repeated/clustered/tiny/cross_scale) is verified entry by entry by `compare.apply_hermitian` before the fast path is taken, so a structure declaration cannot hide incorrect bases.

## Symbol and loader checks

```bash
nm -D -C build/libops_solver.so | grep 'aclsolverCheevj('
ldd -r build/libops_solver.so
```

`nm` must find the public symbols, and `ldd -r` must not report missing dependencies or undefined symbols.

## Performance gate

The performance test should use the same build artifact that has passed the correctness test. The following command uses the public API in the same process,
with 2 warm-ups, 7 recorded runs, and outputs the median. The declared suite only covers smoke scales (`n <= 16`); inputs for large orders are generated by the manual entry of `st/golden.py` (writing under `assets/data/`, same semantics as the legacy `gen_data.py`):

```bash
python3 tests/cheevj/st/golden.py 2048 N U 42 random_hermitian
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
  ./build/tests/cheevj/cheevj_benchmark 0 2048 N U 2 7
```

## Small-scale Host convergence regression

`cheevj_small_scale_host_test` calls the public API with a null handle and does not initialize an ACL device. It covers
small and scaled `3x3` Hermitian tridiagonal spectra in eigenvalue-only and vector modes, plus zero-matrix controls.
Build and run it with:

```bash
cmake --build build --target cheevj_small_scale_host_test -j2
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ./build/tests/cheevj/cheevj_small_scale_host_test
```
