# Complex Cholesky Native Tests

Applies to Ascend 950PR/Ascend 950DT, using the arch35 implementation and the `--soc=ascend950` build entry.

Using the CANN matched by the repository, after installing NumPy and SciPy, execute in the repository root directory:

```bash
bash build.sh --soc=ascend950 --ops=cpotrf_950,cpotrs,cpotri,cpotrf_batched,cpotrs_batched --run
```

The smoke cases of the five listed operators have been migrated to the declarative framework: `build.sh --run` runs them through `tests/common/solver_smoke/runner.py`, which generates data into `assets/data/` from each operator's `st/cases.json` + `st/golden.py`, executes `<op>_test`, and validates per the accuracy declaration; the `data/` script stage no longer exists.
`cpotrf_950` is the standard test entry of the 950 C API; `cpotrf` retains the sample of the mainline A2/A3 C++ API.
When switching APIs, the invocation parameters, Host/Device addresses, and row/column-major order must be adjusted at the same time. See the [Cpotrf API description](../../../docs/en/cpotrf.md) for the specific differences.
The five APIs total 265 tests, covering LOWER/UPPER, non-whole-block dimensions, valid lda/ldb padding, empty problems,
non-contiguous batched device pointers, non-default streams, info, read-only factors, and bitwise consistency of two outputs.
It also covers ill-conditioned positive definite matrices, non-positive definite factorization, mixed success and failure within a batch, and the positive info of inverting singular factors;
numerical failures check only the LAPACK info contract, and successful matrices still participate in the residual gate one by one.
Batched solving additionally adds upper/lower triangle regressions of orders 511/512/513, 1024/1025, and 2048/2049, checking dispatch and workspace boundaries.
The three non-batched APIs additionally cover upper/lower triangles of orders 511/512/513 and 4095/4096; the two batched APIs cover orders 4095/4096 with two independent matrices.
Non-batched solving includes nrhs=0/8/9/16/17/128, with empty RHS using null pointers and skipping the undefined numerical residuals.
The order-1100, 257-matrix case of batched solving validates the large-batch buffered branch and the same-workspace strategy.
Batched solving additionally covers the upper/lower triangle buffer paths of orders 864/865/1023 with 17 independent matrices, checking UB capacity switching and tails not filling a whole block.
The order 64/73/95 cases of batched factorization use 1025 independent matrices, checking high-batch matrix allocation, short-tail panel row slots, and tails not filling whole groups.
Batched factorization additionally validates the propagation of compensated diagonal status across 16/17-row tail panel boundaries with orders 144/145 and 33 independent matrices.
The dynamic UB budget additionally deducts the 8 KiB shared memory declared by the matched CANN kernels, avoiding legitimate sizes failing to launch at the capacity boundary.
`fixtures.py` uses the LAPACK residual as the final accuracy gate per task book §3.2.2, using actual FP32 inputs and CPU FP32 references,
computing residuals in complex128 arithmetic. The factorization and solving thresholds are `max(5*ratio_cpu, 3*ratio_cpu_mean)`,
with the batched mean counted only within the current case; the inversion threshold is `max(5*ratio_cpu, 0.1)`, with the unit rounding taken as `2^-23`.
The results of element-wise comparison against the CPU complex128 reference are listed separately for diagnostics, and do not replace the residual conclusions.
`fixture_runner.cpp` shares the public C API invocation and device resource management; each test directory retains its own standard entry.
The first seven columns of manifest.tsv are index/n/nrhs/batch/upper/lda/ldb, the eighth column expectedStatus is optional, defaulting to SUCCESS.
The cases of invalid n, lda, and batched solving nrhs=2 also check INVALID_VALUE, negative info, retention of all operands, and repetition consistency;
the expected info follows each case's `*-info.bin`, and the parameter error paths of batched factorization and batched solving write only the first slot, with other slots retaining the initial sentinel;
the batched solving entry validates the info capacity by `max(1, batchSize)` (#670), and the fixture allocates Device buffers per batch for it, compares the first slot, and asserts the remaining slots keep the sentinel, while writing to disk still writes only 1 slot.
Invalid sizes use independent valid underlying storage, and do not convert negative dimensions into allocation byte counts.

The twenty-three Host regressions of Destroy use real lifecycle implementations and a simulated Runtime, covering the default stream, synchronization downgrade,
continuing reclamation after release failure, first-error retention, memory protection of unfinished tasks and retry, and additionally the coexistence of real pool callbacks with complex buffers, failure retention, and retry release,
as well as the synchronization, release failure, and retry when destroying the real LU finiteness validation staging (pinned memory and the Device flags block); devices are not accessed. Execute after loading the CANN header file environment:

```bash
g++ -std=c++17 -fsanitize=address -fno-omit-frame-pointer -g \
    -I include -I "$ASCEND_HOME_PATH/include" \
    -DOPS_SOLVER_VERSION_MAJOR=0 -DOPS_SOLVER_VERSION_MINOR=0 -DOPS_SOLVER_VERSION_PATCH=0 \
    src/utils/aclsolver_auxiliary.cpp tests/cholesky/destroy_test.cpp -o /tmp/cholesky-destroy-test
ASAN_OPTIONS=detect_leaks=1 /tmp/cholesky-destroy-test
```

> If running reports `ASan runtime does not come first in initial library list` (common in CANN containers with other runtimes preloaded, and `env -u LD_LIBRARY_PATH` is ineffective),
> use `LD_PRELOAD="$(gcc -print-file-name=libasan.so)" ASAN_OPTIONS=detect_leaks=1 /tmp/cholesky-destroy-test` instead,
> with the expected output `Destroy ownership, fallback, retry and mixed scratch: 23 cases PASS`.

CATLASS is only a compile-time header file dependency, managed by `cmake/third_party/catlass-fetch.cmake` in the in-repo FetchContent manner.
The build automatically downloads the complete source archive of the official fixed commit `e420328d38945dea53ac8ee56795215db20b943b`,
verifies it with the whole-package SHA256 `1718ad8b2a48bb7b7fbb18bbec110193ba6226a625793ad1346e57650a3df87a`,
and extracts it to `build/third_party/catlass`. Only include is introduced, without configuring or compiling the CATLASS root project.
For offline builds, save the same official archive as is to
`third_party/cache/catlass-e420328d38945dea53ac8ee56795215db20b943b.tar.gz`, and then run the preceding build.sh;
the local archive still performs the same SHA256 verification, and repackaged header file snapshots are not accepted. Running the solver library does not need the CATLASS source code.

## Case Determinism (Seed Mechanism)

`RANDOM_SEED = 950` in `fixtures.py` — the RNG seed of each case is determined by the `RANDOM_SEED + case index` offset, and **appending new cases does not affect the seeds of existing indices** (the comment of `case_specs` requires appending at the tail). Artifacts are byte-by-byte reproducible.

The op name contract is camel case (`cpotrfBatched`/`cpotrsBatched`); `case_specs`/`generate`/`unbatch_op` automatically normalize underscore names (issue #658), and both spellings produce exactly the same case data.
