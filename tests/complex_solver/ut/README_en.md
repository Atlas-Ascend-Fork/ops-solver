# Complex LU and Inversion Regressions

Use Ascend950 and a CANN environment matching the compiler. Each test process exposes only one card, and uses logical device 0 within the process.

## Accuracy and Multi-Panel Special Tests

```bash
source <cann>/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=<device>
build_dir="$PWD/build-complex-solver"
cmake -S . -B "$build_dir" -DSOC_VERSION=ascend950 -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TEST=ON -DTEST_NAMES=complex_solver
cmake --build "$build_dir" --target complex_solver_test -j8
LD_LIBRARY_PATH="$build_dir${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "$build_dir/tests/complex_solver/complex_solver_test" --panel-regression
LD_LIBRARY_PATH="$build_dir${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  python3 tests/complex_solver/residual_test.py --library "$build_dir/libops_solver.so" \
  --op cgetrf --panel-regression --output "$build_dir/panels.jsonl"
```

The Python tests depend on NumPy and SciPy. Both special tests cover:

| Matrix | Path |
|---|---|
| 1000×100 | Contiguous distributed panel, row swap replay, upper triangular solving, Cube and trailing updates |
| 800×64 | The remaining 768 rows of the second panel, moving into normal panels |
| 1000×40 | The remaining 8 columns of the tail, moving into width-shrinking normal panels |

The C++ checks the LU residuals, padding, and repeated execution determinism; pivot inputs force cross-row swaps.
Python compares against SciPy LAPACK residuals, using two kinds of padding and with/without pivots; pivot cases use non-diagonally dominant inputs.
The preceding shapes are also included in the default full C++ suite and the Python `--boundary-regression`.

## Memory Checks

Use a separate build directory, and enable instrumentation for Device code. The library compiles source files with ASC, so options are passed through `CMAKE_ASC_FLAGS`.

```bash
memcheck_build_dir="$PWD/build-complex-solver-memcheck"
cmake -S . -B "$memcheck_build_dir" -DSOC_VERSION=ascend950 -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TEST=ON -DTEST_NAMES=complex_solver \
  -DCMAKE_ASC_FLAGS="--cce-enable-sanitizer"
LD_LIBRARY_PATH="$memcheck_build_dir${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  cmake --build "$memcheck_build_dir" --target complex_solver_memcheck -j8
```

The underlying run command (running only the tool, without executing the report verdict of the build target):

```bash
LD_LIBRARY_PATH="$memcheck_build_dir${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  mssanitizer --tool=memcheck -- "$memcheck_build_dir/tests/complex_solver/complex_solver_test" --memory-regression
```

The special test includes the preceding panels, single-matrix inversion, batched pointer tables, reverse pointer order, padding, 2×2 batched inversion, and non-whole-batch tails.
The build target checks the tool return values, errors and warnings, the special test completion marker, and the collection records of the distributed panel and tiny inverse.
Check the path coverage and skipped items in the complete report.
A zero exit code or passing residuals alone does not mean the memory check passes. Instructions unsupported by the tool or collection anomalies should be marked as uncovered.

## Performance Acceptance Convention

The `stream_interval_ms` of `residual_test.py --iterations N` is for diagnostics only; it includes stream intervals and has no task-book threshold gate.
Its `passed` only means the accuracy, metadata, padding, and determinism checks pass.

Task-book performance uses the Release library without instrumentation and `msprof op --application "<single-case program and parameters>"`.
Set warm-up and valid sampling per the task book, and read the `Task Duration(us)` of `OpBasicInfo*.csv`; sum the durations of all kernels of one API invocation.
Compare case by case against the upper limit converted from the corresponding task-book baseline/ratio, and retain the case, commit ID, environment, sample count, and kernel coverage.
When kernels are missing, collection fails, or only stream event times exist, the performance status is recorded as unverified, not passed.
The boundary regression shapes have no corresponding task-book baselines, and thresholds of other shapes are not applied to them.
