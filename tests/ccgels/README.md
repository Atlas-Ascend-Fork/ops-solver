# CCgels acceptance adapter

`ccgels_adapter.cpp` exports the task's fixed solver adapter v2 protocol and calls
the real `aclsolverCCgels` Device column-major API. The protocol operator name is
`cgels`, matching the official package. Transport buffers are compact Host
row-major complex64. Inputs are A and B; output is independent X and actual
device info. Workspace uses bytes, and the API receives a real Host niter.

The unchanged protocol header and shared transport implementation are in
`../complex_qr/solver_adapter.h` and `../complex_qr/adapter_impl.h`.
Build with `cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=ccgels`
and `cmake --build build -j8`. The adapter is `build/tests/ccgels/libccgels_adapter.so`.
Selecting `TEST_NAMES=complex_qr` builds all four adapters under `tests/complex_qr`.

See [revised official package instructions](../complex_qr/REVISED_PACKAGE.md).

## Declared smoke suite

`st/cases.json` declares one square and two overdetermined arch35 cases. The file
entry `ccgels_test --files m n nrhs [device_id]` writes the solution X and also
reads back the device B buffer independently, allowing the verifier to enforce
that B was not overwritten.

The `gels_backward_residual` gate uses the maximum per-RHS backward residual for
square systems and the normal-equation residual
`‖(B−AX)ᴴA‖₁/(‖A‖₁·‖B‖₁·max(m,n,nrhs)·eps)` for least squares. The defaults are
`max(5·ratio_cpu, 0.015)` and `max(10·ratio_cpu, 0)` respectively. CPU `cgels`
only supplies `ratio_cpu`; non-finite X/B, a perturbed solution and any B mutation
are hard failures. The declaration requires both `rhs` and an independent
`rhs_output`, whose filename must differ from X.

```bash
python3 tests/common/solver_smoke/runner.py --op ccgels --skip-run --soc ascend950
```

On arch35, `build.sh --run --soc ascend950 --ops ccgels` executes the declared
suite and then retains `run_tests.sh` as the second execution through
`complex_qr/run_package.sh`. Host generation and stub regressions are not an
arch35 device numerical validation.

## Independent regression

`ut/independent_ccgels.py` exercises only the `ccgels` public API with CPU
references, padded layouts and numerical checks. The default
`run_tests.sh BUILD_DIR` runs this relocated script, not the complete QR pipeline.
Use `(cd build && ctest -R ccgels_independent --output-on-failure)`.
`tests/complex_qr` contains cross-operator integration, shared contract and
boundary regressions. `tests/complex_qr/ut/test_host_complex_qr_declared.py`
covers the positive/negative accuracy verdicts, while
`tests/complex_qr/ut/test_host_complex_qr_file_case.py` executes the real file
entry with Host stubs.
