# Cungqr acceptance adapter

`cungqr_adapter.cpp` exports the task's fixed solver adapter v2 protocol and calls
the real `aclsolverCungqr` Device column-major API. Transport buffers are compact
Host row-major complex64, with the supplied packed reflectors and tau as inputs.
Output is explicit Q and actual device info. Input generation/QR preparation is
outside the adapter's execute callback and outside target kernel timing.

The unchanged protocol header and shared transport implementation are in
`../complex_qr/solver_adapter.h` and `../complex_qr/adapter_impl.h`.
Build with `cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=cungqr`
and `cmake --build build -j8`. The adapter is `build/tests/cungqr/libcungqr_adapter.so`.
Selecting `TEST_NAMES=complex_qr` builds all four adapters under `tests/complex_qr`.

See [revised official package instructions](../complex_qr/REVISED_PACKAGE.md).

## Declared smoke suite

`st/cases.json` declares three arch35 cases covering square Q, tall partial
reflectors and tall full Q. `st/golden.py` generates packed complex64 Householder
factors and tau; `cungqr_test --files m n k [device_id]` writes Q to
`assets/data/output/Q_gm.bin` and tau to `assets/data/output/tau.bin`.

The `q_unitary_residual` gate checks QᴴQ against the same CPU-scaled backward
budget used by SQRT02. For complex64 it additionally compares device Q with the
CPU Q rebuilt from the same `(A, tau)` (`rtol=2e-4`, `atol=3e-5`), so an unrelated
unitary matrix cannot pass by orthogonality alone. Non-finite Q and tau fail.
Run generation and declaration validation without an NPU with:

```bash
python3 tests/common/solver_smoke/runner.py --op cungqr --skip-run --soc ascend950
```

On arch35, `build.sh --run --soc ascend950 --ops cungqr` executes the declared
suite and then retains `run_tests.sh` as the second execution through
`complex_qr/run_package.sh`. This Host generation check is not an arch35 device
numerical validation.

## Independent regression

`ut/independent_cungqr.py` exercises only the `cungqr` public API with CPU
references, padded layouts and numerical checks. The default
`run_tests.sh BUILD_DIR` runs this relocated script, not the complete QR pipeline.
Use `(cd build && ctest -R cungqr_independent --output-on-failure)`.
`tests/complex_qr` contains cross-operator integration, shared contract and
boundary regressions. `tests/complex_qr/ut/test_host_complex_qr_declared.py`
covers the positive/negative accuracy verdicts, while
`tests/complex_qr/ut/test_host_complex_qr_file_case.py` executes the real file
entry with Host stubs.
