# Shared Jacobi eigensolver parameters

[syevj_info.cpp](syevj_info.cpp) implements the seven [C APIs](../../../docs/api_list_en.md#jacobi-eigensolver-parameters) for object lifetime, settings and result queries on all supported architectures. [syevj_info_internal.h](syevj_info_internal.h) defines the Host object that solvers use to read settings and record results.

## Integrating the computation APIs

A5 supports single and batched eigensolvers for FP32 real symmetric and FP32 complex Hermitian matrices. Each solver's Host entry point plans its workspace, launches kernels and passes them the required scalar values. The `aclsolverSyevjInfo_t` object lives on the Host. Serialize all operations on the same object.

| Computation directory | Eigenvalue order | Result recording after a solve |
| --- | --- | --- |
| [syevj](../../syevj/README_en.md) | Ascending | `RecordResult(residual, executedSweeps)` |
| [cheevj (A5)](../../../docs/en/dn_cheevj.md) | Ascending | `RecordResult(residual, executedSweeps)` |
| [syevjBatched](../../syevj_batched/README_en.md) | Controlled by `sortEig` | `RecordBatched()` |
| [cheevjBatched](../../../docs/en/cheevj_batched.md) | Controlled by `sortEig` | `RecordBatched()` |
| [sygvj](../../sygvj/arch35/README_en.md) | Ascending | `RecordResult(residual, executedSweeps)` |

## Selective builds and tests

Full builds and CMake builds that select `syevj`, `syevj_batched`, `sygvj`, `cheevj` or `cheevj_batched` on A5 through `SOLVER_OPS` compile the shared parameter implementation once. Builds that select only unrelated operators omit these seven APIs.

The [Host unit test](../../../tests/syevj/ut/syevj_info_test.cpp) and [C API smoke test](../../../tests/syevj/syevj_test.c) for the shared parameters live under `tests/syevj`. Run these commands from the repository root. Neither test requires an NPU.

```bash
# Check parameter validation and result state transitions on the Host
python3 -m pytest -q tests/syevj/ut

# After setting up CANN, build the shared library and run only the C API check
bash build.sh --soc=ascend950 --ops=syevj
ctest --test-dir build -R '^syevj_info_c_api$' --output-on-failure
```

On Ascend 950, add `--run` to the build command to include the [Ssyevj device accuracy test](../../syevj/README_en.md#running-the-tests).
