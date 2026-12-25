# tests/utils — Shared Test Utilities

Host-side shared Python/C++ utilities, consumed by the `data/gen_data.py` and `data/verify_result.py` of each operator test.

## Python Utilities

| File | Core Interface | Consumers |
|---|---|---|
| verify_utils.py | `read_binary_strict(path, dtype, expected_count=None)` — byte alignment + element count dual validation | sgetrf/cgetrf/sgetrs/cgetrs/cgetri_batched/cmatinv_batched/cheevj/cgeqrf/cholesky/spotrf/cpotrf (direct import); sgetri/cgetri use it indirectly through `run_verification` |
| verify_utils.py | `verify_inverse(input, inv, order, dtype, mismatch)` — the A·A⁻¹ ≈ I verdict | sgetri/cgetri |
| verify_utils.py | `run_verification(input, inv, dtype, mismatch)` — CLI entry: argv order (default 32), invoking verify_inverse, exit codes 0/1 | sgetri/cgetri |
| lu_verify_utils.py | `solve_lu/forward_substitution/backward_substitution` — LU reference solution computation (#612 vectorization) | sgetrs/cgetrs |
| lu_verify_utils.py | `solve_lu(..., trans=)/forward_substitution_transposed/backward_substitution_transposed/inverse_permutation` — multi-level trans transposed-chain reference solutions (#637) | sgetrs/cgetrs |
| lu_verify_utils.py | `verify_trans_cases/trans_output_name` — systematic comparison driver for multiple trans levels, automatically skipping missing levels (#637) | sgetrs/cgetrs |
| lu_verify_utils.py | `load_pivots(path, n)` — 1-based pivot validation + conversion | sgetrs/cgetrs |
| lu_verify_utils.py | `compare_and_report(x_ref, x, n, nrhs)` — eps dual-condition whole comparison (promoted to float64 before comparison, avoiding finite complex component magnitude overflow, #528) | sgetrs/cgetrs |
| lu_verify_utils.py | `resolve_data_dir(sub_dir, caller_file)` — dual layout resolution of the data directory: the repository-root cwd layout takes precedence, otherwise falls back to the data directory of the script | sgetrs/cgetrs |
| lu_verify_utils.py | `contract_warning(n, nrhs, limit, doc)` — prompts when exceeding the documented contract scale (without interrupting) | sgetrs/cgetrs |
| lu_verify_utils.py | `l1norm(a)` — the maximum of column absolute-value sums, as the error denominator of the reference solution | sgetrs/cgetrs (used indirectly through `verify_trans_cases` → `compare_and_report`) |
| lu_verify_utils.py | `run_cli(main_fn)` — CLI exit code semantics (True→0 / False or exception→1) | sgetrf/cgetrf/sgetrs/cgetrs |
| getrf_verify_utils.py | `error_ratio` — relative error (degrading to absolute error when the reference is 0, #703); `report_mismatches` — mismatch statistics and detail output (j-outer i-inner order, 32-item rate limiting); `format_complex_parts` / `format_real` — the log formats of the cgetrf and sgetrf families | cgetrf/sgetrf |
| batched_inverse_fixture.py | `gen_batched_inverse_inputs(case)`/`gen_real_batched_inverse_inputs(case)` — shared fixtures of the batched inverse suites: the complex twins reproduce the legacy `data/gen_data.py` construction under seed 42 (lifting each row's diagonal above the sum of the moduli of the other elements — complex diagonal dominance; the RNG consumption order matches the legacy script, so the bytes consumed by the device are identical to pre-migration); the real twins follow the same-family convention (the construction rule of `tests/sgetri/st/golden.py`) | `st/golden.py` of cgetri_batched/cmatinv_batched/sgetri_batched/smatinv_batched |

## C++ Utilities

| File | Function | Consumers |
|---|---|---|
| test_utils.h | ReadFile/WriteFile device file IO | cgeqrf/cgetrs/sgetrs and other `<op>_test.cpp` |
| test_utils.h | `RunGetrsTransSweep` — the multi-level trans sweep driver of the getrs family: restoring B, invoking the operator, writing to disk per level (#637) | sgetrs/cgetrs `<op>_test.cpp` |
| qr_test_utils.h | Shared assertions of QR tests | sgels, sgeqrf, sorgqr, sormqr, xlarft |
| qr_file_case.h | File-mode helpers of the real QR family (sgeqrf/sorgqr/sormqr) declarative smoke suites: shared building blocks for row-major↔column-major transposition and raw row-major IO; the device invocation sequences (bufferSize query, devInfo hard checks, non-finite output rejection) stay in each `*_test.cpp` caller | `*_test.cpp` of sgeqrf/sorgqr/sormqr (`--files` mode) |
| cholesky/fixture_runner.cpp | Shared invocation and device management of the five Cholesky APIs | cholesky/cpotrf_950, etc. |
| complex_solver_test.h | `Session` (ACL initialization/device/stream/handle and reverse-order release), `RunSingle`/`RunBatched` (read → upload → pointer array → invoke → synchronize → CheckInfo → write to disk): the shared ACL resource management and invocation chain of complex LU family tests | The `<op>_test.cpp` (thin wrappers) of cgetrf/cgetri/cgetri_batched/cmatinv_batched, tests/complex_solver |
| getrf_lapack_test.h | Conformance cases of getrf against the LAPACK `xGETRF` (GoogleTest parameterized): the host-side LAPACK reference factorization, the device-side `info` comparison, the pivot range and the normalized residual; data and reference results are generated at run time, so no data scripts are needed. Depends on the C++ conformance test framework `tests/common/framework` | `sgetrf_lapack_test.cpp`, `cgetrf_lapack_test.cpp` |
| acl_runtime_guard.h | `AclRuntimeGuard` — the ACL/solver resource RAII guard shared by device test entries: on construction, sets initialized/deviceSet in creation order and fills in handle/stream; on destruction, releases in the reverse order handle → stream → device → finalize; early returns and exceptions go through the same destruction path | `<op>_test.cpp` of cheevj/spotrf, complex_qr/profile_case.cpp |
| lu_acl_stub.h | Minimal ACL interface stubs for the LU-family Host entry guards (PointerGetAttributes/GetDevice/MemGetAddressRange/MemcpyAsync with capacity checks/MallocHost, etc.), letting host TUs compile and exercise entry validation without a device library | entry_guards Host regressions of cgetrf/cgetri/complex_solver |

## sys.path Convention

Consumers (`tests/<op>/data/*.py`) inject the `tests/utils` directory through `sys.path.insert` and then `from verify_utils import ...`. New verify scripts should follow the same injection (refer to the `sys.path.insert` block at the head of the `tests/sgetrf/data/verify_result.py` file; do not fix the reference line number, avoiding drift with edits).

## Log Stream Convention

`verify_utils.py` does not execute any `logging.basicConfig` at import time (#662). Module-level log configuration is an import side effect: `basicConfig` is a no-op when the root logger already has handlers, silently swallowing the `stream` declaration of consumers configured later — the 13 Host cases of cpotrf turning red and the cholesky/cheevj output stream offset of #661 both came from this. Each `verify_result.py` must declare the output stream itself at the head of the file, regardless of the import order:

- Scripts requiring stdout: `logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)`;
- Scripts continuing to use stderr: `logging.basicConfig(level=logging.INFO, format="%(message)s")`.

When neither is declared, logging output goes through the lastResort handler (WARNING and above only), and the INFO-level `[Success]`/`[Failed]` conclusions will be swallowed.

## expected_count of verify_utils

The `expected_count` parameter of `read_binary_strict` (issue #598): after passing the expected element count, truncated/appended files report the exact difference at the read point (`expected N elements, got M`) — the main verify scripts have been connected (sgetrf/cgetrf/sgetri/cgetri/cgetri_batched/cmatinv_batched/cheevj/cgeqrf/cholesky/spotrf/cpotrf and fixtures), and some new scripts directly invoking `read_binary_strict` can still omit this parameter (backward compatible, no validation by default).
