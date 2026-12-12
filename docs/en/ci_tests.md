# ops-solver CI Smoke and UT

The Test phase of the PR pipeline executes Host UT and NPU smoke in parallel. The step timeout of both reusable workflows is 40 minutes, so the total wall clock time of this phase does not exceed 40 minutes.

## Host UT

- workflow: `.gitcode/workflows/ut_action.yml`.
- Entry: `bash scripts/ci/run_host_ut.sh --skip-install`; omitting `--skip-install` locally installs `requirements.txt`.
- Scope: full `test/` host regression (explicitly excluding `tests/cholesky/test_runtime_failures.py` that depends on `torch_npu`, while also covering pure-Host verification suites not named `test_host_*.py`), no NPU required. The pytest process timeout is 2340 seconds, and the workflow step is limited to 40 minutes including dependency installation; the script defaults are consistent with the workflow injection, adjustable with `UT_TIMEOUT_SECONDS`.
- CPack cases use a fixed-version makeself verified by SHA256, and the cache is prepared by `scripts/ci/prepare_makeself.sh`; when CANN exists locally, its makeself can also be used automatically.
- `LD_LIBRARY_PATH` is cleared only within the Host pytest process, avoiding interference of Ascend libraries with numpy/libffi.

## PR Incremental Smoke

- workflow: `.gitcode/workflows/smoke_action.yml`.
- Entry: `bash scripts/ci/run_smoke.sh pr_filelist.txt`. The change list is uploaded to OBS by PreBuild, then explicitly downloaded by this workflow; CI fails when the list is empty or missing, and never passes falsely.
- `scripts/ci/select_ops.py` selects operators from the changed paths:
  - `src/<op>/`, `tests/<op>/`: test only the corresponding operator.
  - Common headers, `src/utils`, common test utilities, and the build system: test all discoverable operators, and the run is still constrained by the total timeout.
  - Complex QR common code: expanded to its associated operator tests.
  - Changes to CI/workflow/CI scripts themselves: run the 16×16 Spotrf self-check sample described below.
  - Changes with no device impact such as documentation only: explicitly skip device smoke.
  - Paths not recognized by the preceding rules and not pure documentation always fall back to all operators (fail-closed); when the selected operators are empty, only `reason=none` is allowed to exit 0, and other reasons fail as configuration errors, producing no false pass.
- Tests not supported by the current chip are skipped by the existing SoC gate in their `tests/<op>/CMakeLists.txt`, and no operator list that easily becomes outdated is maintained. When the binary is missing, skipping is allowed only when the gate message exists in the build log and the build tree has no test target for that operator; for operators that unconditionally print gate-type warnings but normally generate test targets (such as ccgels/cungqr/cunmqr), a missing binary is always treated as a build failure.
- Consistent with `build.sh --run`: Real LU/QR standalone suites come with small-scale functional and boundary cases, and Sgetrf additionally performs subnormal number regression; other suites lacking data scripts only do compilation checks and explicitly skip execution.
- Operators are run one by one after one build. The total budget is 2340 seconds and the per-operator execution budget is 240 seconds, plus a 30-second force-exit grace period; the script defaults are consistent with the workflow injection, and the two values can be adjusted with `SMOKE_TIMEOUT_SECONDS` and `SMOKE_TEST_TIMEOUT_SECONDS` respectively. The total budget is set below the workflow step 40-minute upper limit, reserving a 60-second diagnostic margin for log archiving.

Local examples:

```bash
# Full Host UT (after specifying the conda environment)
bash scripts/ci/run_host_ut.sh --skip-install

# Select operators by the PR file list
bash scripts/ci/run_smoke.sh pr_filelist.txt

# Explicitly run the 16x16 Cholesky real-device sample
SOC_VERSION=ascend910b DEVICE_ID=0 bash scripts/ci/run_smoke.sh spotrf

# Full operator smoke, not equal to the official full performance/accuracy acceptance
bash scripts/ci/run_smoke.sh all

# CI selector, timeouts, and small-scale pipeline samples without NPU access
python3 -m pytest -q tests/common/test_host_ci_smoke.py
```

The Spotrf sample reuses the repository's existing `gen_data.py`, test binary, and `verify_result.py`, explicitly passes `--n 16`, covers real CANN compilation, NPU Cholesky execution, and Cholesky reconstruction accuracy verification, and does not mix performance regression into PR smoke.
