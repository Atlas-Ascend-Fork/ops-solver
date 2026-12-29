# ops-solver CI Smoke and UT

The Test phase of the PR pipeline executes Host UT and NPU smoke in parallel. The timeouts below start counting when each script launches its bounded command; dependency preparation, change-list download and log archiving add to the pipeline duration on top of them.

## Gate division

Checks are split across three layers: `.pre-commit-config.yaml` keeps only commit-quality hooks (formatting, spelling, and open-source compliance) (#1545); Host test regressions run in full under the HostUT gate of this stage; operator function and accuracy regressions run incrementally under the PreSmoke gate according to the PR changed-file list. The Host test hooks formerly hooked into pre-commit were slimmed away with #1545; those tests run only through HostUT/PreSmoke and must not flow back into pre-commit (guarded by `tests/common/test_host_pre_commit_hooks.py`).

## Performance regression (optional, manual)

- Entry: `bash scripts/ci/run_perf.sh [op ...]` (requires a performance environment), defaults to `sgeqrf xlarft sorgqr sormqr sgels cheevj`; override with `PERF_OPS` or arguments.
- Coverage: sgeqrf (`perfsweep <cases>`), xlarft (`perf`), sorgqr/sormqr/sgels (`perfsweep`), cheevj (`cheevj_benchmark`). The cholesky native benchmark needs a config file and is run manually per `tests/cholesky/README.md`.
- Not wired into the PR pipeline: performance is not a PR gate (issue #1399); results are archived only. This flow is the prerequisite for baseline thresholds.
- `.gitcode/workflows` is maintained by the CI engineering team; once a performance environment and image are ready, the CI team can add a manual workflow that invokes the entry above (issue #1399).

## Host UT

- workflow: `.gitcode/workflows/ut_action.yml`.
- Entry: `bash scripts/ci/run_host_ut.sh --skip-install`; omitting `--skip-install` locally installs `requirements.txt`.
- Scope: full `tests/` host regression (explicitly excluding `tests/cholesky/test_runtime_failures.py` that depends on `torch_npu`, while also covering pure-Host verification suites not named `test_host_*.py`), no NPU required. The pytest process timeout is 2340 seconds, and the workflow step is limited to 40 minutes including dependency installation; the script defaults are consistent with the workflow injection, adjustable with `UT_TIMEOUT_SECONDS`.
- CPack cases use a fixed-version makeself verified by SHA256, and the cache is prepared by `scripts/ci/prepare_makeself.sh`; when CANN exists locally, its makeself can also be used automatically.
- `LD_LIBRARY_PATH` is cleared only within the Host pytest process, avoiding interference of Ascend libraries with numpy/libffi.

## PR Incremental Smoke

- workflow: `.gitcode/workflows/smoke_action.yml`.
- Entry: `bash scripts/ci/run_smoke.sh pr_filelist.txt`. The change list is uploaded to OBS by PreBuild, then explicitly downloaded by this workflow; CI fails when the list is empty or missing, and never passes falsely.
- `scripts/ci/select_ops.py` selects operators from the changed paths:
  - `src/<op>/`, `tests/<op>/`: test only the corresponding operator.
  - Common headers, `src/utils`, common test utilities, and the build system: test all discoverable operators, and the run is still constrained by the total timeout.
  - Complex QR common code: expanded to its associated operator tests.
  - The real-QR MIX common header `src/sgeqrf/kernel/mix_common.hpp` and its three same-directory headers select the smoke tests of `sgels`, `sgeqrf`, `sorgqr`, `sormqr` and `xlarft`.
  - Changes to `gesvdj_host.h`, `gesvdj_launch.h`, `gesvdj_kernel.inc`, `gesvdj_parallel.h`, `gesvdj_device.h` or `gesvdj_scalar.h` in `src/sgesvdj/arch35/` select the smoke tests for `sgesvdj`, `cgesvdj`, `sgesvdj_batched` and `cgesvdj_batched`.
  - Changes to `bidiagonal_host.h`, `gesvdj_device.h` or `gesvdj_scalar.h` also select all six bidiagonal and strided SVD operators. Changes to `gesvdj_parallel.h` also select both strided SVD operators. The family-specific device headers select four bidiagonal operators or two strided SVD operators respectively.
  - Cholesky shared implementations under `src/cpotrf/arch35/`: `cholesky_device.h`, `cholesky_kernels.cpp` and `cholesky_schur.cpp` select `cpotri`, `cpotrs`, `cpotrs_batched` and `cpotrf_batched`; `cholesky_native.cpp` selects only the three solve-side operators, `cholesky_factor.cpp` and `cholesky_panel.cpp` select only `cpotrf_batched`, and `cpotrf.cpp` selects only `cpotri`; any change under that directory also triggers the `cpotrf_950` dedicated fixture.
  - The five real LU test-only headers under `tests/sgetrf/` (`real_lu_adapter_impl.h`, `real_lu_adapter_types.h`, `real_lu_test_common.h`, `real_lu_test_impl.h`, `solver_adapter.h`) select the smoke tests of `sgetri`, `sgetri_batched` and `smatinv_batched`.
  - Changes to CI/workflow/CI scripts themselves: select the Spotrf self-check suite described below.
  - Changes with no device impact such as documentation only: explicitly skip device smoke.
  - Paths not recognized by the preceding rules and not pure documentation always fall back to all operators (fail-closed); when the selected operators are empty, only `reason=none` is allowed to exit 0, and other reasons fail as configuration errors, producing no false pass.
- Tests that do not support the current architecture are declared at two layers, without maintaining an easily outdated chip list: at compile time, `SOLVER_TEST_ARCH` gating in `tests/<op>/CMakeLists.txt` skips the build (the root `CMakeLists.txt` maps `--soc` to arch35 (ascend950*) / arch22 (ascend910*) / arch20 (ascend310p*)); at run time, operators migrated to the declarative framework are gated by `requires_arch` in `tests/<op>/st/cases.json` (the runner maps `--soc` to the same labels). When a binary is missing, skipping is allowed only when the gate message exists in the build log and the build tree has no test target for that operator; for operators that unconditionally print gate-type warnings but normally generate test targets (such as ccgels/cungqr/cunmqr), a missing binary is always treated as a build failure.
- Consistent with `build.sh --run`: Real LU/QR standalone suites come with small-scale functional and boundary cases, Sgetrf additionally performs subnormal number regression; other suites lacking data scripts only do compilation checks and explicitly skip execution.
- Test executables built on the C++ conformance test framework (`tests/common/framework`) are selected together with their operator, for example the LAPACK comparison tests of `sgetrf` and `cgetrf`. CMake lists them in `solver_test_framework_targets.txt` under the build directory, and `build.sh --run` and the smoke scripts run each of them; exit code 0 is a pass. They validate themselves, so they need neither data scripts nor an entry in the scripts. When the main test of an operator, `<op>_test`, is such a test, only that one is run.
- Operators are run one by one after one build. The total budget is 2340 seconds and the per-operator execution budget is 240 seconds, plus a 30-second force-exit grace period; the script defaults are consistent with the workflow injection, and the two values can be adjusted with `SMOKE_TIMEOUT_SECONDS` and `SMOKE_TEST_TIMEOUT_SECONDS` respectively. The total budget is set below the workflow step 40-minute upper limit, reserving a 60-second diagnostic margin for log archiving.

Local examples:

```bash
# Full Host UT (after specifying the conda environment)
bash scripts/ci/run_host_ut.sh --skip-install

# Select operators by the PR file list
bash scripts/ci/run_smoke.sh pr_filelist.txt

# Run all Spotrf smoke cases on an arch22 device
SOC_VERSION=ascend910b DEVICE_ID=0 bash scripts/ci/run_smoke.sh spotrf

# Full operator smoke, not equal to the official full performance/accuracy acceptance
bash scripts/ci/run_smoke.sh all

# CI selector, timeouts, and small-scale pipeline samples without NPU access
python3 -m pytest -q tests/common/test_host_ci_smoke.py
```

The Spotrf sample reuses the repository's existing declarative suite (`tests/spotrf/st/cases.json` + `st/golden.py`) and test binary: `tests/common/solver_smoke/runner.py` generates the data, runs and judges it, covering real CANN compilation, NPU Cholesky execution, and Cholesky reconstruction residual accuracy verification (arch22 gated); performance regression is not mixed into PR smoke.

The `run_smoke.sh spotrf` command selects an operator, not a single matrix. On arch22 it currently runs three cases: `spotrf_16_lower`, `spotrf_16_upper`, and `spotrf_129_upper`. To rerun just the upper-triangular case of order 129 after the build above, use:

```bash
LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    python3 tests/common/solver_smoke/runner.py --op spotrf --build build --soc ascend910b --device 0 --case spotrf_129_upper
```
