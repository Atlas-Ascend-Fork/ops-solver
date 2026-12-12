# cpotrf_950 Sample (Ascend 950 C API)

## Operator Description

- This sample drives [aclsolverCpotrf](../../docs/en/cpotrf.md) (Cholesky factorization of Ascend 950 complex Hermitian positive definite matrices, including the `aclsolverCpotrf_bufferSize` workspace query), completing bufferSize query, Device column-major matrix loading, LOWER/UPPER bidirectional factorization, and bitwise determinism checks case by case per the fixtures list.
- Matrices are COMPLEX64 and Device column-major; `n ∈ [0, 4096]`, `lda >= max(1, n)`, with padding retained; `devInfo` is written each time (0 for success, negative for invalid parameters, positive for the non-positive definite position). For the complete contract, see the [cpotrf API description](../../docs/en/cpotrf.md).

## Directory Structure Introduction

```text
cpotrf_950/
├── CMakeLists.txt      # Test target build configuration
├── cpotrf_950_test.cpp # Thin entry of CholeskyTest::Run (fixture_runner drives all cases)
└── data/
    ├── gen_data.py      # Generates the fixtures cases (input/manifest.tsv and per-case inputs/golden)
    └── verify_result.py # fixtures.verify: two-step LAPACK residual verdict
```

## Build and Run

```bash
bash build.sh --ops=cpotrf_950 --soc=ascend950 --run
```

Run flow: `gen_data.py` generates the cases → `cpotrf_950_test` executes the NPU invocations and bitwise determinism checks → `verify_result.py` validates per the [LAPACK residual convention](../../docs/en/cpotrf.md). Data generation must be executed before running the test binary directly, and the input/output artifacts of the previous run must be cleaned.

- For the complete numerical/contract gates and the general test with configurable dimensions, batch, and padding, see [tests/cholesky](../cholesky/README_en.md).
- On non-950 SoCs, this test is skipped or reports architecture not supported per the in-repo build conventions.
