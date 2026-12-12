# cpotrs Sample (Ascend 950 C API)

## Operator Description

- This sample drives [aclsolverCpotrs](../../docs/en/cpotrs.md) (solving A·X = B using existing Cholesky factors, overwriting the right-hand side in place), completing factor and RHS loading, LOWER/UPPER solving, and bitwise determinism checks case by case per the fixtures list.
- The input must be the factors output by aclsolverCpotrf; matrices are COMPLEX64 and Device column-major; `n ∈ [0, 4096]`, `nrhs ∈ [0, 128]`, `lda/ldb >= max(1, n)`; `devInfo` is written each time. For the complete contract, see the [cpotrs API description](../../docs/en/cpotrs.md).

## Directory Structure Introduction

```text
cpotrs/
├── CMakeLists.txt  # Test target build configuration
├── cpotrs_test.cpp # Thin entry of CholeskyTest::Run (fixture_runner drives all cases)
└── data/
    ├── gen_data.py      # Generates the fixtures cases (input factors, RHS, and golden)
    └── verify_result.py # fixtures.verify: two-step LAPACK residual verdict
```

## Build and Run

```bash
bash build.sh --ops=cpotrs --soc=ascend950 --run
```

Run flow: `gen_data.py` generates the cases → `cpotrs_test` executes the NPU invocations and bitwise determinism checks → `verify_result.py` validates per the LAPACK residual convention. Data generation must be executed before running the test binary directly, and the input/output artifacts of the previous run must be cleaned.

- For the complete numerical/contract gates and the general test with configurable dimensions, batch, RHS, and padding, see [tests/cholesky](../cholesky/README_en.md).
