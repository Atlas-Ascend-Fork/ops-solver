# cpotri Sample (Ascend 950 C API)

## Operator Description

- This sample drives [aclsolverCpotri](../../docs/en/cpotri.md) (inversion of complex Hermitian positive definite matrices using existing Cholesky factors, including the `aclsolverCpotri_bufferSize` workspace query), completing factor loading, LOWER/UPPER inversion, and bitwise determinism checks case by case per the fixtures list.
- The input must be the factors output by aclsolverCpotrf; matrices are COMPLEX64 and Device column-major; `n ∈ [0, 4096]`, `lda >= max(1, n)`, with padding retained; `devInfo` is written each time. For the complete contract, see the [cpotri API description](../../docs/en/cpotri.md).

## Directory Structure Introduction

```text
cpotri/
├── CMakeLists.txt   # Test target build configuration
├── cpotri_test.cpp  # Thin entry of CholeskyTest::Run (fixture_runner drives all cases)
└── data/
    ├── gen_data.py      # Generates the fixtures cases (input factors, RHS, and golden)
    └── verify_result.py # fixtures.verify: two-step LAPACK residual verdict
```

## Build and Run

```bash
bash build.sh --ops=cpotri --soc=ascend950 --run
```

Run flow: `gen_data.py` generates the cases → `cpotri_test` executes the NPU invocations and bitwise determinism checks → `verify_result.py` validates per the LAPACK residual convention. Data generation must be executed before running the test binary directly, and the input/output artifacts of the previous run must be cleaned.

- For the complete numerical/contract gates and the general test with configurable dimensions, batch, and padding, see [tests/cholesky](../cholesky/README_en.md).
