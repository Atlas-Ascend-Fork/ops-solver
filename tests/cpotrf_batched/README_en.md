# cpotrf_batched Sample (Ascend 950 C API)

## Operator Description

- This sample drives [aclsolverCpotrfBatched](../../docs/en/cpotrf_batched.md) (per-matrix Cholesky factorization on a Device pointer array), completing pointer array loading, LOWER/UPPER factorization, and bitwise determinism checks case by case per the fixtures list.
- Matrices are COMPLEX64 and Device column-major; `n ∈ [0, 4096]`, `batchSize ∈ [0, 1000000]`, `lda >= max(1, n)`; `infoArray` writes the status per batch. For the complete contract, see the [cpotrf_batched API description](../../docs/en/cpotrf_batched.md).

## Directory Structure Introduction

```text
cpotrf_batched/
├── CMakeLists.txt           # Test target build configuration
├── cpotrf_batched_test.cpp  # Thin entry of CholeskyTest::Run (fixture_runner drives all cases)
└── data/
    ├── gen_data.py          # Generates the fixtures cases (input/manifest.tsv and per-case inputs/golden)
    └── verify_result.py     # fixtures.verify: two-step LAPACK residual verdict
```

## Build and Run

```bash
bash build.sh --ops=cpotrf_batched --soc=ascend950 --run
```

Run flow: `gen_data.py` generates the cases → `cpotrf_batched_test` executes the NPU invocations and bitwise determinism checks → `verify_result.py` validates per the LAPACK residual convention. Data generation must be executed before running the test binary directly, and the input/output artifacts of the previous run must be cleaned.

- For the complete numerical/contract gates and the general test with configurable dimensions, batch, and padding, see [tests/cholesky](../cholesky/README_en.md).
