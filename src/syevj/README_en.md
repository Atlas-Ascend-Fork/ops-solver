# Ssyevj

[简体中文](README.md) · [API and example](../../docs/en/syevj.md) · [Shared Jacobi parameters](../utils/jacobi/README_en.md)

Ssyevj computes all eigenvalues and optional eigenvectors of a single real symmetric FP32 matrix on Ascend 950.

## Implementation

The [host entry point](arch35/ssyevj_host.cpp) validates arguments, sizes the workspace, and selects the core count. The [shared data structures](arch35/ssyevj_tiling_data.h) define tile sizes, launch parameters, and results. The [device implementation](arch35/ssyevj_kernel.cpp) launches one kernel per nonempty matrix.

- For $1 \le n \le 32$, one vector core uses SIMT to perform all Jacobi sweeps in its unified buffer (UB).
- For $n > 32$, each round pairs $16 \times 16$ diagonal tiles using a [round-robin schedule](arch35/ssyevj_kernel.h). Vector cores rotate each $32 \times 32$ submatrix in UB and accumulate its transformation $J_i$. [Cube cores](arch35/ssyevj_cube.h) compute $A_{ij} \leftarrow J_i^T A_{ij} J_j$ in FP32 and store the result and its transpose in symmetric positions. VECTOR mode also updates $Q_i \leftarrow Q_i J_i$ and normalizes each eigenvector before output.

## Running the tests

Run these commands from the repository root. Host unit tests run without an NPU. For device tests, [set up CANN and install GoogleTest, LAPACK, and BLAS](../../docs/en/install/quick_install.md).

```bash
# Host unit tests
python3 -m pytest -q tests/syevj/ut tests/common/test_host_framework_lapack.py

# Build and run the C API and device tests
NPU_DEVICE_ID=0 bash build.sh --soc=ascend950 --ops=syevj --run
```

After building, use GoogleTest filters to run individual cases. Replace `dense_lower_33` in the first command with any CSV `case_name`.

```bash
# Dense matrix of order 33, lower triangle
NPU_DEVICE_ID=0 GTEST_FILTER='Cases/SsyevjLapack.MatchesLapackReference/dense_lower_33' \
    ctest --test-dir build -R '^ssyevj_lapack$' -V

# Blocked solver regression for order 2049
NPU_DEVICE_ID=0 GTEST_FILTER='SsyevjTest.DenseMatrixSpansMultiplePanelsPerVectorCore' \
    ctest --test-dir build -R '^ssyevj_lapack$' -V
```

## Test cases

The [device test](../../tests/syevj/syevj_lapack_test.cpp) reads [ssyevj_test.csv](../../tests/syevj/ssyevj_test.csv) at startup and registers one case per row. Keep the header, use unquoted fields, and enter the upper and lower triangles on separate rows. CSV-only changes require no rebuild. Each case runs VECTOR and NOVECTOR and compares the results against LAPACK using the [accuracy criteria](../../docs/en/syevj.md#accuracy-tests).

| Field | Accepted values |
|---|---|
| `case_name` | A unique name containing only ASCII letters, digits, and underscores |
| `matrix_type` | `ZERO`, `INDEFINITE`, `RANK_ONE`, `TRIDIAGONAL`, `CLUSTERED`, or `DENSE` |
| `uplo` | `LOWER` for the lower triangle or `UPPER` for the upper triangle |
| `n` | A positive matrix order. Use 2 for `INDEFINITE`. |
| `scale_exponent` | An integer $e$ from -149 to 127. The factor $2^e$ scales the random entries of `DENSE` or the perturbation of `CLUSTERED`. Use 0 for all other types. |

Additional C++ cases cover argument validation, convergence boundaries, and a regression for order 2049. This regression exercises multiple tile pairs per vector core and a partial final tile. It compares all eigenvalues from upper-triangle VECTOR and lower-triangle NOVECTOR and checks the unit length and residual $Aq_j-W[j]q_j$ for columns 0, 1024, and 2048. It skips `DSYEV` and full matrix reconstruction.
