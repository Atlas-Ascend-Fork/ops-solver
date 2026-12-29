# Xhetrf tests

```text
xhetrf/
├── CMakeLists.txt
├── xhetrf_test.cpp
├── xhetrf_lapack_test.cpp
├── st/
│   ├── xhetrf_boundary.cpp
│   └── xhetrf_cases.inc
└── ut/
```

Run from the repository root. The Host tests use ACL stubs to check API signatures and argument handling without an NPU.

```bash
python3 -m pytest -q tests/xhetrf/ut
```

Device tests require Ascend 950, a configured CANN environment, and the test framework dependencies GoogleTest, LAPACK and BLAS.

```bash
bash build.sh --soc=ascend950 --ops=xhetrf --run
```

`XhetrfBufferSize` checks empty problems, dimensions, compute types and null outputs. Compute tests cover both triangles, disabled pivoting, interchanges, two-by-two pivots, singular matrices and short workspace. They undo the elimination and interchanges in reverse order, compare the reconstructed matrix with the input, and check paired pivots and `info`. Hermitian matrices use the conjugate transpose.

Complex inputs are covered at FP32 and FP64. FP32 runs on the device. For `n > 128`, multiple cores share the trailing matrix updates by column. A single thread block cooperatively factors the last 64 rows and columns, or 63 when a two-by-two pivot straddles the boundary. FP64 uses the Host workspace for double-precision arithmetic after stream synchronization.

The command runs 971 tests on A5, including 5 basic tests in `xhetrf_test` and 966 system tests in `xhetrf_lapack_test`. The system tests cover 22 empty or invalid inputs and 944 nonempty matrices compared against LAPACK `xHETRF`. The latter include 216 Reference, 6 L0, 668 L1 and 54 Parallel cases.

Each comparison checks `info` and reconstructs the matrix from each factorization using its own pivots. The tests require `‖A_reconstructed − A‖₁ / (n·eps·‖A‖₁) < 30`, where eps is the machine epsilon of the real component type. Zero matrices require zero reconstruction error. Matching pivot sequences also allow direct factor comparison. Cases with pivoting disabled first verify that LAPACK used only one-by-one blocks without interchanges.

## Development self-checks

`xhetrf_lapack_test.cpp` includes `st/xhetrf_cases.inc` to generate and register the L0, L1 and Parallel parameterized cases. `st/xhetrf_boundary.cpp` covers empty matrices at L0 and L1 and invalid inputs at L2.

Of the 70 Host UTs, the original 60 cover complex factorization, the second diagonal test in pivot selection, upper triangle ties, degenerate blocks, invalid enums, workspace limits, environment and stream query failures, cross-device addresses, interior matrix pointers and transfer failures. The suite also compiles the non-950 implementation separately and verifies that both entries return `ACLSOLVER_STATUS_ARCH_MISMATCH` without modifying outputs.

The 10 new Host UTs check empty updates, the parallel dispatch threshold, partial blocks, core limits and fallback, overflow at large orders, and the transition to the tail after one-by-one and two-by-two pivots in both triangles. The distribution checks verify that each trailing column is assigned exactly once.

Pointer tests verify that a valid handle, both workspace size outputs and the FP64 Host workspace remain usable when the runtime cannot identify an ordinary Host address. These arguments reject known Device pointers. The tests also check rejection of a misaligned Host workspace and a matrix whose Device location cannot be confirmed.

`workspace_limit` queries byte counts without allocating large matrices. On a 64-bit Host, the largest matrix that fits also leaves room for the pivot array. With the same Host tests compiled using `-m32`, a complex FP64 matrix of order 11,585 plus its pivots exceeds the 32-bit `PTRDIFF_MAX`. The test checks for an invalid argument status and unchanged outputs.

| ST group | Cases | Checks |
| --- | ---: | --- |
| Reference | 216 | LAPACK comparisons for both complex types and triangles across eight orders from 1 to 257 |
| L0 | 7 | Quick coverage of both data types, both triangles and an empty matrix |
| L1 | 669 | 576 combinations of 12 orders, both triangles, two complex types, two leading dimensions and six matrix variants, plus 92 compact cases and one padded empty matrix |
| L2 | 20 | Status, `info` and untouched data checks for invalid calls, including a short leading dimension, Host pivots, null `info`, aliased size outputs and a Device pointer passed as Host workspace |
| Parallel | 54 | FP32 dispatch, block boundaries and the transition to the tail for both triangles with compact and padded storage |

The six L1 variants exercise diagonally dominant, random, singular, unpivoted, two-by-two pivot and interchange cases. The 92 compact cases use `lda = n` for `n = 1, 2, 33, 65, 129`, complementing the Reference cases with `lda = n + 5`. Order one excludes interchanges and two-by-two pivots.

Parallel tests random matrices at `n = 127, 128, 129, 130, 159, 160, 161, 255, 256, 257, 289` and checks disabled pivoting, interchanges, two-by-two pivots and singular matrices at selected orders. Tied candidates check the pivot selection order. With 66 or 65 rows remaining, a two-by-two pivot ends just before the tail or straddles the boundary, respectively. When both the first and last pivots are singular, `info` must retain the first singular index encountered.

Each generated nonempty case checks the exact Host and Device byte counts returned by the workspace query. For comparable outputs, the maximum element difference divided by the larger of 1 and the maximum absolute reference element must be at most `64 * n * eps`. Random matrices with different valid pivot sequences use separate reconstruction checks.

Run one level from the repository root after loading CANN. Replace `L0` in both patterns with `L1` or `L2` for the other levels.

```bash
GTEST_FILTER='L0/*:XhetrfBoundary.L0_*' bash build.sh --soc=ascend950 --ops=xhetrf --run
```

To run only the 54 Parallel comparisons, use the following filter.

```bash
GTEST_FILTER='Parallel/HetrfLapack.*' bash build.sh --soc=ascend950 --ops=xhetrf --run
```
