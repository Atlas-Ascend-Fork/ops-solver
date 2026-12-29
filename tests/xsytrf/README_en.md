# Xsytrf tests

```text
xsytrf/
├── CMakeLists.txt
├── xsytrf_test.cpp
├── xsytrf_lapack_test.cpp
├── st/
│   ├── xsytrf_boundary.cpp
│   └── xsytrf_cases.inc
└── ut/
```

Run from the repository root. The Host tests use ACL stubs to check API signatures and argument handling without an NPU.

```bash
python3 -m pytest -q tests/xsytrf/ut
```

Device tests require Ascend 950, a configured CANN environment, and the test framework dependencies GoogleTest, LAPACK and BLAS.

```bash
bash build.sh --soc=ascend950 --ops=xsytrf --run
```

`XsytrfBufferSize` checks empty problems, dimensions, compute types and null outputs. Compute tests cover both triangles, disabled pivoting, interchanges, two-by-two pivots, singular matrices and short workspace. They undo the elimination and interchanges in reverse order, compare the reconstructed matrix with the input, and check paired pivots and `info`. Complex symmetric matrices use ordinary transpose.

Both real and complex inputs are covered at FP32 and FP64. FP32 runs on the device. FP64 uses the Host workspace for double-precision arithmetic after stream synchronization.

The same command runs the separate `xsytrf_lapack_test` target. Its original 432 cases compare against LAPACK `xSYTRF` at eight orders from 1 to 257. Each case checks `info` and reconstructs the matrix from each factorization using its own pivots. The tests require `‖A_reconstructed − A‖₁ / (n·eps·‖A‖₁) < 30`, where eps is the machine epsilon of the real component type. Zero matrices require zero reconstruction error. Matching pivot sequences also allow direct factor comparison. The 64 cases with pivoting disabled first verify that LAPACK used only one-by-one blocks without interchanges.

## Development self-checks

`xsytrf_lapack_test.cpp` includes `st/xsytrf_cases.inc` to generate and register the L0 and L1 parameterized cases. `st/xsytrf_boundary.cpp` covers empty matrices at L0 and L1 and invalid inputs at L2. All three levels run in `xsytrf_lapack_test` alongside the original `Reference` suite.

Of the 51 Host UTs, 45 cover real and complex FP64 factorization, pivot retention and interchange, degenerate blocks, invalid enums, workspace limits, environment, stream, pointer attribute and address range query failures, and matrix, pivot and info transfer failures. The other 6 check division range, subnormal handling and the sign of infinite components at both `-O0` and `-O2`.

The `UnitInfComponent` tests check that positive and negative infinity map to +1 and −1 respectively for FP32 and FP64. Both signs of zero, NaNs and finite boundary values must yield positive zero. Run the device command above on Ascend 950 to verify SIMT kernel compilation and run the original cases and the system tests below.

Pointer tests verify that a valid handle, both workspace size outputs and the FP64 Host workspace remain usable when the runtime cannot identify an ordinary Host address. These arguments reject known Device pointers. The tests also check rejection of a misaligned Host workspace and a matrix whose Device location cannot be confirmed.

`workspace_limit` queries byte counts without allocating large matrices. On a 64-bit Host, the largest matrix that fits also leaves room for the pivot array. With the same Host tests compiled using `-m32`, a complex FP64 matrix of order 11,585 plus its pivots exceeds the 32-bit `PTRDIFF_MAX`. The test checks for an invalid argument status and unchanged outputs.

| Level | Cases | Checks |
| --- | ---: | --- |
| L0 | 7 | Quick coverage of all four data types, both triangles and an empty matrix |
| L1 | 577 | diagonally dominant, random, singular, unpivoted, 2x2 pivot and row interchange inputs across 6 orders, both triangles, four data types and two leading dimensions, plus a padded empty matrix |
| L2 | 14 | Invalid calls, status and info handling, and protection of untouched data |

Each generated nonempty case checks the exact Host and Device byte counts returned by the workspace query. For comparable outputs, the maximum element difference divided by the larger of 1 and the maximum absolute reference element must be at most `64 * n * eps`. Random matrices with different valid pivot sequences use separate reconstruction checks.

Run one level from the repository root after loading CANN. Replace `L0` in both patterns with `L1` or `L2` for the other levels.

```bash
GTEST_FILTER='L0/*:XsytrfBoundary.L0_*' bash build.sh --soc=ascend950 --ops=xsytrf --run
```
