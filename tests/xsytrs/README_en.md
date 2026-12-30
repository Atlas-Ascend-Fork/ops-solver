# Xsytrs tests

From the repository root, run the Host UTs with ACL stubs. These check both C signatures, workspace queries, argument indices, stream synchronization, buffer bounds, error handling and double-precision solves without an NPU.

```bash
python3 -m pytest -q tests/xsytrs/ut
```

The 175 Host UTs cover both entry points on unsupported architectures, unchanged outputs on query failure, address limits, pivot validation and failure when writing the second RHS column. Xsytrs also covers real FP64 two-by-two block swaps, upper solves without pivots and copy failures.
FP64 cases check serial and parallel dispatch, thread limits, batch capacity at orders 62 and 63, transfer counts for compact and padded matrices, invalid pivots and output after a read or write failure in the first, middle or final batch. Triangle packing tests cover slice offsets, fallback on allocation failure and errors during kernel launch, stream synchronization, data transfer and memory release.
FP32 cases check order boundaries, block allocation by available core count, RHS grouping and launch arguments. Zero RHS columns must skip the kernel launch.

With CANN configured on Ascend 950PR or 950DT, install the GoogleTest, LAPACK and BLAS test dependencies and run the device tests.

```bash
bash build.sh --soc=ascend950 --ops=xsytrs --run
```

`xsytrs_test` checks workspace queries and a two-by-two block with a purely imaginary off-diagonal. `xsytrs_lapack_test` takes factors from LAPACK `xSYTRF`, compares against `xSYTRS` and checks that factors, pivots and padding remain intact. LAPACK is a test dependency only.

`st/xsytrs_cases.inc` registers 1000 LAPACK comparisons. `st/xsytrs_boundary.cpp` covers empty inputs, argument errors, pivot validation and overflow recovery on the parallel path. Together they provide 1050 ST cases.

| Level | Cases | Checks |
| --- | ---: | --- |
| L0 | 17 | Both triangles, disabled pivoting, two-by-two swaps and empty matrices |
| L1 | 697 | Orders 1 through 257, compact and padded matrices, disabled pivoting, one- and two-row swaps, random inputs and zero RHS columns |
| L2 | 20 | Argument indices, pivot and output aliasing, span overflow, Host workspace, malformed pivots and unchanged RHS after FP32 pivot rejection |
| Parallel | 316 | 223 FP32 and 65 FP64 LAPACK comparisons, 4 tests for pivot validation and overflow recovery, 4 tiled multi-RHS tests and 8 single-RHS pivot boundary and cancellation tests, plus 6 multi-RHS panel tests, 6 cross-panel cancellation tests |

Release builds compile the Host solver source with `-O3`. For FP64 with `n >= 32`, multiple Device cores pack the selected triangle of `A`. The library reuses up to 16 MiB of temporary Device memory across slices. The tests check that the solver releases this buffer after a successful synchronization retry and retains it if synchronization fails again. For `n < 32`, a column larger than 16 MiB or a failed allocation, the solver copies the selected triangle one column at a time. The workspace query remains unchanged.

The Host workspace stores the packed factors and holds up to `min(32, floor((n + 1) / 2))` RHS columns per batch. For `ldb = n`, each batch requires one read and one write. For `ldb > n`, each transfer covers only the active elements of one column. The Host selects serial execution or up to four threads for independent columns based on the matrix order, real or complex data type, active column count in the current batch and available CPU cores. It reuses worker threads across batches within a single call.

The Parallel group checks real and complex FP64 solves at orders 127/128/129 with 97 columns, order 384 with 7/8/9 columns and order 256 with 15/16/17 columns. Order-193 cases use 31/32/33 and 63/64/65 columns to check the first two batch boundaries and the last column. The cases cover both triangles, disabled pivoting, row swaps and two-by-two pivots.

FP64 cases at orders 31/32/33, 63/64/65 and 255/256/257 use 33 RHS columns to check transfers of upper and lower factors. The order-1450 complex FP64 case uses a padded upper triangle with a row swap. Its packed factors exceed 16 MiB, exercising the offsets of subsequent slices. Order-192 cases use 64/96/128 columns for two to four full batches. Order 256 with 80 columns, order 384 with 39/40 columns and order 512 with 33/71 columns cover final batches of 16, 7, 8 or 1 column.

For FP32 with `n >= 512`, `1 <= nrhs <= 8` and at least two available cores per column, the solver divides the system into panels of 64 logical rows. A lower solve starts at the first row and an upper solve starts at the last row. If a boundary splits a two-by-two pivot, the panel includes one extra row to keep the pair together. Each panel processes swaps in dependency order. Multiple cores share the remaining row updates and backward dot products.

For 2 to 8 columns, the solver splits the core budget evenly across columns. Each block works on a single column and uses its local rank to distribute row updates and dot products. A single warp records which columns need full dot products after scaling. A separate launch clears this mask after backward substitution and preserves any invalid pivot status. The single-column path needs no extra launches.

Host tests cover the column and core cutoffs, uneven core budgets and block assignment. Device tests check orders 511/512/513 and the 2/8/9 column boundaries. At order 1025 they exercise pivot pairs crossing panels and verify that an invalid pivot leaves every column and padding unchanged. At order 512 only the last of five columns needs overflow recovery. A second run multiplies the factors below the diagonal by 1024 and divides that column by 1024 to exercise the scaled retry for a non-finite partial dot product.

The order-512 cross-panel tests cover both triangles, 1, 2, 5, 8 and 9 RHS columns, and four pairs of factor and RHS magnitudes. In the no-pivot cases, only the last column has nonzero values. The first two inputs overflow when adding two products. The other two overflow during multiplication. The four terms cancel exactly in each case. The expected solution equals the input, including an unchanged padding row. A separate 2-by-2 pivot case exercises two overflowing rows in all eight columns with a swap across panels. Host tests check the retry flags, real and imaginary cutoffs, non-finite subtotals and scaled products.

Single-RHS Host UTs check the dispatch threshold, single-core fallback, core limits, partial blocks and pivot boundaries in both triangles. Single-RHS LAPACK cases at orders 511/512/513 and 575/576/577 cover null pivot pointers, explicit identity pivots, swaps and two-by-two blocks. At order 1025, known solutions exercise a pivot spanning zero-based logical rows 63 and 64 with and without a distant swap. A lower solve also checks that four identical negative indices encode two pairs. An invalid final index or a mismatched second pair must yield `info = -7` and leave B and its padding unchanged.

Other FP32 cases distribute RHS columns across blocks based on the available core count. For `32 <= n <= 4096` and `nrhs > 0`, each group of 32 threads solves one column. When columns outnumber cores, each block runs up to `min(16, floor(16384 / n))` groups in parallel and processes remaining columns in subsequent rounds. This also supports more than 1024 columns.

On the column-based path for `n > 4096`, one group of 32 threads per block solves a column and caches up to 4096 RHS rows at a time on chip. Cross-tile swaps can access rows in global memory. Blocks process remaining columns in a grid-stride loop. For `n < 32`, each thread solves one column at a time in a grid-stride loop.

Host tests check dispatch at orders 4095, 4096 and 4097, per-block capacity and multiple rounds at order 8193. Device tests cover a two-by-two pivot spanning tiles in an order-4097 lower factor and a cross-tile swap in an order-4098 upper factor. Both use 73 right-hand sides to exercise a second round on 72 cores. They check that invalid pivots leave B unchanged and verify the solution and padding for valid pivots.

Additional device cases cover pivoting at orders 1025, 1153 and 1536. The Parallel group covers orders 31/32/33, 511/512/513 and 1023/1024/1025. Order-35 cases use 33 RHS columns and counts just below, at and just above 64, 72, 80, 96, 128, 256, 1024 and 1152. Order-256 cases use 128 and 129 columns. Additional cases use 129 columns at order 1024 and 4097 columns at order 35 to exercise multiple rounds. Tests cover both triangles, row swaps and two-by-two pivots, checking the solution and padding through the final column. Order-17 systems with one RHS check that the padding of A and B remains unchanged when their leading dimensions differ.

For both triangles at order 32 with 32 RHS columns, invalid pivots include zero, `2^32 + 1`, a lone negative entry and a mismatched negative pair. The API must return success with `info = -7` after synchronization. Factors, pivots and B including padding must remain unchanged. The overflow test uses an unpivoted order-32 lower factor with D equal to the identity and ones below the diagonal only in the first column of L. The single RHS starts and ends with zero and alternates `+2e38` and `-2e38` in between. Like signs overflow during tree reduction while adjacent terms cancel in order. The test requires `info = 0` and exact elementwise equality with the original B.

For LAPACK comparisons, the maximum absolute difference from the reference divided by `max(1, max(abs(Xref)))` must be at most `64 * n * eps`. The componentwise backward error `abs(A X - B) / (abs(A) abs(X) + abs(B))` has the same limit. Here `eps` is machine epsilon for the real component type.

The order-512 single-RHS case places cancelling terms in separate panels. For very large values after diagonal scaling, backward substitution uses full-column dot products with an ordered retry to avoid overflowing partial sums. The result must reproduce B exactly with `info = 0`.

The first command runs L0. Replace both occurrences of `L0` with `L1` or `L2` to run that level. The second runs the entire Parallel group. The third selects only its single-RHS LAPACK comparisons and single-RHS pivot and cancellation tests. The fourth runs only the FP64 LAPACK comparisons in the Parallel group.

```bash
GTEST_FILTER='L0/*:XsytrsBoundary.L0_*' bash build.sh --soc=ascend950 --ops=xsytrs --run
GTEST_FILTER='Parallel/*' bash build.sh --soc=ascend950 --ops=xsytrs --run
GTEST_FILTER='Parallel/*.*_R1_P*:Parallel/*Guard.SingleRhs*' bash build.sh --soc=ascend950 --ops=xsytrs --run
GTEST_FILTER='Parallel/*Lapack.Solve/D_*:Parallel/*Lapack.Solve/Z_*' bash build.sh --soc=ascend950 --ops=xsytrs --run
```
