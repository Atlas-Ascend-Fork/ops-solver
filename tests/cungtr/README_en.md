# Cungtr tests

Run these commands from the repository root. The 52 Host tests use pytest, C11 and C++17 compilers, and a local ACL stub. They check both C signatures, the unsupported-architecture stubs, stream and buffer checks, workspace sizes, error reporting, failed device or context queries, address offsets and buffer preservation on rejected calls. Scalar kernel tests exercise two noncommuting reflectors and zero coefficients. Seven scheduling tests check the dispatch threshold, empty and partial panels, column assignment, multiple rounds, core limits and large orders.

```bash
python3 -m pytest -q tests/cungtr/ut
```

The Device tests require Ascend 950, a configured CANN environment, GoogleTest, LP64 LAPACK and BLAS.

```bash
bash build.sh --soc=ascend950 --ops=cungtr --run
```

The two basic Device tests in `cungtr_test` check the workspace query and exact output for one active reflector with NaNs in the unused input. `cungtr_lapack_test` runs 584 ST cases, including 560 LAPACK comparisons, from `st/cungtr_cases.inc` and `st/cungtr_boundary.cpp`.

| Level | Cases | Checks |
| --- | ---: | --- |
| L0 | 5 | Both triangles, small matrices, empty input |
| L1 | 525 | Orders from 1 to 514, padding, random, diagonal, tridiagonal and scaled inputs, and padded empty input |
| L2 | 20 | Invalid shapes, negative or insufficient workspace, pointer locations, overlap and input preservation |
| Parallel | 34 | Dispatch and panel boundaries, padded strides, multiple rounds and inactive reflectors |

Of the 524 nonempty L1 cases, 520 combine 26 orders, both triangles, two padding sizes and five matrix variants. Four additional random cases cover orders 257 and 514. At order 514 the longest reflector spans 513 entries, requiring a second pass by a 512-thread block. The 528 nonempty L0 and L1 cases and 32 of the 34 Parallel cases use LAPACK as the reference.

Orders up to 64 use the original kernel. From order 65, the kernel processes up to 16 reflectors per panel. Multiple cores update the existing columns of Q in parallel. Once these updates finish, the same stream forms the new columns in order, preserving the packed reflectors until their last use. The workspace remains `max(0, n - 1)` elements.

The Parallel group tests both triangles with padded column strides. Its 30 random cases cover orders 63–66, 80–82, 127–130, 289–290 and 305–306. At order 306, the last panel updates 304 existing columns, requiring a second round on 72 cores with four columns per block. Two additional cases at order 130 set `tau` to zero on both sides of panel boundaries and fill the corresponding inactive vectors with NaNs on the Device. These cases check that skipped reflectors do not affect Q.

LAPACK `CHETRD` produces the reflectors. The Device and LAPACK `CUNGTR` use the same reflectors. NaNs replace the tridiagonal and opposite triangle on input to the Device. Each test checks `devInfo`, padding and `tau`, requires a maximum absolute element error of at most `8 * n * eps` and checks `‖Q^H Q − I‖₁ / (n * eps) < 30` in double precision. Here `eps` is the FP32 machine epsilon.

Two independent Parallel cases check a lower factor at order 4098 and an upper factor at order 4099. They apply two sparse reflectors of widths 4096 and `n - 1` across the column cache boundary. The second reflector must update a column from the preceding panel. The tests check every column of Q against the exact permutation with its phase factors, along with padding, `tau` and `devInfo`. These cases do not use LAPACK.

The first command runs L0. Replace both occurrences of `L0` with `L1` or `L2` to switch levels. The second command runs only the Parallel group.

```bash
GTEST_FILTER='L0/*:CungtrBoundary.L0_*' bash build.sh --soc=ascend950 --ops=cungtr --run
GTEST_FILTER='Parallel/*:CungtrBoundary.Parallel_*' bash build.sh --soc=ascend950 --ops=cungtr --run
```
