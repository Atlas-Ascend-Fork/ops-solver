# Cgetrf

## Product Support

This implementation supports the Ascend950 series and has been verified on Ascend950PR. Other architectures return `ACLSOLVER_STATUS_ARCH_MISMATCH`.

## Upstream and Downstream APIs

- [Cgetri inversion](cgetri.md): also an Ascend 950 API. The Device column-major packed LU can be directly reused;
- [Cgetrs solving](cgetrs.md): **platform mutual exclusion note** — Cgetrs supports only Atlas A2/A3 (this API is 950-specific), so the two cannot be chained on the same platform. In addition, Cgetrs uses the Host row-major order contract (this API uses Device column-major order), so cross-platform use requires copying and rearranging.

## Function Description

Performs in-place LU factorization on an `m × n` complex matrix. Let `k = min(m, n)`. The output stores the `m × k` unit lower trapezoidal factor L and the `k × n` upper trapezoidal factor U merged, and the unit diagonal of L is not stored separately.
The pivots record the row swaps executed in column order; applying these swaps in sequence yields `P * A = L * U`.
Partial pivot selection uses `abs(real) + abs(imag)`, and when they are equal, the row with the smaller row number is selected.

## Function Prototype

```cpp
aclsolverStatus_t aclsolverCgetrf_bufferSize(
    aclsolverHandle_t handle,
    int m,
    int n,
    aclFloatComplex* A,
    int lda,
    int* Lwork);

aclsolverStatus_t aclsolverCgetrf(
    aclsolverHandle_t handle,
    int m,
    int n,
    aclFloatComplex* A,
    int lda,
    aclFloatComplex* Workspace,
    int* devIpiv,
    int* devInfo);
```

## Parameter Description

| Parameter | Location and Direction | Description |
| --- | --- | --- |
| `handle` | Host, input | The created solver handle, using the stream it has set |
| `m`, `n` | Host, input | `0 ≤ m ≤ 4096`, `0 ≤ n ≤ 8192`; when over the limit, both entries return `ACLSOLVER_STATUS_INVALID_VALUE` (the execution entry additionally writes `devInfo` as -1/-2, and the query entry does not write the status buffer) |
| `A` | Device, input/output | Column-major matrix, allocated with at least `lda * n` complex elements. The query entry `aclsolverCgetrf_bufferSize` does not read `A` (neither content nor address), and passing `nullptr` is allowed; the execution entry requires a valid Device pointer when both m and n are positive; A may be nullptr when m == 0 or n == 0 |
| `lda` | Host, input | `lda ≥ max(1, m)`, with column-tail padding supported |
| `Lwork` | Host, query output | The number of complex elements of the workspace; the number of allocated bytes is `Lwork * sizeof(aclFloatComplex)` |
| `Workspace` | Device, computation input | Allocated according to the query result; `nullptr` can be passed when the query result is 0 |
| `devIpiv` | Device, output | At least `min(m, n)` `int` values, 1-based row swap indices; `nullptr` indicates factorization without pivoting |
| `devInfo` | Device, output | One `int`; non-null and with valid capacity |

The nonempty ranges used by `A`, `Workspace`, `devIpiv` and `devInfo` must be pairwise disjoint. If the overlap check detects a conflict with `devInfo`, it returns `ACLSOLVER_STATUS_INVALID_VALUE` without writing to `devInfo`.

## Data and Status Conventions

- The data type is `aclFloatComplex`, containing consecutive `float real` and `float imag`.
- The matrix is stored in column-major order, and element `(row, col)` is located at `A[col * lda + row]`. `lda` is in the unit of elements.
- The matrix, workspace, pivots, and `info` are located on the current Device. The `Lwork` of the query API is a Host output.
- The function returns `aclsolverStatus_t`, with `ACLSOLVER_STATUS_SUCCESS` for success; `ACLSOLVER_STATUS_INVALID_VALUE` is returned for invalid parameters.
- A valid Device `info` writing `0` indicates success, a positive number indicates the 1-based index of the first zero diagonal element, and a negative number indicates the invalid parameter position (not counting `handle`). An invalid `info` buffer cannot receive the status.
- Numerical results and Device `info` should be read after the caller's stream is synchronized. A successful return does not mean the matrix is non-singular.
- For the migration steps from the legacy Host API, see [Complex Solver API Migration](complex_solver_migration.md).

## Return Values

Both entries return `aclsolverStatus_t`:

| Return Value | Trigger Condition |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The query returns Lwork or the factorization has been submitted; it does not mean the matrix is non-singular (read devInfo after stream synchronization) |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The handle is nullptr (uniformly determined by the Context of complex_solver_host.h) |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Non-Ascend950 SoC (checked by aclrtGetSocName, same as Context) |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | The platform AIV core count query fails (core count is 0), or the Device pointer attribute/range query fails (`aclrtPointerGetAttributes`/`aclrtGetDevice` of `DevicePointer` fails, complex_solver_host.h:88/:95; `aclrtMemGetAddressRange` of `DeviceSpan` fails, :116) |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters (InvalidShape/null query Lwork, and so on; the execution entry can write `devInfo = -i`, and the query entry does not write the status buffer) |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Main entry only: thread-level error after kernel dispatch (:130 LaunchStatus; `_bufferSize` only goes through Context and Reject, and does not dispatch the kernel) |

## Invocation Steps

1. Allocate the Device matrix, pivots, and `devInfo`, convert the Host input to column-major order, and copy it to the Device.
2. Invoke `aclsolverCgetrf_bufferSize` and allocate the corresponding Device workspace. The query entry does not read `A`, so the query can be performed before allocating `A` (pass `nullptr` for `A`, consistent with the query convention of `Cgetri`). The query entry does not consume the stream: even when the handle has not been bound to a stream through `aclsolverSetStream`, the workspace can still be queried, and the stream can be bound later for execution; the execution entry `aclsolverCgetrf` requires the handle to have bound a non-null stream, otherwise `ACLSOLVER_STATUS_INVALID_VALUE` is returned (issue #811).
3. Invoke `aclsolverCgetrf`, and read the LU factors, pivots, and `devInfo` after synchronizing the stream.
4. When `m == 0` or `n == 0`, the matrix is not computed, and `devInfo = 0` is written; the `lda` and `devInfo` constraints still need to be satisfied.

For the complete invocation and result verification, see the [formal test](../../tests/cgetrf/cgetrf_test.cpp) and the [shared test implementation](../../tests/utils/complex_solver_test.h).
