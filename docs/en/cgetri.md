# Cgetri

## Product Support

This implementation supports the Ascend950 series and has been verified on Ascend950PR. Other architectures return `ACLSOLVER_STATUS_ARCH_MISMATCH`.

## Upstream and Downstream APIs

The input factors come from the [Cgetrf LU factorization](cgetrf.md) (also a 950 API, and the Device column-major packed LU can be directly reused); for solving based on the factors, see [Cgetrs](cgetrs.md) (A2/A3 only, with the Host row-major order contract — mutually exclusive with this platform, and cannot be directly chained with this API).

## Function Description

Takes the `n × n` complex matrix that has completed LU factorization and its pivots as the input, and outputs the inverse of the original matrix in place.
This API consumes the result of `aclsolverCgetrf`; when the input is a raw matrix, `aclsolverCgetrf` should be invoked first.

## Function Prototype

```cpp
aclsolverStatus_t aclsolverCgetri_bufferSize(
    aclsolverHandle_t handle,
    int n,
    aclFloatComplex* A,
    int lda,
    int* Lwork);

aclsolverStatus_t aclsolverCgetri(
    aclsolverHandle_t handle,
    int n,
    aclFloatComplex* A,
    int lda,
    int* devIpiv,
    aclFloatComplex* Workspace,
    int Lwork,
    int* devInfo);
```

## Parameter Description

| Parameter | Location and Direction | Description |
| --- | --- | --- |
| `handle` | Host, input | The created solver handle, using the stream it has set |
| `n` | Host, input | `0 ≤ n ≤ 4096`; when over the limit, both entries return `ACLSOLVER_STATUS_INVALID_VALUE` (the execution entry additionally writes `devInfo` as -1, and the query entry does not write the status buffer) |
| `A` | Device, input/output | The input is the column-major packed LU, and the output is the inverse matrix; at least `lda * n` complex elements |
| `lda` | Host, input | `lda ≥ max(1, n)`, with column-tail padding supported |
| `devIpiv` | Device, input | `n` 1-based row swap indices; `nullptr` is used only for LU without pivoting |
| `Lwork` | Host, query output/computation input | The number of complex elements. The query result is `n * n`; at least this value at computation time |
| `Workspace` | Device, computation input | At least `Lwork` complex elements, and must not overlap with `A` |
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
| `ACLSOLVER_STATUS_SUCCESS` | The query returns Lwork or the inversion has been submitted; it does not mean the matrix is non-singular (read devInfo after stream synchronization) |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The handle is nullptr (uniformly determined by ComplexSolver::Context) |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Non-Ascend950 SoC |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | The platform AIV core count query fails, or the pointer attribute/range **query** of `DevicePointer`/`DeviceSpan` fails (complex_solver_host.h:88/:116) |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters (InvalidShape, invalid pivot writing devInfo=-4, and so on); the query entry does not write the status buffer |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Main entry only: thread-level error after kernel dispatch, or failure of the info D2H copy/stream synchronization when pivots are non-null (CompleteGetri; `_bufferSize` only goes through Context and Reject, and does not dispatch the kernel) |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | Main entry only: allocation of the info metadata Host readback in CompleteGetri fails (aclrtMallocHost, complex_solver_host.h:141-175) |

## Invocation and Boundaries

- Complete the LU factorization first, then query and allocate the inversion workspace, and then invoke this API.
- The query entry `aclsolverCgetri_bufferSize` does not read `A` (neither content nor address), and passing `nullptr` is allowed. The two-stage invocation can query the workspace size before allocating `A` (consistent with the bufferSize convention of APIs such as sgeqrf). The query entry does not consume the stream: even when the handle has not been bound to a stream through `aclsolverSetStream`, the workspace can still be queried, and the stream can be bound later for execution; the execution entry `aclsolverCgetri` requires the handle to have bound a non-null stream, otherwise `ACLSOLVER_STATUS_INVALID_VALUE` is returned (issue #811).
- A valid pivot in column `k` satisfies `k + 1 ≤ devIpiv[k] ≤ n` (`k` starts from 0). An invalid pivot writes `devInfo = -4`, and the function returns `ACLSOLVER_STATUS_INVALID_VALUE`.
- When the pivots are non-null, the current implementation synchronizes the caller's stream and reads back `info`, so as to report invalid pivots through the return value.
- When `n == 0`, the matrix is not computed, and `devInfo = 0` is written; the `lda`, non-negative `Lwork`, and `devInfo` constraints still need to be satisfied.

For the complete invocation and result verification, see the [formal test](../../tests/cgetri/cgetri_test.cpp); for a chained invocation example, see the [migration notes](complex_solver_migration.md#single-matrix-invocation-example).
