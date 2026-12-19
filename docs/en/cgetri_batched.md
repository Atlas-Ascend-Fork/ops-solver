# CgetriBatched

## Product Support

This implementation supports the Ascend950 series and has been verified on Ascend950PR. Other architectures return `ACLSOLVER_STATUS_ARCH_MISMATCH`.

## Function Description

Inverts a batch of complex square matrices that have completed LU factorization, reads the corresponding pivots, and writes separate output matrices.
This API supports both small and large matrices. The input is the LU factors, not raw matrices.

## Function Prototype

```cpp
aclsolverStatus_t aclsolverCgetriBatched(
    aclsolverHandle_t handle,
    int n,
    const aclFloatComplex* const Aarray[],
    int lda,
    const int* PivotArray,
    aclFloatComplex* const Carray[],
    int ldc,
    int* infoArray,
    int batchSize);
```

## Parameter Description

| Parameter | Location and Direction | Description |
| --- | --- | --- |
| `handle` | Host, input | The created solver handle, using the stream it has set |
| `n` | Host, input | `0 ≤ n ≤ 4096`; `ACLSOLVER_STATUS_INVALID_VALUE` is returned when over the limit |
| `Aarray` | Device, input | When `n > 0` and `batchSize > 0`, a Device pointer array of length `batchSize`, where each item points to a column-major LU matrix; it can be `nullptr` when `n == 0` |
| `lda` | Host, input | `lda ≥ max(1, n)`; each input matrix has at least `lda * n` complex elements |
| `PivotArray` | Device, input | Consecutive `n * batchSize` `int` values, where group `b` starts from `PivotArray[b * n]`; `nullptr` indicates that all matrices are LU without pivoting |
| `Carray` | Device, output address | When `n > 0` and `batchSize > 0`, a Device pointer array of length `batchSize`, where each item points to a separate output matrix; it can be `nullptr` when `n == 0` |
| `ldc` | Host, input | `ldc ≥ max(1, n)`; each output matrix has at least `ldc * n` complex elements |
| `infoArray` | Device, output | An `int` array of length `batchSize`, writing the status for each matrix separately |
| `batchSize` | Host, input | `0 ≤ batchSize ≤ 1000000`; over-limit or negative values return `ACLSOLVER_STATUS_INVALID_VALUE` and write `infoArray[0]` = -8 (batchSize is the 8th non-handle parameter, and ErrorInfoCount writes only the first slot for negative/over-limit values) |

## Data and Status Conventions

- The complex type is `aclFloatComplex`, matrices are stored in column-major order, and leading dimension padding is supported.
- Both the outer pointer array and each matrix within the array are located on the current Device; a Host pointer array needs to be copied to the Device first.
- Overlap between the input and output matrices is prohibited; the output matrices do not overlap with each other. The API has no explicit workspace parameter.
- `infoArray` must not overlap any input or output matrix. A non-null `PivotArray` must also be disjoint from those matrices and `infoArray`. If the overlap check identifies `infoArray` as the invalid argument, the function returns `ACLSOLVER_STATUS_INVALID_VALUE` without writing to it.
- The function returns `aclsolverStatus_t`. `infoArray[b]` is `0`, the positive index of the first zero diagonal element, or the negative index of the invalid parameter position (not counting `handle`).
- The pivot of column `k` satisfies `k + 1 ≤ PivotArray[b * n + k] ≤ n`. An invalid pivot corresponds to `infoArray[b] = -4`, and the function returns `ACLSOLVER_STATUS_INVALID_VALUE`; other matrices retain their own status.
- The current implementation synchronizes the stream and reads back pointer metadata to validate addresses and overlaps; when the pivots are non-null, it also synchronizes and reads back `info`.
- Numerical results and Device `infoArray` are read after the caller's stream is synchronized. A successful return does not mean all matrices are non-singular.
- When `batchSize == 0`, the invocation succeeds directly after scalar parameter validation. When `n == 0` and the batch is non-null, `Aarray`, `PivotArray`, and `Carray` can be `nullptr`, and only a valid Device `infoArray` (at least `batchSize` `int` values) is required and all slots are cleared; `lda` and `ldc` must still be at least 1.

## Return Values

The API returns `aclsolverStatus_t`:

| Return Value | Trigger Condition |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The inversion has been submitted; read infoArray for the per-matrix status within the batch |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The handle is nullptr (uniformly determined by Context) |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Non-Ascend950 SoC |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | The platform AIV core count query fails, or the pointer attribute/range **query** of `DevicePointer`/`DeviceSpan` fails (complex_solver_host.h:88/:116; the same type of failure when the batched entry performs metadata queries slot by slot on the pointer array also falls into this category) |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters, divided into two levels by InvalidShape position code and write scope: when batchSize is valid (for example, n over limit=-1, lda=-3, ldc=-6), the count of Reject is batchSize, and `ComplexSolverFillInfo` writes the negative code into **all batchSize slots**; when batchSize itself is invalid (over-limit/negative=-8), ErrorInfoCount returns 1, and only infoArray[0] is written |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Thread-level error after kernel dispatch; or D2H copy/stream synchronization of the pointer array metadata in the validation phase fails (#672, complex_solver_host.h:293-306; previously misclassified as INTERNAL_ERROR); or failure of the post-launch info D2H copy/stream synchronization when pivots are non-null (CompleteGetri) |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | Internal Host metadata allocation fails (aclrtMallocHost of `ReadPointerArrays`/:287, info readback allocation of `CompleteGetri`/:146/:150, `std::bad_alloc`/:410-414) |

## Invocation Steps

1. Perform LU factorization on each raw matrix and save the corresponding pivots.
2. Organize the Device address lists of the inputs and outputs on the Host, and copy the two lists to the Device pointer array.
3. Store the pivots of each matrix into the consecutive Device `PivotArray` in batch order.
4. Invoke this API, and read the output matrices and per-matrix status after synchronizing the stream.

For the complete invocation and result verification, see the [formal test](../../tests/cgetri_batched/cgetri_batched_test.cpp). For legacy API migration, see the [migration notes](complex_solver_migration.md).
