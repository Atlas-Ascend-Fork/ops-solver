# CmatinvBatched

## Product Support

This implementation supports the Ascend950 series and has been verified on Ascend950PR. Other architectures return `ACLSOLVER_STATUS_ARCH_MISMATCH`.

## Function Description

Directly inverts a batch of raw complex small square matrices, internally performs LU factorization with pivoting, and writes separate output matrices.
Supports `0 ≤ n ≤ 32`; `n > 32` returns a parameter error and does not delegate to `CgetriBatched`.

## Function Prototype

```cpp
aclsolverStatus_t aclsolverCmatinvBatched(
    aclsolverHandle_t handle,
    int n,
    const aclFloatComplex* const A[],
    int lda,
    aclFloatComplex* const Ainv[],
    int lda_inv,
    int* info,
    int batchSize);
```

## Parameter Description

| Parameter | Location and Direction | Description |
| --- | --- | --- |
| `handle` | Host, input | The created solver handle, using the stream it has set |
| `n` | Host, input | `0 ≤ n ≤ 32` |
| `A` | Device, input | A Device pointer array of length `batchSize`, where each item points to a raw column-major matrix |
| `lda` | Host, input | `lda ≥ max(1, n)`; each input matrix has at least `lda * n` complex elements |
| `Ainv` | Device, output address | A Device pointer array of length `batchSize`, where each item points to a separate output matrix |
| `lda_inv` | Host, input | `lda_inv ≥ max(1, n)`; each output matrix has at least `lda_inv * n` complex elements |
| `info` | Device, output | An `int` array of length `batchSize`, writing the status for each matrix separately |
| `batchSize` | Host, input | `0 ≤ batchSize ≤ 10000000`; over-limit or negative values return `ACLSOLVER_STATUS_INVALID_VALUE` and write `info[0]` = -7 (batchSize is the 7th non-handle parameter, and ErrorInfoCount writes only the first slot for negative/over-limit values) |

## Data and Status Conventions

- The complex type is `aclFloatComplex`; matrices are stored in column-major order, and leading dimension padding is supported.
- Both the outer pointer array and each matrix within the array are located on the current Device. Contiguous storage also requires building a Device pointer array.
- Overlap between the input and output matrices is prohibited; the output matrices do not overlap with each other. The API has no explicit workspace or pivot parameters.
- `info` must not overlap any input or output matrix. If the overlap check identifies `info` as the invalid argument, the function returns `ACLSOLVER_STATUS_INVALID_VALUE` without writing to it.
- The function returns `aclsolverStatus_t`. `info[b]` is `0`, the positive index of the first zero diagonal element, or the negative index of the invalid parameter position (not counting `handle`).
- The current implementation synchronizes the stream and reads back pointer metadata to validate addresses and overlaps, and the computation kernel uses the stream of the handle.
- Read the inverse matrices and Device `info` after synchronizing the stream. A successful return does not mean all matrices are non-singular.
- When `batchSize == 0`, the invocation succeeds directly after scalar parameter validation; when `n == 0` and the batch is non-null, `info` is cleared.

## Return Values

The API returns `aclsolverStatus_t`:

| Return Value | Trigger Condition |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The inversion has been submitted; read info for the per-matrix status within the batch |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The handle is nullptr (uniformly determined by Context) |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Non-Ascend950 SoC |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | The platform AIV core count query fails, or the pointer attribute/range **query** of `DevicePointer`/`DeviceSpan` fails (complex_solver_host.h:88/:116; the same type of failure when the batched entry performs metadata queries slot by slot on the pointer array also falls into this category) |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters, divided into two levels by InvalidShape position code and write scope: when batchSize is valid (for example, n over limit=-1, lda=-3, ldc=-5), the count of Reject is batchSize, and `ComplexSolverFillInfo` writes the negative code into **all batchSize slots**; when batchSize itself is invalid (over-limit/negative=-7), ErrorInfoCount returns 1, and only info[0] is written |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Thread-level error after kernel dispatch; or D2H copy/stream synchronization of the pointer array metadata in the validation phase fails (#672, complex_solver_host.h:293-306; previously misclassified as INTERNAL_ERROR) |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | Internal Host metadata allocation fails (aclrtMallocHost of `ReadPointerArrays`/:287, `std::bad_alloc`/:410-414) |

## Invocation Steps

1. Prepare the raw matrices in column-major order and copy them to the Device, and allocate separate Device outputs.
2. Organize the Device address lists of the inputs and outputs on the Host, and copy the two lists to the Device pointer array.
3. Allocate `batchSize` Device `int` values as `info`, and invoke this API.
4. Synchronize the stream, and read the results and status matrix by matrix.

For the complete invocation and result verification, see the [formal test](../../tests/cmatinv_batched/cmatinv_batched_test.cpp). For legacy API migration, see the [migration notes](complex_solver_migration.md).
