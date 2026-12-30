# Batched Cholesky Solving (COMPLEX64)

## Product Support

| Product | Support |
| --- | --- |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| Other architectures | Not provided by this implementation |

## Function Description

Aarray and Barray are arrays of matrix pointers on the device. The factors remain unchanged, and each B is updated to X in place. Non-empty problems support only one right-hand side; info is a Device `int*`: the entry validates the device capacity as `max(1, batchSize)` int values (#670), and the current implementation writes only the first slot `info[0]`.

$$
A_iX_i=B_i,\quad A_i=L_iL_i^{H}\ \text{or}\ U_i^{H}U_i
$$

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverCpotrsBatched(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
    const aclsolverFloatComplex* const Aarray[], int lda, aclsolverFloatComplex* Barray[], int ldb,
    int* info, int batchSize);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| handle | Input / host | Created by aclsolverCreate; uses the caller's stream bound to it. |
| uplo | Input / host | ACLSOLVER_FILL_MODE_LOWER or ACLSOLVER_FILL_MODE_UPPER. |
| n | Input / host | int, the matrix order, 0≤n≤4096. |
| nrhs | Input / host | int, which must be 1 when n>0 and batchSize>0 (violations return `ACLSOLVER_STATUS_INVALID_VALUE` and, when the info device range validation passes, write `info = -3` (insufficient capacity or a Host pointer returns directly without writing info, #670), and the numbering does not count handle); empty problems accept 0≤nrhs≤128. |
| Aarray | Input / device | Read-only device pointer array, where each element is the address of a read-only column-major aclsolverFloatComplex matrix; independent allocation is supported. |
| lda | Input / host | int, the distance between the start points of two adjacent columns of A, counted in complex elements, between max(1,n) and 16384 (inclusive); values outside this range return ACLSOLVER_STATUS_INVALID_VALUE; the padding area remains unchanged. |
| Barray | Input/output / device | Device pointer array, where each element points to an n×1 column-major COMPLEX64 matrix; the matrix is updated in place with the solution, and the pointer table is not modified. |
| ldb | Input / host | int, the column stride of B, counted in complex elements, between max(1,n) and 16384 (inclusive); values outside this range return ACLSOLVER_STATUS_INVALID_VALUE; the padding area remains unchanged. |
| info | Output / device | Device `int*`, whose capacity must hold `max(1, batchSize)` int values (the entry validates the device range since #670, and `ACLSOLVER_STATUS_INVALID_VALUE` is returned when the capacity is insufficient; info is the 8th non-handle parameter); the current implementation writes only the first slot `info[0]`, asynchronously written, read after the invocation stream completes. |
| batchSize | Input / host | int, 0≤batchSize≤1000000; over-limit or negative values return `ACLSOLVER_STATUS_INVALID_VALUE` and, when the info device range validation passes, write `info` = -9 (insufficient capacity or a Host pointer returns directly without writing info, #670) (the numbering does not count handle). |

## Constraints and Status

The matrix uses column-major order. LOWER uses L, and UPPER uses U; the unselected triangle does not participate in mathematical computation. The computation result is promised only for the selected triangle; the solving result X is a complete n×nrhs matrix (n×1 per matrix for the batched API), and is not trimmed by the selected triangle. The lda/ldb padding area remains unchanged.

Computation is executed asynchronously on the caller's stream; this API has no public workspace query API, and the internal workspace is managed by the handle. The caller should wait for the stream to complete before reading the output, and destroy the handle first, then destroy the stream.

The return value uses aclsolverStatus_t, and the full set is in the [common conventions](cholesky.md#common-api-conventions). Success is ACLSOLVER_STATUS_SUCCESS; a null handle returns ACLSOLVER_STATUS_NOT_INITIALIZED (complex-family convention, different from the real-family HANDLE_IS_NULLPTR); a non-Ascend 950 build returns ACLSOLVER_STATUS_ARCH_MISMATCH; invalid parameters return ACLSOLVER_STATUS_INVALID_VALUE; a pointer attribute/range query failure in the Device range validation of info returns ACLSOLVER_STATUS_INTERNAL_ERROR (#670); a thread-level launch error returns ACLSOLVER_STATUS_EXECUTION_FAILED; and internal workspace allocation failure returns ACLSOLVER_STATUS_ALLOC_FAILED. Failure paths provide host ERROR logs. When allocation, initialization, or execution fails, info is undefined, and info=0 cannot be used to conclude success.

Check the host return status first; when SUCCESS is returned and the stream completes successfully, info=0 indicates success; for invalid parameters, when the handle, stream, and info are valid, a negative value is the 1-based position of the error parameter, not counting handle. During factorization, a positive value is the index of the earliest failing leading principal minor; during inversion, a positive value is the 1-based index of the first invalid diagonal element (non-positive real part, non-zero imaginary part, or non-finite real/imaginary part); solving reports only parameter errors.

A must be a valid Cholesky factor. Positive definiteness is verified by the preceding factorization, and the solving API does not perform the factorization again.

The pointer array and non-null matrices must be accessible device memory. Empty scales still require valid enums, sizes, leading dimensions, and writable info; Aarray and Barray may both be null when n or batchSize is zero. The internal workspace is reused by handle and stream; when expanding, first synchronize the stream and release the old blocks, then reallocate with no less than 2 times the old capacity (only when synchronization fails are the old blocks left for handle destruction to reclaim).

## Invocation Description

Native entry: [tests/cpotrs_batched/cpotrs_batched_test.cpp](../../tests/cpotrs_batched/cpotrs_batched_test.cpp). The invocation flow of the public C API is implemented by `InvokeFixture()` and `RunCase()` in the [shared runner](../../tests/utils/cholesky/fixture_runner.cpp), which directly submits the batched solving invocation, waits for the stream to complete, and reads the output; this API has no public workspace query API.

```bash
bash build.sh --soc=ascend950 --ops=cpotrs_batched --run
```

For the standard entry, CPU reference, padding, and deterministic verification, see the [Test Guide](../../tests/utils/cholesky/README_en.md). For the layout, lifecycle, and info constraints shared by all APIs, see the [Shared Description](cholesky.md).
