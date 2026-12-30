# Batched Cholesky Factorization (COMPLEX64)

## Product Support

| Product | Support |
| --- | --- |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| Other architectures | Not provided by this implementation |

## Function Description

Aarray is an array of matrix pointers on the device; each matrix is factorized independently, and infoArray is a per-matrix device status array. Non-contiguous matrix addresses are supported.

$$
A_i=L_iL_i^{H}\quad\text{or}\quad A_i=U_i^{H}U_i
$$

- Example \
    The input "batchSize" is: 2, the input "n" is: 4, and the input "uplo" is: ACLSOLVER_FILL_MODE_LOWER. The two raw matrices (complex real-part form) are
    $A_0$ (the complex real-part form of the same matrix as the [Sgetrf example](sgetrf.md)) and the diagonal matrix $A_1=\mathrm{diag}(2,4,8,16)$:
    ```
    A0 = [(4.0, 0.0), (3.0, 0.0), (2.0, 0.0), (1.0, 0.0)
          (3.0, 0.0), (4.0, 0.0), (3.0, 0.0), (2.0, 0.0)
          (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (3.0, 0.0)
          (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    ```
    ```
    A1 = [(2.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
          (0.0, 0.0), (4.0, 0.0), (0.0, 0.0), (0.0, 0.0)
          (0.0, 0.0), (0.0, 0.0), (8.0, 0.0), (0.0, 0.0)
          (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (16.0, 0.0)]
    ```

    After invoking the "aclsolverCpotrfBatched" operator, each slot outputs the lower triangular factor in place ($A_i=L_iL_i^{H}$, verifiable with numpy):
    ```
    L0 = [(2.0, 0.0),        (0.0, 0.0),         (0.0, 0.0),         (0.0, 0.0)
          (1.5, 0.0),        (1.32287566, 0.0),  (0.0, 0.0),         (0.0, 0.0)
          (1.0, 0.0),        (1.13389342, 0.0),  (1.30930734, 0.0),  (0.0, 0.0)
          (0.5, 0.0),        (0.94491118, 0.0),  (1.09108945, 0.0),  (1.29099445, 0.0)]
    ```
    ```
    L1 = [(1.41421356, 0.0), (0.0, 0.0),        (0.0, 0.0),         (0.0, 0.0)
          (0.0, 0.0),        (2.0, 0.0),        (0.0, 0.0),         (0.0, 0.0)
          (0.0, 0.0),        (0.0, 0.0),        (2.82842712, 0.0),  (0.0, 0.0)
          (0.0, 0.0),        (0.0, 0.0),        (0.0, 0.0),         (4.0, 0.0)]
    ```

    Both slots of the output "infoArray" are: 0.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverCpotrfBatched(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
    aclsolverFloatComplex* Aarray[], int lda, int* infoArray, int batchSize);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| handle | Input / host | Created by aclsolverCreate; uses the caller's stream bound to it. |
| uplo | Input / host | ACLSOLVER_FILL_MODE_LOWER or ACLSOLVER_FILL_MODE_UPPER. |
| n | Input / host | int, the matrix order, 0≤n≤4096. |
| Aarray | Input/output / device | Device pointer array, where each element is the address of a column-major aclsolverFloatComplex matrix; independent allocation is supported. |
| lda | Input / host | int, the distance between the start points of two adjacent columns of A, counted in complex elements, between max(1,n) and 16384 (inclusive); values outside this range return ACLSOLVER_STATUS_INVALID_VALUE; the padding area remains unchanged. |
| infoArray | Output / device | Batched factorization uses batchSize int values; parameter errors write only the first element, and an empty batch still requires the first element to be writable. The entry checks for at least `max(1, batchSize)` device integers (#670), and `ACLSOLVER_STATUS_INVALID_VALUE` is returned when insufficient. |
| batchSize | Input / host | int, 0≤batchSize≤1000000; over-limit or negative values return `ACLSOLVER_STATUS_INVALID_VALUE` and, when the infoArray device range validation passes, write the first element of `infoArray` = -6 (insufficient capacity or a Host pointer returns directly without writing infoArray, #670) (batchSize is the 6th non-handle parameter, consistent with the numbering enumeration of `uplo,n,Aarray,lda,infoArray,batchSize`). |

## Constraints and Status

The matrix uses column-major order. LOWER uses L, and UPPER uses U; the unselected triangle does not participate in mathematical computation. The computation result is promised only for the selected triangle, and the lda padding area remains unchanged.

Computation is executed asynchronously on the caller's stream. The caller should wait for the stream to complete before reading the output, and destroy the handle first, then destroy the stream.

Concurrent use of the same handle across Host threads is not supported; the caller must serialize query, SetStream, computation, and Destroy.
Destroy must not overlap with any access to the same handle by other threads. Different handles can be used independently.

The return value uses aclsolverStatus_t, and the full set is in the [common conventions](cholesky.md#common-api-conventions). Success is ACLSOLVER_STATUS_SUCCESS; a null handle returns ACLSOLVER_STATUS_NOT_INITIALIZED (complex-family convention, different from the real-family HANDLE_IS_NULLPTR); a non-Ascend 950 build returns ACLSOLVER_STATUS_ARCH_MISMATCH; invalid parameters return ACLSOLVER_STATUS_INVALID_VALUE; a pointer attribute/range query failure in the Device range validation of info returns ACLSOLVER_STATUS_INTERNAL_ERROR (#670); a thread-level launch error returns ACLSOLVER_STATUS_EXECUTION_FAILED; and internal workspace allocation failure returns ACLSOLVER_STATUS_ALLOC_FAILED. Failure paths provide host ERROR logs. When allocation, initialization, or execution fails, info is undefined, and info=0 cannot be used to conclude success.

Check the host return status first; when SUCCESS is returned and the stream completes successfully, info=0 indicates success; for invalid parameters, when the handle, stream, and info are valid, a negative value is the 1-based position of the error parameter, not counting handle. During factorization, a positive value is the index of the earliest failing leading principal minor; during inversion, a positive value is the 1-based index of the first invalid diagonal element (non-positive real part, non-zero imaginary part, or non-finite real/imaginary part); solving reports only parameter errors.

The pointer array and non-null matrices must be accessible device memory. Empty scales still require valid enums, sizes, leading dimensions, and writable info; the matrix pointer array Aarray may be null when n is zero or batchSize is zero. The internal workspace is reused by handle and stream; when expanding, first synchronize the stream and release the old blocks, then reallocate with no less than 2 times the old capacity (only when synchronization fails are the old blocks left for handle destruction to reclaim).

The upper limits of `n` and `batchSize` are independent, and the combination of large orders and the maximum batch is not guaranteed to be executable.
The total amount of inputs, workspaces, and other live allocations must fit the actual HBM; for the capacity formula and the 128 GiB device example, see
[Capacity Constraints of Batched Factorization](cholesky.md#capacity-constraints-of-batched-factorization). Allocation failure returns ALLOC_FAILED, and info=0 cannot be used to conclude success.

## Invocation Description

Native entry: [tests/cpotrf_batched/cpotrf_batched_test.cpp](../../tests/cpotrf_batched/cpotrf_batched_test.cpp). The invocation flow of the public C API is implemented by `InvokeFixture()` and `RunCase()` in the [shared runner](../../tests/utils/cholesky/fixture_runner.cpp), which directly submits the batched invocation, waits for the stream to complete, and reads the output; this API has no public workspace query API.

```bash
bash build.sh --soc=ascend950 --ops=cpotrf_batched --run
```

For the standard entry, CPU reference, padding, and deterministic verification, see the [Test Guide](../../tests/utils/cholesky/README_en.md). For the layout, lifecycle, and info constraints shared by all APIs, see the [Shared Description](cholesky.md).
