# Strided batched approximate SVD

## Function

Require m ≥ n ≥ rank ≥ 1 and batchSize ≥ 0. A is read-only. Require lda ≥ m, strideA ≥ lda×n and strideS ≥ rank. Strides count array elements. S contains the leading rank real singular values in descending order. ACLSOLVER_EIG_MODE_VECTOR returns the first rank columns of U and V. Require ldu ≥ m, ldv ≥ n, strideU ≥ ldu×rank and strideV ≥ ldv×rank. ACLSOLVER_EIG_MODE_NOVECTOR permits null U and V.

Use the element count returned by the workspace query. When a matrix exceeds the 128 KiB local workspace, each active block uses a private global workspace slot, reused across its assigned matrices. The previous single-slot capacity runs the global path with one block. Larger buffers allow up to 32 concurrent blocks. Empty batches require zero. One-sided Jacobi runs up to 100 sweeps with normalized correlation threshold 1e-6. Each devInfo entry is zero on convergence and n+1 otherwise. Truncation follows the sweeps, so reducing rank does not reduce the column count during iteration.

Optional Host double array h_RnrmF has batchSize entries. Requesting it synchronizes the stream and downloads single-precision residuals. They measure ‖A−UΣVᴴ‖F for rank=n and |‖UΣVᴴ‖F−‖Σ‖F| otherwise.

## API

```cpp
aclsolverStatus_t aclsolverDnSgesvdaStridedBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                              int rank, int m, int n, const float* A, int lda,
                                                              long long strideA, const float* S, long long strideS,
                                                              const float* U, int ldu, long long strideU,
                                                              const float* V, int ldv, long long strideV,
                                                              int* lwork, int batchSize);

aclsolverStatus_t aclsolverDnSgesvdaStridedBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank,
                                                   int m, int n, const float* A, int lda, long long strideA,
                                                   float* S, long long strideS, float* U, int ldu,
                                                   long long strideU, float* V, int ldv, long long strideV,
                                                   float* work, int lwork, int* devInfo, double* h_RnrmF,
                                                   int batchSize);

aclsolverStatus_t aclsolverDnCgesvdaStridedBatched_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank, int m, int n, const aclsolverFloatComplex* A,
    int lda, long long strideA, const float* S, long long strideS, const aclsolverFloatComplex* U, int ldu,
    long long strideU, const aclsolverFloatComplex* V, int ldv, long long strideV, int* lwork, int batchSize);

aclsolverStatus_t aclsolverDnCgesvdaStridedBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank,
                                                   int m, int n, const aclsolverFloatComplex* A, int lda,
                                                   long long strideA, float* S, long long strideS,
                                                   aclsolverFloatComplex* U, int ldu, long long strideU,
                                                   aclsolverFloatComplex* V, int ldv, long long strideV,
                                                   aclsolverFloatComplex* work, int lwork, int* devInfo,
                                                   double* h_RnrmF, int batchSize);
```

## Parameters and output shapes

Supported on Ascend 950. Use column-major matrices. T denotes float for real APIs and aclsolverFloatComplex for complex APIs. Use disjoint, sufficiently large, aligned buffers on the current device.

| Parameter | Direction | Location and type | Usage |
| --- | --- | --- | --- |
| handle | In | Host aclsolverHandle_t | Created handle with a bound stream. |
| m, n | In | Host int | Row and column counts. |
| lda | In | Host int | Column stride in elements, at least max(1,m). |
| jobz | In | Host aclsolverEigMode_t | Values only or values and both vector matrices. |
| rank, batchSize | In | Host int | Number of retained singular values and number of matrices. |
| A | In | Device T | One read-only m×n matrix per batch entry. |
| S | Out | Device float | rank values per matrix. |
| U, V | Out | Device T | m×rank and n×rank per matrix, respectively. |
| ldu, ldv | In | Host int | At least m and n respectively when returning vectors. |
| strideA, strideS, strideU, strideV | In | Host long long | Batch offsets in elements of the corresponding array. |
| h_RnrmF | Out | Host double | Optional array of batchSize entries. |
| work | In/out | Device T | lwork elements. May be null when the query returns zero. |
| lwork | In/out | Host int | Output pointer for query, element count for execution. |
| devInfo | Out | Device int | One status per matrix. No write for an empty batch. |

## Workspace and call sequence

Call the matching `_bufferSize` function first. It does not access device arrays. Allocate the reported number of elements and call the computation API. Synchronize the handle stream before reading results, reusing or releasing buffers, then check devInfo.

## Return values

- `ACLSOLVER_STATUS_SUCCESS` Query succeeded or computation submitted.
- `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` Null handle.
- `ACLSOLVER_STATUS_ARCH_MISMATCH` Unsupported architecture.
- `ACLSOLVER_STATUS_INVALID_VALUE` Invalid argument, workspace or buffer.
- `ACLSOLVER_STATUS_EXECUTION_FAILED` Launch, synchronization or copy failed.
- `ACLSOLVER_STATUS_ALLOC_FAILED` Temporary allocation failed.
- `ACLSOLVER_STATUS_INTERNAL_ERROR` Unexpected internal error.

## C++ example

The caller supplies a handle with a bound stream and device arrays. Pass two contiguous 4×2 matrices. Allocate two elements each for s and info.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t leadingValues(aclsolverHandle_t h, const float* a, float* s, int* info)
{
    auto mode = ACLSOLVER_EIG_MODE_NOVECTOR;
    int size = 0;
    auto status = aclsolverDnSgesvdaStridedBatched_bufferSize(
        h, mode, 1, 4, 2, a, 4, 8, s, 1, nullptr, 1, 0, nullptr, 1, 0, &size, 2);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    aclrtStream stream = nullptr;
    status = aclsolverGetStream(h, &stream);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    void* work = nullptr;
    if (aclrtMalloc(&work, size * sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_ALLOC_FAILED;
    status = aclsolverDnSgesvdaStridedBatched(
        h, mode, 1, 4, 2, a, 4, 8, s, 1, nullptr, 1, 0, nullptr, 1, 0,
        static_cast<float*>(work), size, info, nullptr, 2);
    auto sync = aclrtSynchronizeStream(stream);
    auto release = aclrtFree(work);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    if (sync != ACL_SUCCESS || release != ACL_SUCCESS) return ACLSOLVER_STATUS_EXECUTION_FAILED;
    return ACLSOLVER_STATUS_SUCCESS;
}
```
