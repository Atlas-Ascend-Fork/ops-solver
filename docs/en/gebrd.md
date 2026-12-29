# Bidiagonal reduction

## Function

Let r = min(m,n), with nonnegative dimensions and lda ≥ max(1,m). The factorization A = Q B Pᴴ has upper bidiagonal B for m ≥ n and lower bidiagonal B otherwise. Real D and E store the diagonal and adjacent diagonal, with lengths r and max(0,r−1). A holds packed reflectors on return. tauq and taup each hold r coefficients for [orgbr/ungbr](orgbr.md).

In-place computation requires zero workspace and permits null work. devInfo is a device integer set to zero on success. Empty matrices skip data access.

## API

```cpp
aclsolverStatus_t aclsolverDnSgebrd_bufferSize(aclsolverHandle_t handle, int m, int n, int* lwork);

aclsolverStatus_t aclsolverDnSgebrd(aclsolverHandle_t handle, int m, int n, float* A, int lda, float* D, float* E,
                                    float* tauq, float* taup, float* work, int lwork, int* devInfo);

aclsolverStatus_t aclsolverDnCgebrd_bufferSize(aclsolverHandle_t handle, int m, int n, int* lwork);

aclsolverStatus_t aclsolverDnCgebrd(aclsolverHandle_t handle, int m, int n, aclsolverFloatComplex* A, int lda,
                                    float* D, float* E, aclsolverFloatComplex* tauq, aclsolverFloatComplex* taup,
                                    aclsolverFloatComplex* work, int lwork, int* devInfo);
```

## Parameters and output shapes

Supported on Ascend 950. Use column-major matrices. T denotes float for real APIs and aclsolverFloatComplex for complex APIs. Use disjoint, sufficiently large, aligned buffers on the current device.

| Parameter | Direction | Location and type | Usage |
| --- | --- | --- | --- |
| handle | In | Host aclsolverHandle_t | Created handle with a bound stream. |
| m, n | In | Host int | Row and column counts. |
| lda | In | Host int | Column stride in elements, at least max(1,m). |
| A | In/out | Device T | m×n input overwritten with packed reflectors. |
| D, E | Out | Device float | Lengths r and max(0,r−1). E may be null for r≤1. |
| tauq, taup | Out | Device T | Each has r elements for left and right reflectors respectively. |
| work | In/out | Device T | lwork elements. May be null when the query returns zero. |
| lwork | In/out | Host int | Output pointer for query, element count for execution. |
| devInfo | Out | Device int | One status, set to zero even for empty matrices. |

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

The caller supplies a handle with a bound stream and device arrays. Reduce a 4×2 matrix with 2, 1, 2 and 2 elements in d, e, q and p.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t reduce(aclsolverHandle_t h, float* a, float* d, float* e,
                         float* q, float* p, int* info)
{
    int size = 0;
    auto status = aclsolverDnSgebrd_bufferSize(h, 4, 2, &size);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    return aclsolverDnSgebrd(h, 4, 2, a, 4, d, e, q, p, nullptr, size, info);
}
```
