# Generate bidiagonal factors

## Function

Use the packed output of [gebrd](gebrd.md). Dimensions m, n and k are nonnegative and lda ≥ max(1,m). A is overwritten. Make separate copies when generating both factors.

- ACLSOLVER_SIDE_LEFT uses tauq and original column count k. Require m ≥ n ≥ min(m,k). Output the first n columns of Q.
- ACLSOLVER_SIDE_RIGHT uses taup and original row count k. Require n ≥ m ≥ min(n,k). Output the first m rows of Pᴴ, or Pᵀ for real data.

In-place computation requires zero workspace and permits null work. devInfo is a device integer set to zero on success. Empty matrices skip data access.

## API

```cpp
aclsolverStatus_t aclsolverDnSorgbr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n,
                                               int k, const float* A, int lda, const float* tau, int* lwork);

aclsolverStatus_t aclsolverDnSorgbr(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n, int k,
                                    float* A, int lda, const float* tau, float* work, int lwork, int* devInfo);

aclsolverStatus_t aclsolverDnCungbr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n,
                                               int k, const aclsolverFloatComplex* A, int lda,
                                               const aclsolverFloatComplex* tau, int* lwork);

aclsolverStatus_t aclsolverDnCungbr(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n, int k,
                                    aclsolverFloatComplex* A, int lda, const aclsolverFloatComplex* tau,
                                    aclsolverFloatComplex* work, int lwork, int* devInfo);
```

## Parameters and output shapes

Supported on Ascend 950. Use column-major matrices. T denotes float for real APIs and aclsolverFloatComplex for complex APIs. Use disjoint, sufficiently large, aligned buffers on the current device.

| Parameter | Direction | Location and type | Usage |
| --- | --- | --- | --- |
| handle | In | Host aclsolverHandle_t | Created handle with a bound stream. |
| m, n | In | Host int | Row and column counts. |
| lda | In | Host int | Column stride in elements, at least max(1,m). |
| side | In | Host aclsolverSideMode_t | LEFT generates Q and RIGHT generates Pᴴ. |
| k | In | Host int | Original column count for Q or original row count for Pᴴ. |
| A | In/out | Device T | Preserve the packed reflectors in storage sized for the m×n output. |
| tau | In | Device T | At least min(m,n,k) elements. May be null for k=0. |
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

The caller supplies a handle with a bound stream and device arrays. Generate the first two columns of Q from A and tauq after a 4×2 reduction.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t formQ(aclsolverHandle_t h, float* a, const float* q, int* info)
{
    int size = 0;
    auto side = ACLSOLVER_SIDE_LEFT;
    auto status = aclsolverDnSorgbr_bufferSize(h, side, 4, 2, 2, a, 4, q, &size);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    return aclsolverDnSorgbr(h, side, 4, 2, 2, a, 4, q, nullptr, size, info);
}
```
