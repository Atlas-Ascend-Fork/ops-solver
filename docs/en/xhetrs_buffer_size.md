# DnXhetrs_bufferSize

## Product Support

| **Product**                                             | **Supported** |
| :------------------------------------------------------ | :-----------: |
| Atlas 200I/500 A2 inference products                     |       ×       |
| Atlas inference products                                |       ×       |
| Atlas training products                                 |       ×       |
| Atlas A3 training products/Atlas A3 inference products   |       ×       |
| Atlas A2 training products/Atlas A2 inference products   |       ×       |
| Ascend 950PR/Ascend 950DT                               |       √       |

## Upstream and Downstream APIs

Before calling [aclsolverDnXhetrs](xhetrs.md), query workspace sizes with the same dimensions, types and pivoting mode.

## Function Description

Returns the Device and Host workspace sizes in bytes for solving Hermitian indefinite linear systems. The synchronous Host query requires no bound stream. It does not access matrix elements or pivot indices.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnXhetrs_bufferSize(
    aclsolverHandle_t handle,
    aclsolverParams_t params,
    aclsolverFillMode_t uplo,
    int64_t n,
    int64_t nrhs,
    aclsolverDataType_t dataTypeA,
    const void* A,
    int64_t lda,
    const int64_t* ipiv,
    aclsolverDataType_t dataTypeB,
    void* B,
    int64_t ldb,
    size_t* workspaceInBytesOnDevice,
    size_t* workspaceInBytesOnHost);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Direction | Description |
| --- | --- | --- |
| `handle` | Input | Solver handle created by `aclsolverCreate`. |
| `params` | Input | Pass `nullptr` for the default settings or a live object created by [aclsolverDnCreateParams](create_params.md). |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` selects the lower triangle. `ACLSOLVER_FILL_MODE_UPPER` selects the upper triangle. |
| `n` | Input | Order of the coefficient matrix, `n >= 0`. |
| `nrhs` | Input | Number of right-hand sides, `nrhs >= 0`. |
| `dataTypeA` | Input | Element type of `A`. |
| `A` | Input | Device matrix pointer. The query accepts `nullptr`. |
| `lda` | Input | Stride between consecutive columns in elements. Requires `lda >= max(1, n)`. |
| `ipiv` | Input | Device pivot array pointer. The query checks only whether the pointer is null. |
| `dataTypeB` | Input | Element type of `B`. Must equal `dataTypeA`. |
| `B` | Input | Device right-hand side pointer. May be `nullptr` for the query. |
| `ldb` | Input | Stride between consecutive columns in elements. Requires `ldb >= max(1, n)`. |
| `workspaceInBytesOnDevice` | Output | Writable Host address receiving the Device workspace size in bytes. |
| `workspaceInBytesOnHost` | Output | Writable Host address receiving the Host workspace size in bytes. |

**Operator constraints**

| `dataTypeA` | Element layout | Bytes per element | Device bytes | Host bytes |
| --- | --- | --- | --- | --- |
| `ACLSOLVER_C_32F` | FP32 real part followed by FP32 imaginary part | 8 | 0 | 0 |
| `ACLSOLVER_C_64F` | FP64 real part followed by FP64 imaginary part | 16 | 0 | `16 * n * (n + 1) + p` |

Set `p = 8 * n` when `ipiv` is non-null and `p = 0` otherwise. FP64 workspace holds a compact copy of the factor matrix, one reusable right-hand side column and optional pivots.

Both sizes are zero when `n = 0` or `nrhs = 0`. Use separate writable Host variables. Matrix and workspace byte counts must fit in `PTRDIFF_MAX`. A failed query leaves both outputs unchanged.

## Return Values

| `aclsolverStatus_t` | Description |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | Both workspace sizes have been written. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid input, invalid output address, or size overflow. |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | Unsupported or mismatched matrix types. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Unsupported device. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | The runtime has not been initialized. |

## Invocation Example

Query a two-row complex FP64 system. With pivots, the query returns 0 Device bytes and 112 Host bytes. Without pivots, it returns 96 Host bytes.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t QuerySolve(aclsolverHandle_t handle, const int64_t* pivots,
                             size_t& deviceBytes, size_t& hostBytes)
{
    return aclsolverDnXhetrs_bufferSize(handle, nullptr, ACLSOLVER_FILL_MODE_LOWER, 2, 3,
                                      ACLSOLVER_C_64F, nullptr, 2, pivots, ACLSOLVER_C_64F,
                                      nullptr, 2, &deviceBytes, &hostBytes);
}
```
