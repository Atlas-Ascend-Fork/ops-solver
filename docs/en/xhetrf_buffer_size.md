# DnXhetrf_bufferSize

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

Before calling [aclsolverDnXhetrf](xhetrf.md), query the workspace sizes with the same inputs.

## Function Description

Returns the Device and Host workspace sizes in bytes for Hermitian indefinite factorization. The query leaves the matrix data untouched.

The matrix order, element type, and pivoting mode determine the sizes. Allocate the Device pivot array `ipiv` separately when pivoting is enabled.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnXhetrf_bufferSize(
    aclsolverHandle_t handle,
    aclsolverParams_t params,
    aclsolverFillMode_t uplo,
    int64_t n,
    aclsolverDataType_t dataTypeA,
    const void* A,
    int64_t lda,
    const int64_t* ipiv,
    aclsolverDataType_t computeType,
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
| `n` | Input | Matrix order, `0 <= n <= INT_MAX`. |
| `dataTypeA` | Input | Element type of `A`. See the two supported types below. |
| `A` | Input | Device matrix pointer. The query accepts `nullptr`. |
| `lda` | Input | Stride between consecutive columns in elements. Requires `lda >= max(1, n)`. |
| `ipiv` | Input | Device pivot array pointer. The query only checks whether the pointer is null to determine the pivoting mode. |
| `computeType` | Input | Computation type. Must match `dataTypeA`. |
| `workspaceInBytesOnDevice` | Output | Writable Host address receiving the Device workspace size in bytes. |
| `workspaceInBytesOnHost` | Output | Writable Host address receiving the Host workspace size in bytes. |

**Operator constraints**

| `dataTypeA` | Element layout | Bytes per element | Device bytes | Host bytes |
| --- | --- | --- | --- | --- |
| `ACLSOLVER_C_32F` | FP32 real part followed by FP32 imaginary part | 8 | 0 | 0 |
| `ACLSOLVER_C_64F` | FP64 real part followed by FP64 imaginary part | 16 | 0 | `16 * n * n + p` |

When `ipiv` is non-null, `p = 8 * n` bytes hold the pivot indices. Otherwise, `p = 0`. Use the same pivoting mode for the query and factorization.

Both outputs are zero when `n = 0`. Supply a separate, writable Host variable for each output, even if one size is zero. Matrix and workspace sizes must be representable in bytes.

**Invocation implementation**

Initialize ACL on Ascend 950 and create a solver handle. The workspace query runs synchronously on the Host. A bound stream is optional for the query.

## Return Values

| `aclsolverStatus_t` | Description |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | Both workspace sizes have been written. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid input, invalid output address, or size overflow. |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | Unsupported matrix element type or mismatched computation type. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Unsupported device. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | The runtime has not been initialized. |

## Invocation Example

Query the workspace for factoring a two-by-two complex FP64 Hermitian matrix. With a valid Device pivot array, `deviceBytes = 0` and `hostBytes = 80`. Passing `nullptr` for the array gives `hostBytes = 64`.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t QueryFactors(aclsolverHandle_t handle, const int64_t* pivots,
                               size_t& deviceBytes, size_t& hostBytes)
{
    return aclsolverDnXhetrf_bufferSize(handle, nullptr, ACLSOLVER_FILL_MODE_LOWER, 2,
                                       ACLSOLVER_C_64F, nullptr, 2, pivots, ACLSOLVER_C_64F,
                                       &deviceBytes, &hostBytes);
}
```
